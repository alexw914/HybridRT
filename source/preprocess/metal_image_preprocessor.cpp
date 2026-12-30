// -----------------------------------------------------------------------------
// HybridRT | C++20 Model Inference Framework
// File: source/preprocess/metal_image_preprocessor.cpp
// Description: Implements fused Metal preprocessing on wrapped host memory.
// -----------------------------------------------------------------------------

#include "include/preprocess/metal_image_preprocessor.hpp"

#include <kitzoo/core/scopeguard.hpp>
#include <kitzoo/log/logger.hpp>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <mutex>

#include "include/backend/metal/kernels/image_kernel.hpp"
#include "include/memory/base_pointer.hpp"
#include "include/memory/cpu_memory.hpp"
#include "include/preprocess/common.hpp"

namespace hrt::backend {

struct MetalBuffer {
  id<MTLBuffer> handle = nil;
};

} // namespace hrt::backend

namespace hrt::preprocess {

namespace {

struct Params {
  std::uint32_t sw, sh, dw, dh, rw, rh, left, top;
  std::uint32_t src_row, dst_row, dst_plane;
  std::uint32_t swap, interpolation, normalization, source, origin_x, origin_y, chroma, float_output;
  std::uint32_t step_x, step_y;
  Array<float, 3> fill, mean, scale;
};

// Views host memory without copying. Metal needs page-aligned bounds, so the buffer spans the enclosing pages and
// `offset` locates `data`; the kernel only touches the `bytes` that follow it.
auto wrap_host(id<MTLDevice> device, const core::Memory& owner, const void* data, std::size_t bytes, NSUInteger& offset)
    -> id<MTLBuffer> {
  const auto page = static_cast<std::uintptr_t>(NSPageSize());
  const auto address = std::bit_cast<std::uintptr_t>(data);
  const auto base = address & ~(page - 1);
  offset = address - base;
  const auto length = (offset + bytes + page - 1) & ~(page - 1);
  if (length > [device maxBufferLength]) {
    return nil;
  }
  const auto create = [&]() -> id<MTLBuffer> {
    return [device newBufferWithBytesNoCopy:std::bit_cast<void*>(base)
                                     length:length
                                    options:MTLResourceStorageModeShared
                                deallocator:nil];
  };
  const auto* cpu = dynamic_cast<const memory::CpuMemory*>(&owner);
  if (cpu == nullptr) {
    return create();
  }
  // Cache one mapping per allocation. The same address can refer to different pages after a resize or rewrap.
  auto& mapping = cpu->metal_mapping();
  // Another queue may be mapping a different crop. It is safe to create a transient view without waiting.
  const std::unique_lock lock(mapping.mutex, std::try_to_lock);
  if (!lock.owns_lock()) {
    return create();
  }
  if (!mapping.buffer) {
    mapping.buffer = std::make_shared<backend::MetalBuffer>();
  }
  auto& buffer = mapping.buffer->handle;
  if (buffer != nil && [buffer device] == device) {
    const auto start = std::bit_cast<std::uintptr_t>([buffer contents]);
    if (address >= start && address - start + bytes <= [buffer length]) {
      offset = address - start;
      return buffer;
    }
  }
  buffer = create();
  return buffer;
}

} // namespace

struct MetalImagePreprocessor::State {
  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLComputePipelineState> pipeline = nil;
  bool unified = false;
};

MetalImagePreprocessor::MetalImagePreprocessor() : state_(std::make_unique<State>()) {
  @autoreleasepool {
    state_->device = MTLCreateSystemDefaultDevice();
    if (state_->device == nil)
      return;
    NSError* error = nil;
    NSString* source = [NSString stringWithUTF8String:backend::metal_image_kernel()];
    id<MTLLibrary> library = [state_->device newLibraryWithSource:source options:nil error:&error];
    if (library == nil) {
      KZ_LOG_WARN("metal: shader compilation failed: {}", [[error localizedDescription] UTF8String]);
      return;
    }
    id<MTLFunction> function = [library newFunctionWithName:@"preprocess"];
    state_->pipeline = [state_->device newComputePipelineStateWithFunction:function error:&error];
    if (state_->pipeline == nil) {
      KZ_LOG_WARN("metal: pipeline creation failed: {}", [[error localizedDescription] UTF8String]);
      return;
    }
    state_->queue = [state_->device newCommandQueue];
    state_->unified = [state_->device hasUnifiedMemory];
  }
}

MetalImagePreprocessor::~MetalImagePreprocessor() = default;

auto MetalImagePreprocessor::create() -> UniquePtr<ImagePreprocessor> {
  UniquePtr<MetalImagePreprocessor> processor(new MetalImagePreprocessor());
  if (processor->state_->pipeline == nil || processor->state_->queue == nil)
    return nullptr;
  return processor;
}

// The kernel works on wrapped host memory in place. Discrete GPUs would read it over the bus for every tap, so they
// leave the work to the CPU flow; the float output must be addressable in whole elements.
auto MetalImagePreprocessor::supports(ImageOperation op, const core::Image& dst, const core::Image& src) const -> bool {
  const auto planar = dst.format() == core::ImageFormat::PlanarRgb || dst.format() == core::ImageFormat::PlanarBgr;
  return op == ImageOperation::Fused && state_->unified && accepts(src.memory()->memory_type()) &&
         accepts(dst.memory()->memory_type()) && src.data_type() == core::DataType::Uint8 &&
         (dst.data_type() == core::DataType::Float32 || dst.data_type() == core::DataType::Uint8) &&
         (src.format() == core::ImageFormat::InterRgb || src.format() == core::ImageFormat::InterBgr ||
          src.format() == core::ImageFormat::Gray || src.format() == core::ImageFormat::Nv12 ||
          src.format() == core::ImageFormat::Nv21) &&
         (planar || dst.format() == core::ImageFormat::InterRgb || dst.format() == core::ImageFormat::InterBgr) &&
         (planar || dst.stride()[2] == 3 * (dst.data_type() == core::DataType::Float32 ? sizeof(float) : 1)) &&
         (dst.data_type() != core::DataType::Float32 ||
          (dst.stride()[1] % sizeof(float) == 0 && dst.stride()[2] % sizeof(float) == 0));
}

auto MetalImagePreprocessor::supports_fused(const core::Image& dst, const core::Image& src,
                                            const ImagePreprocessorParam& param) const -> bool {
  return supports(ImageOperation::Fused, dst, src) &&
         (dst.data_type() == core::DataType::Float32 || param.normalize_type == NormalizeType::None ||
          is_identity(param.mean, param.std));
}

auto MetalImagePreprocessor::fused(core::Image& dst, const ImageTransform& transform, const core::Image& src,
                                   const ImagePreprocessorParam& param, core::Stream* stream) -> bool {
  core::Image* output = &dst;
  const core::Image* input = &src;
  return fused_batch({&output, 1}, {&transform, 1}, {&input, 1}, param, stream);
}

auto MetalImagePreprocessor::fused_batch(std::span<core::Image* const> dsts, std::span<const ImageTransform> transforms,
                                         std::span<const core::Image* const> srcs, const ImagePreprocessorParam& param,
                                         core::Stream* stream) -> bool {
  @autoreleasepool {
    id<MTLCommandBuffer> command = [state_->queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    KZ_CHECK_RETURN(command != nil && encoder != nil, false, "metal: command allocation failed");
    kitzoo::core::ScopeGuard end_encoding([&]() noexcept -> void { [encoder endEncoding]; });
    [encoder setComputePipelineState:state_->pipeline];
    for (std::size_t i = 0; i < dsts.size(); ++i) {
      auto& dst = *dsts[i];
      const auto& src = *srcs[i];
      const auto& transform = transforms[i];
      const auto& from = transform.src_roi;
      const auto& to = transform.dst_roi;
      KZ_CHECK_RETURN(!from.empty() && !to.empty(), false, "metal: empty resize region");
      KZ_CHECK_RETURN(from == core::intersect(from, src.rect()) && to == core::intersect(to, dst.rect()), false,
                      "metal: resize region is outside its image");
      const auto* input = static_cast<const std::byte*>(src.memory()->cpu(stream));
      auto* output = dst.memory()->mutable_cpu(stream);
      KZ_CHECK_RETURN(input != nullptr && output != nullptr, false, "metal: host buffers are unavailable");
      const bool yuv = src.format() == core::ImageFormat::Nv12 || src.format() == core::ImageFormat::Nv21;
      const bool gray = src.format() == core::ImageFormat::Gray;
      const auto src_stride = src.stride()[gray ? 2 : 1];
      const std::size_t src_pixel = gray ? 1U : 3U;
      const auto* src_origin =
          yuv ? input
              : input + static_cast<std::size_t>(from.y) * src_stride + static_cast<std::size_t>(from.x) * src_pixel;
      const auto src_extent = yuv ? src_stride * static_cast<std::size_t>(src.size().height + src.size().height / 2)
                                  : static_cast<std::size_t>(from.height - 1) * src_stride +
                                        static_cast<std::size_t>(from.width) * src_pixel;
      const auto planar = dst.format() == core::ImageFormat::PlanarRgb || dst.format() == core::ImageFormat::PlanarBgr;
      const auto dst_row = dst.stride()[planar ? 2 : 1];
      const auto dst_plane = planar ? dst.stride()[1] : 0;
      const auto element_size = dst.data_type() == core::DataType::Float32 ? sizeof(float) : 1;
      const auto dst_extent = 2 * dst_plane + static_cast<std::size_t>(dst.size().height - 1) * dst_row +
                              static_cast<std::size_t>(dst.size().width) * element_size * (planar ? 1 : 3);
      const auto capacity = std::min(static_cast<std::size_t>([state_->device maxBufferLength]),
                                     static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()));
      KZ_CHECK_RETURN(src_extent <= capacity && dst_extent <= capacity, false,
                      "metal: image exceeds device buffer or kernel indexing limits");
      NSUInteger src_offset = 0, dst_offset = 0;
      const auto src_buffer = wrap_host(state_->device, *src.memory(), src_origin, src_extent, src_offset);
      const auto dst_buffer = wrap_host(state_->device, *dst.memory(), output, dst_extent, dst_offset);
      KZ_CHECK_RETURN(src_buffer != nil && dst_buffer != nil, false, "metal: cannot wrap host image memory");
      Params params{};
      params.src_row = static_cast<std::uint32_t>(src_stride);
      params.dst_row = static_cast<std::uint32_t>(dst_row / element_size);
      params.dst_plane = static_cast<std::uint32_t>(dst_plane / element_size);
      params.sw = static_cast<std::uint32_t>(from.width);
      params.sh = static_cast<std::uint32_t>(from.height);
      params.dw = static_cast<std::uint32_t>(dst.size().width);
      params.dh = static_cast<std::uint32_t>(dst.size().height);
      params.rw = static_cast<std::uint32_t>(to.width);
      params.rh = static_cast<std::uint32_t>(to.height);
      params.left = static_cast<std::uint32_t>(to.x);
      params.top = static_cast<std::uint32_t>(to.y);
      params.source = yuv ? (src.format() == core::ImageFormat::Nv12 ? 1U : 2U) : (gray ? 3U : 0U);
      params.origin_x = yuv ? static_cast<std::uint32_t>(from.x) : 0;
      params.origin_y = yuv ? static_cast<std::uint32_t>(from.y) : 0;
      params.chroma = yuv ? static_cast<std::uint32_t>(src_stride * static_cast<std::size_t>(src.size().height)) : 0;
      params.float_output = dst.data_type() == core::DataType::Float32;
      params.swap = !gray && (is_rgb(src.format()) != is_rgb(dst.format()));
      params.interpolation = param.interpolation_mode == InterpolationMode::Nearest ? 1U
                             : param.interpolation_mode == InterpolationMode::Cubic ? 2U
                                                                                    : 0U;
      if (param.interpolation_mode == InterpolationMode::Linear) {
        const auto step = linear_sample_step(from.size(), to.size());
        params.step_x = static_cast<std::uint32_t>(step.width);
        params.step_y = static_cast<std::uint32_t>(step.height);
      }
      params.normalization = param.normalize_type == NormalizeType::Full  ? 1U
                             : param.normalize_type == NormalizeType::Roi ? 2U
                                                                          : 0U;
      params.mean = param.mean;
      for (std::size_t c = 0; c < 3; ++c) {
        // The kernel swaps the fill as a source pixel; pad_value is in input channel order.
        params.fill[c] = static_cast<float>(clamp_pad(param.pad_value[params.swap != 0U ? 2 - c : c]));
        params.scale[c] = 1.0F / param.std[c];
      }
      [encoder setBuffer:src_buffer offset:src_offset atIndex:0];
      [encoder setBuffer:dst_buffer offset:dst_offset atIndex:1];
      [encoder setBytes:&params length:sizeof(params) atIndex:2];
      [encoder dispatchThreads:MTLSizeMake(params.dw, params.dh, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    }
    [encoder endEncoding];
    end_encoding.dismiss();
    [command commit];
    // The wrapped host images must not be released or reused before the GPU is done with them.
    [command waitUntilCompleted];
    KZ_CHECK_RETURN([command status] == MTLCommandBufferStatusCompleted, false, "metal: execution failed: {}",
                    [[[command error] localizedDescription] UTF8String]);
    return true;
  }
}

} // namespace hrt::preprocess
