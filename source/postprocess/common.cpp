// -----------------------------------------------------------------------------
// HybridRT | C++20 Model Inference Framework
// File: source/postprocess/common.cpp
// Description: Implements shared postprocessing helpers and host staging of
//              engine outputs.
// -----------------------------------------------------------------------------

#include "include/postprocess/common.hpp"

#include <kitzoo/log/logger.hpp>

#include <algorithm>

// The vector int8 dequantization follows the target: AArch64 NEON, SSE2 on
// x86, the scalar loop elsewhere.
#if defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#endif

#include <hrt/postprocess/postprocessor.hpp>

namespace hrt::postprocess {

PostprocessorBase::~PostprocessorBase() = default;

auto PostprocessorBase::to_host(const core::Buffers& outputs, core::Stream* stream) -> const core::Buffers* {
  view_.resize(outputs.size());
  host_.resize(outputs.size());
  bool copied = false;
  for (std::size_t i = 0; i < outputs.size(); ++i) {
    const auto& output = outputs[i];
    if (output->memory()->have_cpu()) {
      view_[i] = output;
      continue;
    }
    if (host_[i] == nullptr)
      host_[i] = std::make_shared<core::Buffer>(core::MemoryType::Cpu);
    if (!core::Buffer::copy(*host_[i], *output, core::CopyPolicy::AutoDstStride, stream))
      return nullptr;
    host_[i]->set_quantization(output->scale(), output->zero_point());
    view_[i] = host_[i];
    copied = true;
  }
  if (copied && stream != nullptr)
    stream->synchronize();
  return &view_;
}

auto PostprocessorBase::has_samples(const core::Buffers& host, std::size_t count) const -> bool {
  for (const auto& buffer : host) {
    const auto& shape = buffer->shape();
    KZ_CHECK_RETURN(count == 0 || (!shape.empty() && static_cast<std::size_t>(shape[0]) >= count), false,
                    "postprocess: {} samples need a batch of at least {}, got shape {}", count, count,
                    shape.empty() ? 0 : shape[0]);
  }
  return true;
}

auto expand_per_class(Vector<float>& values, std::size_t class_num, const char* name) -> bool {
  KZ_CHECK_RETURN(class_num > 0, false, "postprocess: class_num must be positive");
  if (values.size() == 1 && class_num > 1)
    values.resize(class_num, values.front());
  if (values.size() != class_num) {
    KZ_LOG_ERROR("postprocess: {} needs 1 or {} values, got {}", name, class_num, values.size());
    return false;
  }
  if (!std::all_of(values.begin(), values.end(), [](float v) -> bool { return v >= 0.0F && v <= 1.0F; })) {
    KZ_LOG_ERROR("postprocess: {} values must be in [0, 1]", name);
    return false;
  }
  return true;
}

auto is_float_outputs(const engine::Engine& engine, std::string_view name) -> bool {
  for (const auto& output : engine.output_protos()) {
    KZ_CHECK_RETURN(output.data_type == core::DataType::Float32 || output.data_type == core::DataType::Int8, false,
                    "{}: outputs must be float32 or int8, got {}", name, to_string(output.data_type));
  }
  return true;
}

auto is_4d_outputs(const engine::Engine& engine, std::string_view name) -> bool {
  const auto& outputs = engine.output_protos();
  KZ_CHECK_RETURN(!outputs.empty() &&
                      std::all_of(outputs.begin(), outputs.end(),
                                  [](const core::BufferProto& output) -> bool { return output.shape.size() == 4; }),
                  false, "{}: needs 4-D head outputs", name);
  return true;
}

auto head_channels(const core::BufferProto& proto, engine::DataLayout layout) -> std::int64_t {
  return proto.shape[layout == engine::DataLayout::Nchw ? 1 : 3];
}

auto head_stride(const core::BufferProto& proto, engine::DataLayout layout, core::Size input) -> core::Point2f {
  const auto rows = proto.shape[layout == engine::DataLayout::Nchw ? 2 : 1];
  const auto cols = proto.shape[layout == engine::DataLayout::Nchw ? 3 : 2];
  return {static_cast<float>(static_cast<double>(input.width) / static_cast<double>(cols)),
          static_cast<float>(static_cast<double>(input.height) / static_cast<double>(rows))};
}

auto check_yolov5_heads(YoloV5Param& param, const engine::Engine& engine, std::size_t extra_channels) -> bool {
  if (!expand_per_class(param.confidence_threshold, param.class_num, "confidence_threshold") ||
      !expand_per_class(param.iou_threshold, param.class_num, "iou_threshold"))
    return false;
  if (!is_4d_outputs(engine, "yolov5"))
    return false;
  const auto input = *engine.input_size();
  const auto& outputs = engine.output_protos();
  KZ_CHECK_RETURN(outputs.size() == param.anchors.size(), false,
                  "yolov5: needs one anchor list per head, got {} outputs", outputs.size());
  Vector<core::Point2f> inferred;
  for (std::size_t i = 0; i < outputs.size(); ++i) {
    const auto channels = head_channels(outputs[i], engine.proto().output_layout);
    const auto anchors = param.anchors[i].size() / 2;
    if (anchors == 0 || param.anchors[i].size() % 2 != 0 ||
        static_cast<std::size_t>(channels) != (param.class_num + 5 + extra_channels) * anchors) {
      KZ_LOG_ERROR("yolov5: output {} does not match the anchors or class_num", i);
      return false;
    }
    inferred.push_back(head_stride(outputs[i], engine.proto().output_layout, input));
  }
  param.strides = std::move(inferred);
  return true;
}

auto check_yolov8_heads(YoloV8Param& param, const engine::Engine& engine, std::size_t extra_channels) -> bool {
  if (!expand_per_class(param.confidence_threshold, param.class_num, "confidence_threshold") ||
      !expand_per_class(param.iou_threshold, param.class_num, "iou_threshold"))
    return false;
  if (!is_4d_outputs(engine, "yolov8"))
    return false;
  const auto input = *engine.input_size();
  const auto& outputs = engine.output_protos();
  const auto channels = head_channels(outputs.front(), engine.proto().output_layout) -
                        static_cast<std::int64_t>(param.class_num) - static_cast<std::int64_t>(extra_channels);
  KZ_CHECK_RETURN(channels > 0 && channels % 4 == 0, false, "yolov8: invalid channels for reg_max");
  const auto inferred_bins = static_cast<std::size_t>(channels / 4);
  KZ_CHECK_RETURN(param.reg_max == 0 || param.reg_max == inferred_bins, false,
                  "yolov8: configured reg_max does not match output channels");
  param.reg_max = inferred_bins;
  Vector<core::Point2f> inferred;
  for (std::size_t i = 0; i < outputs.size(); ++i) {
    if (static_cast<std::size_t>(head_channels(outputs[i], engine.proto().output_layout)) !=
        param.reg_max * 4 + param.class_num + extra_channels) {
      KZ_LOG_ERROR("yolov8: output {} does not match reg_max or class_num", i);
      return false;
    }
    inferred.push_back(head_stride(outputs[i], engine.proto().output_layout, input));
  }
  param.strides = std::move(inferred);
  return true;
}

auto check_yolo26_heads(Yolo26Param& param, const engine::Engine& engine, std::size_t extra_channels) -> bool {
  YoloV8Param heads{param.class_num, param.strides, 1, param.confidence_threshold, param.iou_threshold};
  if (!check_yolov8_heads(heads, engine, extra_channels))
    return false;
  param.strides = std::move(heads.strides);
  param.confidence_threshold = heads.confidence_threshold;
  param.iou_threshold = heads.iou_threshold;
  return true;
}

auto check_rotated_transform(const preprocess::ImageTransform& transform) -> bool {
  const auto& src = transform.src_roi;
  const auto& dst = transform.dst_roi;
  // Letterbox dimensions are rounded to integer pixels, and a device preprocessor may round
  // them again, as DVPP does to even values: each side can miss the exact ratio by two pixels.
  const auto difference =
      std::abs(static_cast<std::int64_t>(src.width) * dst.height - static_cast<std::int64_t>(src.height) * dst.width);
  const auto tolerance = 2 * (static_cast<std::int64_t>(src.width) + static_cast<std::int64_t>(src.height));
  const auto uniform = difference <= tolerance;
  KZ_CHECK_RETURN(uniform, false, "rotated: source mapping requires uniform scaling");
  return true;
}

HeadGridView::HeadGridView(const core::Buffer& buffer, std::size_t index, std::optional<engine::DataLayout> layout)
    : int8_(buffer.data_type() == core::DataType::Int8), scale_(buffer.scale()), zero_point_(buffer.zero_point()) {
  const auto& shape = buffer.shape();
  const auto& stride = buffer.stride();
  const auto dims = shape.size();
  const auto item = int8_ ? sizeof(std::int8_t) : sizeof(float);
  if (!layout) {
    rows_ = 1;
    cols_ = shape[dims - 1];
    col_step_ = 1;
    channel_step_ = stride[dims - 1] / item;
  } else if (*layout == engine::DataLayout::Nchw) {
    rows_ = shape[dims - 2];
    cols_ = shape[dims - 1];
    row_step_ = stride[dims - 1] / item;
    col_step_ = 1;
    channel_step_ = stride[dims - 2] / item;
  } else {
    rows_ = shape[dims - 3];
    cols_ = shape[dims - 2];
    row_step_ = stride[dims - 2] / item;
    col_step_ = stride[dims - 1] / item;
    channel_step_ = 1;
  }
  data_ = sample_data(buffer, index);
}

auto HeadGridView::raw_bound(float threshold) const -> float {
  if (!int8_)
    return threshold;
  if (!(scale_ > 0.0F))
    return std::numeric_limits<float>::lowest();
  const auto estimate = std::floor(static_cast<double>(threshold) / static_cast<double>(scale_) + zero_point_);
  auto bound = static_cast<std::int32_t>(std::clamp(estimate, -128.0, 128.0));
  // Rounding down admits the zero-point bin for small positive thresholds,
  // defeating block skipping on quantized decoded heads. Match float rounding.
  while (bound < 128 && core::dequantize(static_cast<std::int8_t>(bound), scale_, zero_point_) < threshold)
    ++bound;
  while (bound > -128 && core::dequantize(static_cast<std::int8_t>(bound - 1), scale_, zero_point_) >= threshold)
    --bound;
  return static_cast<float>(bound);
}

auto QuantTables::bind(const HeadGridView& grid, const Vector<float>& thresholds) -> void {
  if (ready_ && int8_ == grid.int8() && (!int8_ || (scale_ == grid.scale() && zero_point_ == grid.zero_point())))
    return;
  ready_ = true;
  int8_ = grid.int8();
  scale_ = grid.scale();
  zero_point_ = grid.zero_point();
  bounds_.resize(thresholds.size());
  std::transform(thresholds.begin(), thresholds.end(), bounds_.begin(),
                 [&](float threshold) -> float { return grid.raw_bound(threshold); });
  if (!int8_)
    return;
  for (std::int32_t i = 0; i < 256; ++i) {
    const auto index = static_cast<std::size_t>(i);
    sigmoid_[index] = core::sigmoid(core::dequantize(static_cast<std::int8_t>(i - 128), scale_, zero_point_));
    exp_below_[index] = std::exp(-scale_ * static_cast<float>(i));
  }
}

namespace {

// raw_bound() in the element type: every int8 reaches -129 and none reaches 128.
template <typename T>
auto typed_bound(float bound) {
  if constexpr (std::is_same_v<T, float>)
    return bound;
  else
    return static_cast<std::int32_t>(std::clamp(bound, -129.0F, 128.0F));
}

template <typename T>
auto scan_max_cells(const HeadGridView& grid, std::size_t first, std::size_t count, float raw_bound, Vector<T>& best,
                    Vector<std::uint32_t>& cells) -> void {
  const auto rows = grid.rows();
  const auto cols = grid.cols();
  const auto bound = typed_bound<T>(raw_bound);
  cells.clear();
  if (count == 1) {
    const auto step = grid.col_step();
    for (std::int64_t y = 0; y < rows; ++y) {
      const auto* in = grid.row<T>(y, first);
      for (std::int64_t x = 0; x < cols; ++x) {
        if (in[static_cast<std::size_t>(x) * step] >= bound)
          cells.push_back(static_cast<std::uint32_t>(y * cols + x));
      }
    }
    return;
  }
  if (grid.col_step() == 1) {
    best.resize(static_cast<std::size_t>(rows * cols));
    for (std::int64_t y = 0; y < rows; ++y)
      std::memcpy(best.data() + y * cols, grid.row<T>(y, first), static_cast<std::size_t>(cols) * sizeof(T));
    for (std::size_t c = first + 1; c < first + count; ++c) {
      for (std::int64_t y = 0; y < rows; ++y) {
        const auto* in = grid.row<T>(y, c);
        auto* out = best.data() + y * cols;
        for (std::int64_t x = 0; x < cols; ++x)
          out[x] = std::max(out[x], in[x]);
      }
    }
    for (std::size_t i = 0; i < best.size(); ++i) {
      if (best[i] >= bound)
        cells.push_back(static_cast<std::uint32_t>(i));
    }
    return;
  }
  const auto step = grid.col_step();
  const auto ch_step = grid.channel_step();
  for (std::int64_t y = 0; y < rows; ++y) {
    const auto* row_base = grid.row<T>(y, first);
    for (std::int64_t x = 0; x < cols; ++x) {
      const auto* cell = row_base + static_cast<std::size_t>(x) * step;
      auto value = cell[0];
      if (ch_step == 1) {
        for (std::size_t c = 1; c < count; ++c)
          value = std::max(value, cell[c]);
      } else {
        for (std::size_t c = 1; c < count; ++c)
          value = std::max(value, cell[c * ch_step]);
      }
      if (value >= bound)
        cells.push_back(static_cast<std::uint32_t>(y * cols + x));
    }
  }
}

// Whether any of 16 consecutive values reaches `bound`, a typed_bound(); a
// filter before the scalar check, so it may report blocks the check rejects
// but must not miss one. NEON and SSE2 compare all 16 at once. An int8 bound
// spans [-129, 128]; saturated to int8, -129 still passes every value and 128
// only adds blocks.
template <typename T>
auto any_at_least(const T* values, decltype(typed_bound<T>(0.0F)) bound) -> bool {
#if defined(__ARM_NEON) && defined(__aarch64__)
  if constexpr (std::is_same_v<T, float>) {
    const auto limit = vdupq_n_f32(bound);
    const auto hits =
        vorrq_u32(vorrq_u32(vcgeq_f32(vld1q_f32(values), limit), vcgeq_f32(vld1q_f32(values + 4), limit)),
                  vorrq_u32(vcgeq_f32(vld1q_f32(values + 8), limit), vcgeq_f32(vld1q_f32(values + 12), limit)));
    return vmaxvq_u32(hits) != 0;
  } else {
    const auto limit = vdupq_n_s8(static_cast<std::int8_t>(std::clamp(bound, -128, 127)));
    return vmaxvq_u8(vcgeq_s8(vld1q_s8(values), limit)) != 0;
  }
#elif defined(__SSE2__) || defined(_M_X64)
  if constexpr (std::is_same_v<T, float>) {
    const auto limit = _mm_set1_ps(bound);
    const auto hits = _mm_or_ps(
        _mm_or_ps(_mm_cmpge_ps(_mm_loadu_ps(values), limit), _mm_cmpge_ps(_mm_loadu_ps(values + 4), limit)),
        _mm_or_ps(_mm_cmpge_ps(_mm_loadu_ps(values + 8), limit), _mm_cmpge_ps(_mm_loadu_ps(values + 12), limit)));
    return _mm_movemask_ps(hits) != 0;
  } else {
    const auto limit = _mm_set1_epi8(static_cast<char>(std::clamp(bound, -128, 127)));
    const auto bytes = _mm_loadu_si128(static_cast<const __m128i*>(static_cast<const void*>(values)));
    return _mm_movemask_epi8(_mm_or_si128(_mm_cmpgt_epi8(bytes, limit), _mm_cmpeq_epi8(bytes, limit))) != 0;
  }
#else
  bool any = false;
  for (std::size_t k = 0; k < 16; ++k)
    any |= values[k] >= bound;
  return any;
#endif
}

template <typename T>
auto scan_channel_cells(const HeadGridView& grid, std::size_t channel, float threshold, Vector<std::uint32_t>& cells)
    -> void {
  const auto* values = grid.row<T>(0, channel);
  const auto step = grid.col_step();
  const auto bound = typed_bound<T>(grid.raw_bound(threshold));
  const auto exact = std::is_same_v<T, float> || grid.scale() > 0.0F;
  const auto cols = static_cast<std::size_t>(grid.cols());
  cells.clear();
  std::size_t x = 0;
  const auto check = [&](std::size_t end) -> void {
    for (; x < end; ++x) {
      const auto value = values[x * step];
      if (exact ? value >= bound : grid.at(0, static_cast<std::int64_t>(x), channel) >= threshold)
        cells.push_back(static_cast<std::uint32_t>(x));
    }
  };
  // Scores are mostly below the threshold: contiguous rows skip 16 values at
  // a time when none reaches the bound.
  if (step == 1) {
    while (x + 16 <= cols) {
      if (any_at_least<T>(values + x, bound))
        check(x + 16);
      else
        x += 16;
    }
  }
  check(cols);
}

} // namespace

auto CellScanner::scan_max_score(const HeadGridView& grid, std::size_t first, std::size_t count, float bound)
    -> const Vector<std::uint32_t>& {
  if (grid.int8())
    scan_max_cells(grid, first, count, bound, int8_best_, cells_);
  else
    scan_max_cells(grid, first, count, bound, float_best_, cells_);
  return cells_;
}

auto CellScanner::scan_channel(const HeadGridView& grid, std::size_t channel, float threshold)
    -> const Vector<std::uint32_t>& {
  if (grid.int8())
    scan_channel_cells<std::int8_t>(grid, channel, threshold, cells_);
  else
    scan_channel_cells<float>(grid, channel, threshold, cells_);
  return cells_;
}

auto create_scratch(const engine::Engine& engine) -> Vector<core::Buffer> {
  Vector<core::Buffer> scratch;
  for (const auto& output : engine.output_protos()) {
    auto& buffer = scratch.emplace_back(core::MemoryType::Cpu, core::DataType::Float32);
    if (output.data_type == core::DataType::Int8 && !output.shape.empty()) {
      auto shape = output.shape;
      shape[0] = 1;
      buffer.reshape(shape);
    }
  }
  return scratch;
}

namespace {

// core::dequantize() over `count` values, 16 per step with AArch64 NEON or
// SSE2 and the tail in the scalar loop. The vector paths subtract the zero
// point and then multiply without fusing, so they match the scalar loop bit
// for bit.
auto dequantize_values(const std::int8_t* in, std::size_t count, float scale, std::int32_t zero_point, float* out)
    -> void {
  std::size_t i = 0;
#if defined(__ARM_NEON) && defined(__aarch64__)
  // Each table moves four bytes into the top byte of a 32-bit lane and zeroes
  // the rest (index 255 is out of range); a conversion with 24 fraction bits
  // then yields the signed byte exactly, without widening steps.
  static constexpr Array<Array<std::uint8_t, 16>, 4> kLanes{{
      {255, 255, 255, 0, 255, 255, 255, 1, 255, 255, 255, 2, 255, 255, 255, 3},
      {255, 255, 255, 4, 255, 255, 255, 5, 255, 255, 255, 6, 255, 255, 255, 7},
      {255, 255, 255, 8, 255, 255, 255, 9, 255, 255, 255, 10, 255, 255, 255, 11},
      {255, 255, 255, 12, 255, 255, 255, 13, 255, 255, 255, 14, 255, 255, 255, 15},
  }};
  const Array<uint8x16_t, 4> lanes{vld1q_u8(kLanes[0].data()), vld1q_u8(kLanes[1].data()), vld1q_u8(kLanes[2].data()),
                                   vld1q_u8(kLanes[3].data())};
  const auto zero = vdupq_n_f32(static_cast<float>(zero_point));
  const auto factor = vdupq_n_f32(scale);
  for (; i + 16 <= count; i += 16) {
    const auto bytes = vld1q_u8(static_cast<const std::uint8_t*>(static_cast<const void*>(in + i)));
    for (std::size_t k = 0; k < 4; ++k) {
      const auto values = vcvtq_n_f32_s32(vreinterpretq_s32_u8(vqtbl1q_u8(bytes, lanes[k])), 24);
      vst1q_f32(out + i + k * 4, vmulq_f32(vsubq_f32(values, zero), factor));
    }
  }
#elif defined(__SSE2__) || defined(_M_X64)
  const auto zero = _mm_set1_ps(static_cast<float>(zero_point));
  const auto factor = _mm_set1_ps(scale);
  const auto store = [&](__m128i values, float* dst) -> void {
    _mm_storeu_ps(dst, _mm_mul_ps(_mm_sub_ps(_mm_cvtepi32_ps(values), zero), factor));
  };
  for (; i + 16 <= count; i += 16) {
    const auto bytes = _mm_loadu_si128(static_cast<const __m128i*>(static_cast<const void*>(in + i)));
    // SSE2 has no sign extension: each value goes to the high half of a wider
    // lane and an arithmetic shift brings it down.
    const auto low = _mm_srai_epi16(_mm_unpacklo_epi8(bytes, bytes), 8);
    const auto high = _mm_srai_epi16(_mm_unpackhi_epi8(bytes, bytes), 8);
    store(_mm_srai_epi32(_mm_unpacklo_epi16(low, low), 16), out + i);
    store(_mm_srai_epi32(_mm_unpackhi_epi16(low, low), 16), out + i + 4);
    store(_mm_srai_epi32(_mm_unpacklo_epi16(high, high), 16), out + i + 8);
    store(_mm_srai_epi32(_mm_unpackhi_epi16(high, high), 16), out + i + 12);
  }
#endif
  for (; i < count; ++i)
    out[i] = core::dequantize(in[i], scale, zero_point);
}

auto sample_bytes(const core::Buffer& output) -> std::size_t {
  const auto& stride = output.stride();
  return stride.size() > 1 ? stride[1] : stride[0] / static_cast<std::size_t>(output.shape()[0]);
}

} // namespace

auto sample_data(const core::Buffer& output, std::size_t index) -> const void* {
  return static_cast<const std::byte*>(output.memory()->cpu()) + index * sample_bytes(output);
}

auto sample_volume(const core::Buffer& output) -> std::size_t {
  return static_cast<std::size_t>(output.volume() / output.shape()[0]);
}

namespace {

// float32 values of the `count` elements at `base`: float32 in place, int8
// dequantized into `scratch`, grown on first use. Dimensions from `first` on
// index within the read span, dimension k - 1 stepping stride[k] bytes; rows
// of the last dimension are contiguous.
auto read_floats(const core::Buffer& output, const std::uint8_t* base, std::size_t count, std::size_t first,
                 core::Buffer& scratch) -> const float* {
  const bool is_float = output.data_type() == core::DataType::Float32;
  const auto& shape = output.shape();
  if (is_float && (output.is_contiguous() || shape.size() <= first + 1))
    return static_cast<const float*>(static_cast<const void*>(base));
  if (static_cast<std::size_t>(scratch.volume()) < count)
    scratch.reshape({static_cast<std::int64_t>(count)});
  auto* out = static_cast<float*>(scratch.memory()->mutable_cpu());
  const auto* floats = out;
  const auto convert = [&](const std::uint8_t* in, std::size_t values) -> void {
    if (is_float)
      std::memcpy(out, in, values * sizeof(float));
    else
      dequantize_values(static_cast<const std::int8_t*>(static_cast<const void*>(in)), values, output.scale(),
                        output.zero_point(), out);
    out += values;
  };
  if (output.is_contiguous() || shape.size() <= first + 1) {
    convert(base, count);
    return floats;
  }
  const auto& stride = output.stride();
  const auto cols = static_cast<std::size_t>(shape.back());
  for (std::size_t row = 0; cols != 0 && row < count / cols; ++row) {
    std::size_t offset = 0;
    auto rest = row;
    for (auto k = shape.size() - 1; k > first; --k) {
      const auto dim = static_cast<std::size_t>(shape[k - 1]);
      offset += rest % dim * stride[k];
      rest /= dim;
    }
    convert(base + offset, cols);
  }
  return floats;
}

} // namespace

auto sample_floats(const core::Buffer& output, std::size_t index, core::Buffer& scratch) -> const float* {
  return read_floats(output, static_cast<const std::uint8_t*>(sample_data(output, index)), sample_volume(output), 1,
                     scratch);
}

auto output_floats(const core::Buffer& output, core::Buffer& scratch) -> const float* {
  return read_floats(output, static_cast<const std::uint8_t*>(output.memory()->cpu()),
                     static_cast<std::size_t>(output.volume()), 0, scratch);
}

auto init_logit_thresholds(const Vector<float>& confidence, Vector<float>& logits) -> float {
  logits.resize(confidence.size());
  std::transform(confidence.begin(), confidence.end(), logits.begin(), core::logit);
  return *std::min_element(logits.begin(), logits.end());
}

auto init_yolov5_decoder(YoloV5Param& param, const engine::Engine& engine, std::size_t extra_channels,
                         std::string_view name, float& min_objectness_logit, engine::DataLayout& layout,
                         Vector<QuantTables>& tables) -> bool {
  if (!is_float_outputs(engine, name) || !check_yolov5_heads(param, engine, extra_channels))
    return false;
  const auto min_threshold = *std::min_element(param.confidence_threshold.begin(), param.confidence_threshold.end());
  min_objectness_logit = core::logit(min_threshold);
  layout = engine.proto().output_layout;
  tables.resize(engine.output_protos().size());
  return true;
}

auto collect_yolo_candidates(CellScanner& scan, const HeadGridView& rows, std::size_t classes,
                             const Vector<float>& thresholds, Vector<Vector<core::Rect2f>>& rects,
                             Vector<Vector<float>>& scores, Vector<Vector<std::uint32_t>>& anchors) -> void {
  const auto at = [&](std::size_t row, std::uint32_t i) -> float { return rows.at(0, i, row); };
  rects.resize(classes);
  scores.resize(classes);
  anchors.resize(classes);
  for (std::size_t cls = 0; cls < classes; ++cls) {
    rects[cls].clear();
    scores[cls].clear();
    anchors[cls].clear();
    for (const auto i : scan.scan_channel(rows, 4 + cls, thresholds[cls])) {
      const auto rect = core::center_box(at(0, i), at(1, i), at(2, i), at(3, i));
      if (!core::valid_box(rect))
        continue;
      rects[cls].push_back(rect);
      scores[cls].push_back(at(4 + cls, i));
      anchors[cls].push_back(i);
    }
  }
}

} // namespace hrt::postprocess
