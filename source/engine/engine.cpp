// -----------------------------------------------------------------------------
// HybridRT | C++20 Model Inference Framework
// File: source/engine/engine.cpp
// Description: Implements the engine lifecycle, IO binding and backend
//              creation.
// -----------------------------------------------------------------------------

#include <hrt/engine/engine.hpp>

#include <kitzoo/log/logger.hpp>
#include <kitzoo/utilities/str.hpp>

#ifdef HRT_USE_ORT
#include "include/engine/onnxruntime_engine.hpp"
#endif
#ifdef HRT_USE_OPENVINO
#include "include/engine/openvino_engine.hpp"
#endif
#ifdef HRT_USE_NCNN
#include "include/engine/ncnn_engine.hpp"
#endif
#ifdef HRT_USE_MNN
#include "include/engine/mnn_engine.hpp"
#endif
#ifdef HRT_USE_TENSORRT
#include "include/engine/tensorrt_engine.hpp"
#endif
#ifdef HRT_USE_RKNN
#include "include/engine/rknn_engine.hpp"
#endif
#ifdef HRT_USE_CANN
#include "include/engine/cann_engine.hpp"
#endif

namespace hrt::engine {

namespace {

auto bind_buffers(core::Buffers& bound, const core::Buffers& buffers, const Vector<core::BufferProto>& protos,
                  std::string_view kind) -> bool {
  if (buffers.size() != protos.size()) {
    KZ_LOG_ERROR("Engine: expected {} {} buffers, got {}", protos.size(), kind, buffers.size());
    return false;
  }
  for (std::size_t i = 0; i < buffers.size(); ++i) {
    const auto& buffer = buffers[i];
    if (buffer == nullptr || buffer->data_type() != protos[i].data_type || buffer->shape() != protos[i].shape) {
      KZ_LOG_ERROR("Engine: {} buffer {} does not match its proto", kind, i);
      return false;
    }
  }
  bound = buffers;
  return true;
}

} // namespace

auto engine_type_from(std::string_view name) -> EngineType {
  static constexpr Array<Pair<std::string_view, EngineType>, 7> kNames{{
      {"ncnn", EngineType::Ncnn},
      {"mnn", EngineType::Mnn},
      {"ort", EngineType::Ort},
      {"openvino", EngineType::OpenVino},
      {"rknn", EngineType::Rknn},
      {"cann", EngineType::Cann},
      {"trt", EngineType::TensorRt},
  }};
  for (const auto& [key, type] : kNames) {
    if (kitzoo::util::equals_ignore_case(key, name))
      return type;
  }
  return EngineType::Unknown;
}

auto device_type_of(EngineType type) -> core::DeviceType {
  switch (type) {
  case EngineType::TensorRt:
    return core::DeviceType::Cuda;
  case EngineType::Cann:
    return core::DeviceType::Ascend;
  default:
    return core::DeviceType::Cpu;
  }
}

auto to_string(EngineType type) -> std::string_view {
  switch (type) {
  case EngineType::Ncnn:
    return "Ncnn";
  case EngineType::Mnn:
    return "Mnn";
  case EngineType::Ort:
    return "Ort";
  case EngineType::Rknn:
    return "Rknn";
  case EngineType::Cann:
    return "Cann";
  case EngineType::TensorRt:
    return "TensorRt";
  case EngineType::OpenVino:
    return "OpenVino";
  case EngineType::Unknown:
    break;
  }
  return "Unknown";
}

auto Engine::create(EngineType type) -> UniquePtr<Engine> {
  switch (type) {
#ifdef HRT_USE_ORT
  case EngineType::Ort:
    return std::make_unique<OrtEngine>();
#endif
#ifdef HRT_USE_OPENVINO
  case EngineType::OpenVino:
    return std::make_unique<OpenVinoEngine>();
#endif
#ifdef HRT_USE_NCNN
  case EngineType::Ncnn:
    return std::make_unique<NcnnEngine>();
#endif
#ifdef HRT_USE_MNN
  case EngineType::Mnn:
    return std::make_unique<MnnEngine>();
#endif
#ifdef HRT_USE_TENSORRT
  case EngineType::TensorRt:
    return std::make_unique<TensorRTEngine>();
#endif
#ifdef HRT_USE_RKNN
  case EngineType::Rknn:
    return std::make_unique<RknnEngine>();
#endif
#ifdef HRT_USE_CANN
  case EngineType::Cann:
    return std::make_unique<CannEngine>();
#endif
  default:
    KZ_LOG_WARN("Engine: type {} is not available in this build", to_string(type));
    return nullptr;
  }
}

auto Engine::create(std::string_view name) -> UniquePtr<Engine> {
  return create(engine_type_from(name));
}

Engine::~Engine() = default;

auto Engine::initialize(const hrtc::EngineParam& param) -> bool {
  release();
  const kitzoo::json::Reader reader{param.config.empty() ? std::string_view{"{}"} : std::string_view{param.config}};
  KZ_CHECK_RETURN(reader.is_parse_success() && reader.raw().is_object(), false,
                  "Engine: config of {} is not a JSON object: {}", param.engine_type, reader.error_info());
  if (do_initialize(param, reader.raw()))
    return true;
  release();
  return false;
}

auto Engine::release() -> void {
  do_release();
  input_names_.clear();
  output_names_.clear();
  input_protos_.clear();
  output_protos_.clear();
  inputs_.clear();
  outputs_.clear();
  proto_ = {};
}

auto Engine::input_size() const -> std::optional<core::Size> {
  if (input_protos_.size() != 1 || input_protos_[0].shape.size() != 4 || input_protos_[0].shape[0] < 1) {
    KZ_LOG_ERROR("Engine: expected one 4-D input with a static batch");
    return std::nullopt;
  }
  const auto& shape = input_protos_[0].shape;
  const auto size = proto_.input_layout == DataLayout::Nchw
                        ? core::Size{static_cast<int>(shape[3]), static_cast<int>(shape[2])}
                        : core::Size{static_cast<int>(shape[2]), static_cast<int>(shape[1])};
  KZ_CHECK_RETURN(!size.empty(), std::nullopt, "Engine: input size {}x{} is dynamic or empty", size.width, size.height);
  return size;
}

auto Engine::create_host_memory() const -> SharedPtr<core::Memory> {
  return nullptr;
}

auto Engine::clone() const -> UniquePtr<Engine> {
  return nullptr;
}

auto Engine::set_inputs(const core::Buffers& inputs) -> bool {
  return bind_buffers(inputs_, inputs, input_protos_, "input");
}

auto Engine::set_outputs(const core::Buffers& outputs) -> bool {
  return bind_buffers(outputs_, outputs, output_protos_, "output");
}

auto Engine::same_inputs(const core::Buffers& inputs) const -> bool {
  return !inputs_.empty() && inputs_ == inputs;
}

auto Engine::same_outputs(const core::Buffers& outputs) const -> bool {
  return !outputs_.empty() && outputs_ == outputs;
}

auto Engine::copy_metadata_to(Engine& dst) const -> void {
  dst.proto_ = proto_;
  dst.input_names_ = input_names_;
  dst.output_names_ = output_names_;
  dst.input_protos_ = input_protos_;
  dst.output_protos_ = output_protos_;
}

} // namespace hrt::engine
