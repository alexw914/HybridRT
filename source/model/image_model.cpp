// -----------------------------------------------------------------------------
// HybridRT | C++20 Model Inference Framework
// File: source/model/image_model.cpp
// Description: Implements the pooled image model pipeline.
// -----------------------------------------------------------------------------

#include <hrt/model/image_model.hpp>
#include <hrt/postprocess/postprocessor_factory.hpp>

#include <kitzoo/json/reader.hpp>
#include <kitzoo/log/logger.hpp>

#include <algorithm>
#include <iterator>

#include "include/core/batch_scheduler.hpp"
#include "include/core/config.hpp"

namespace hrt::model {

namespace {

constexpr std::size_t kMaxStageNum = 64;

auto check_options(const ImageModelOptions& options, std::string_view algo) -> bool {
  for (const auto num : {options.preprocess, options.engine, options.postprocess})
    KZ_CHECK_RETURN(num >= 1 && num <= kMaxStageNum, false, "ImageModel: stage counts of algo {} must be in [1, {}]",
                    algo, kMaxStageNum);
  return true;
}

auto preprocess_config(kitzoo::json::Json section) -> kitzoo::json::Json {
  const auto value = section.find("pad_value");
  if (value != section.end() && value->is_number())
    *value = kitzoo::json::Json::array({*value, *value, *value});
  return section;
}

// nullptr when the backend is not compiled in or the model does not load.
auto load_engine(const hrtc::EngineParam& param) -> UniquePtr<engine::Engine> {
  auto engine = engine::Engine::create(engine::engine_type_from(param.engine_type));
  if (engine == nullptr || !engine->initialize(param))
    return nullptr;
  return engine;
}

struct LoadedEngine {
  SharedPtr<core::Context> context;
  UniquePtr<engine::Engine> engine;
};

// Device a preprocessor needs as the current context; CPU-side ones (RGA
// included) and auto, which follows the engine, need none.
auto device_type(preprocess::ImagePreprocessorType type) -> core::DeviceType {
  switch (type) {
  case preprocess::ImagePreprocessorType::Cuda:
    return core::DeviceType::Cuda;
  case preprocess::ImagePreprocessorType::Dvpp:
    return core::DeviceType::Ascend;
  default:
    return core::DeviceType::Cpu;
  }
}

// Device the configured preprocessor needs; `algo` passed check().
auto preprocess_device(const hrtc::AlgoParam& algo) -> core::DeviceType {
  const kitzoo::json::Reader reader{algo.config};
  const auto section = preprocess_config(reader.raw().value("preprocess", kitzoo::json::Json::object()));
  return device_type(section.get<preprocess::ImagePreprocessorParam>().device);
}

// Loads `algo.engine` on `context`, or on a new context when `context` is null.
// The context serves both the engine and the preprocessor: a device engine fixes
// it, a CPU engine takes the preprocessor's device, and both on the CPU get a
// CPU context.
auto load_for_algo(const hrtc::AlgoParam& algo, core::DeviceType preprocess_device,
                   const SharedPtr<core::Context>& context) -> std::optional<LoadedEngine> {
  const auto& param = algo.engine;
  const auto type = engine::engine_type_from(param.engine_type);
  if (type == engine::EngineType::Unknown)
    return std::nullopt;
  const auto engine_device = engine::device_type_of(type);
  if (engine_device != core::DeviceType::Cpu && preprocess_device != core::DeviceType::Cpu &&
      engine_device != preprocess_device) {
    KZ_LOG_ERROR("ImageModel: {} of algo {} and the preprocessor need different devices", param.engine_type, algo.name);
    return std::nullopt;
  }
  const auto device = engine_device != core::DeviceType::Cpu ? engine_device : preprocess_device;
  SharedPtr<core::Context> target = context;
  if (target == nullptr) {
    target = core::Context::create(device);
    if (target == nullptr) {
      KZ_LOG_ERROR("ImageModel: device of {} in algo {} is not available", param.engine_type, algo.name);
      return std::nullopt;
    }
  } else if (device != core::DeviceType::Cpu && device != target->device_type()) {
    return std::nullopt;
  }
  target->set_current();
  auto engine = load_engine(param);
  if (engine == nullptr)
    return std::nullopt;
  return LoadedEngine{std::move(target), std::move(engine)};
}

// Problems in the config of `algo`; the "postprocess" keys besides type are
// left to a custom factory unless `builtin_postprocess`.
auto check(const hrtc::AlgoParam& algo, bool builtin_postprocess) -> core::Problems {
  const kitzoo::json::Reader reader{algo.config};
  if (!reader.is_parse_success())
    return {"config: invalid JSON: " + reader.error_info()};
  const auto& config = reader.raw();
  core::Problems problems;
  const auto empty = kitzoo::json::Json::object();
  core::check_json(config, {{"preprocess", empty}, {"postprocess", empty}}, "config", {}, problems);
  if (!problems.empty())
    return problems;
  const auto preprocess = preprocess_config(config.value("preprocess", empty));
  const auto postprocess = config.value("postprocess", empty);
  core::check_param<preprocess::ImagePreprocessorParam>(preprocess, "preprocess", {}, problems);
  const auto type = postprocess.find("type");
  if (type == postprocess.end() || !type->is_string()) {
    problems.emplace_back("postprocess.type: expected a string");
  } else if (builtin_postprocess) {
    const auto found = postprocess::check_postprocess_config(type->get_ref<const String&>(), postprocess);
    problems.insert(problems.end(), found.begin(), found.end());
  }
  return problems;
}

auto is_planar(core::ImageFormat format) -> bool {
  return format == core::ImageFormat::PlanarRgb || format == core::ImageFormat::PlanarBgr ||
         format == core::ImageFormat::Gray;
}

auto is_yuv(core::ImageFormat format) -> bool {
  return format == core::ImageFormat::Nv12 || format == core::ImageFormat::Nv21 || format == core::ImageFormat::Yu12 ||
         format == core::ImageFormat::Yv12;
}

// With `host_engine`, buffers are written on the host and use its fast host memory when it offers one.
auto make_buffers(const Vector<core::BufferProto>& protos, const engine::Engine* host_engine)
    -> std::optional<core::Buffers> {
  core::Buffers buffers;
  for (const auto& proto : protos) {
    SharedPtr<core::Buffer> buffer;
    if (auto memory = host_engine != nullptr ? host_engine->create_host_memory() : nullptr) {
      buffer = std::make_shared<core::Buffer>(std::move(memory), proto);
      if (!buffer->valid()) {
        KZ_LOG_WARN("ImageModel: engine host memory is unavailable; using the engine IO memory");
        buffer.reset();
      }
    }
    if (buffer == nullptr)
      buffer = std::make_shared<core::Buffer>(proto);
    if (!buffer->valid()) {
      KZ_LOG_ERROR("ImageModel: cannot allocate engine IO");
      return std::nullopt;
    }
    buffers.push_back(std::move(buffer));
  }
  return buffers;
}

auto read_algo(const kitzoo::json::Json& algo) -> std::optional<hrtc::AlgoParam> {
  auto param = hrtc::load_algo(algo);
  KZ_CHECK_RETURN(param.has_value(), std::nullopt, "ImageModel: cannot read the algo JSON");
  return param;
}

} // namespace

auto task_type(std::string_view postprocess_type) -> std::optional<Task> {
  if (postprocess::supports_postprocessor<postprocess::DetectResultMap>(postprocess_type))
    return Task::Detect;
  if (postprocess::supports_postprocessor<postprocess::RotatedResultMap>(postprocess_type))
    return Task::Rotated;
  if (postprocess::supports_postprocessor<postprocess::EmbeddingResult>(postprocess_type))
    return Task::Embedding;
  if (postprocess::supports_postprocessor<postprocess::ClassifyResult>(postprocess_type))
    return Task::Classify;
  if (postprocess::supports_postprocessor<postprocess::KeypointResultMap>(postprocess_type))
    return Task::Keypoint;
  if (postprocess::supports_postprocessor<postprocess::SegmentResultMap>(postprocess_type))
    return Task::Segment;
  return std::nullopt;
}

auto task_type(const hrtc::AlgoParam& algo) -> std::optional<Task> {
  const kitzoo::json::Reader reader{algo.config};
  if (!reader.is_parse_success() || !reader.raw().is_object())
    return std::nullopt;
  const auto& config = reader.raw();
  const auto postprocess = config.find("postprocess");
  if (postprocess == config.end() || !postprocess->is_object())
    return std::nullopt;
  const auto type = postprocess->find("type");
  return type != postprocess->end() && type->is_string() ? task_type(type->get_ref<const String&>()) : std::nullopt;
}

auto check_algo_config(const hrtc::AlgoParam& algo) -> Vector<String> {
  return check(algo, true);
}

template <typename Result>
ImageModel<Result>::ImageModel(SharedPtr<core::Context> context, const ImageModelOptions& options)
    : context_(std::move(context)), options_(options) {}

// Device buffers and engines are freed under the model's context.
template <typename Result>
ImageModel<Result>::~ImageModel() {
  context_->set_current();
}

template <typename Result>
auto ImageModel<Result>::create(const hrtc::AlgoParam& algo, SharedPtr<core::Context> context,
                                const ImageModelOptions& options, const PostprocessorFactory& factory)
    -> UniquePtr<ImageModel> {
  KZ_CHECK_RETURN(context != nullptr, nullptr, "ImageModel: algo {} needs a context", algo.name);
  if (!check_options(options, algo.name))
    return nullptr;
  const auto problems = check(algo, !factory);
  KZ_CHECK_RETURN(problems.empty(), nullptr, "ImageModel: invalid config of algo {}: {}", algo.name,
                  core::join(problems));
  auto loaded = load_for_algo(algo, preprocess_device(algo), context);
  KZ_CHECK_RETURN(loaded.has_value(), nullptr,
                  "ImageModel: engine of algo {} does not run on this context in this build", algo.name);
  UniquePtr<ImageModel> model(new ImageModel(std::move(loaded->context), options));
  if (!model->build(algo, kitzoo::json::Reader{algo.config}.raw(), factory, std::move(loaded->engine)))
    return nullptr;
  return model;
}

template <typename Result>
auto ImageModel<Result>::create(const hrtc::AlgoParam& algo, const ImageModelOptions& options,
                                const PostprocessorFactory& factory) -> UniquePtr<ImageModel> {
  if (!check_options(options, algo.name))
    return nullptr;
  const auto problems = check(algo, !factory);
  KZ_CHECK_RETURN(problems.empty(), nullptr, "ImageModel: invalid config of algo {}: {}", algo.name,
                  core::join(problems));
  auto loaded = load_for_algo(algo, preprocess_device(algo), nullptr);
  KZ_CHECK_RETURN(loaded.has_value(), nullptr,
                  "ImageModel: engine of algo {} does not run on this machine in this build", algo.name);
  UniquePtr<ImageModel> model(new ImageModel(std::move(loaded->context), options));
  if (!model->build(algo, kitzoo::json::Reader{algo.config}.raw(), factory, std::move(loaded->engine)))
    return nullptr;
  return model;
}

template <typename Result>
auto ImageModel<Result>::create(const kitzoo::json::Json& algo, SharedPtr<core::Context> context,
                                const ImageModelOptions& options, const PostprocessorFactory& factory)
    -> UniquePtr<ImageModel> {
  const auto param = read_algo(algo);
  return param ? create(*param, std::move(context), options, factory) : nullptr;
}

template <typename Result>
auto ImageModel<Result>::create(const kitzoo::json::Json& algo, const ImageModelOptions& options,
                                const PostprocessorFactory& factory) -> UniquePtr<ImageModel> {
  const auto param = read_algo(algo);
  return param ? create(*param, options, factory) : nullptr;
}

template <typename Result>
auto ImageModel<Result>::build(const hrtc::AlgoParam& algo, const kitzoo::json::Json& config,
                               const PostprocessorFactory& factory, UniquePtr<engine::Engine> first) -> bool {
  context_->set_current();
  preprocessor_param_ = preprocess_config(config.value("preprocess", kitzoo::json::Json::object()))
                            .get<preprocess::ImagePreprocessorParam>();
  const auto preprocess_num = options_.preprocess;
  const auto engine_num = options_.engine;
  const auto postprocess_num = options_.postprocess;

  const auto& engine = *first;
  algo_name_ = algo.name;
  engine_type_ = engine::engine_type_from(algo.engine.engine_type);
  input_layout_ = engine.proto().input_layout;
  input_names_ = engine.input_names();
  output_names_ = engine.output_names();
  input_protos_ = engine.input_protos();
  output_protos_ = engine.output_protos();

  const auto postprocess_config = config.value("postprocess", kitzoo::json::Json::object());
  for (std::size_t i = 0; i < postprocess_num; ++i) {
    auto postprocessor = factory ? factory(postprocess_config, engine)
                                 : postprocess::create_postprocessor<Result>(
                                       postprocess_config["type"].get_ref<const String&>(), postprocess_config, engine);
    KZ_CHECK_RETURN(postprocessor != nullptr, false, "ImageModel: no postprocessor for algo {}", algo.name);
    postprocessor_pool_.add(std::make_unique<UniquePtr<postprocess::Postprocessor<Result>>>(std::move(postprocessor)));
  }

  // An input set is held from preprocessing through inference, an output set
  // from inference through postprocessing, and a stream for the whole call;
  // a call above the batch runs its batches one after another.
  // Outputs are read on the host; inputs are written there only by the CPU
  // preprocessor (Auto follows the engine's input memory).
  const auto* host_input_engine =
      preprocessor_param_.device == preprocess::ImagePreprocessorType::Cpu ? &engine : nullptr;
  // A batch above 1 has every input sample viewed in place and decoded from
  // the same sample of every output.
  const auto& inputs = engine.input_protos();
  KZ_CHECK_RETURN(inputs.size() == 1 && !inputs.front().shape.empty() && inputs.front().shape[0] >= 1, false,
                  "ImageModel: algo {} needs one image input with a static batch", algo.name);
  batch_ = static_cast<std::size_t>(inputs.front().shape[0]);
  if (batch_ > 1) {
    for (const auto& output : engine.output_protos()) {
      KZ_CHECK_RETURN(!output.shape.empty() && output.shape[0] == inputs.front().shape[0], false,
                      "ImageModel: every output of algo {} needs the input batch {} as its leading dim", algo.name,
                      batch_);
    }
  }

  core::MemoryType input_memory = core::MemoryType::Cpu;
  for (std::size_t i = 0; i < preprocess_num + engine_num; ++i) {
    auto buffers = make_buffers(engine.input_protos(), host_input_engine);
    KZ_CHECK_RETURN(buffers && !buffers->empty(), false, "ImageModel: cannot allocate the inputs of algo {}",
                    algo.name);
    if (i == 0) {
      const auto probe = input_image(*buffers, 0);
      KZ_CHECK_RETURN(probe.has_value(), false,
                      "ImageModel: the engine input of algo {} does not fit the preprocess config", algo.name);
      input_size_ = probe->size();
      input_memory = buffers->front()->memory_type();
    }
    input_pool_.add(std::make_unique<core::Buffers>(std::move(*buffers)));
  }
  // VPC addresses whole DVPP buffers; samples at an offset are not verified.
  KZ_CHECK_RETURN(batch_ == 1 || (input_memory != core::MemoryType::Dvpp &&
                                  preprocessor_param_.device != preprocess::ImagePreprocessorType::Dvpp),
                  false, "ImageModel: the dvpp preprocessor of algo {} supports only a batch of 1", algo.name);
  for (std::size_t i = 0; i < preprocess_num; ++i) {
    auto preprocessor = preprocess::ImagePreprocessor::create(preprocessor_param_.device, input_memory);
    KZ_CHECK_RETURN(preprocessor != nullptr, false,
                    "ImageModel: preprocess device of algo {} is not available in this build", algo.name);
    preprocessor_type_ = preprocessor->type();
    preprocessor_pool_.add(std::make_unique<UniquePtr<preprocess::ImagePreprocessor>>(std::move(preprocessor)));
  }
  for (std::size_t i = 0; i < engine_num + postprocess_num; ++i) {
    auto buffers = make_buffers(engine.output_protos(), &engine);
    KZ_CHECK_RETURN(buffers.has_value(), false, "ImageModel: cannot allocate the outputs of algo {}", algo.name);
    output_pool_.add(std::make_unique<core::Buffers>(std::move(*buffers)));
  }
  for (std::size_t i = 0; i < preprocess_num + engine_num + postprocess_num; ++i) {
    auto stream = context_->create_stream();
    KZ_CHECK_RETURN(stream != nullptr, false, "ImageModel: cannot create stream for algo {}", algo.name);
    stream_pool_.add(std::make_unique<UniquePtr<core::Stream>>(std::move(stream)));
  }

  for (std::size_t i = 1; i < engine_num; ++i) {
    auto extra = first->clone();
    if (extra == nullptr)
      extra = load_engine(algo.engine);
    KZ_CHECK_RETURN(extra != nullptr, false, "ImageModel: cannot load engine {} of algo {}", i, algo.name);
    engine_pool_.add(std::make_unique<UniquePtr<engine::Engine>>(std::move(extra)));
  }
  engine_pool_.add(std::make_unique<UniquePtr<engine::Engine>>(std::move(first)));
  return true;
}

template <typename Result>
auto ImageModel<Result>::create_input_image(const core::Buffer& input) const -> std::optional<core::Image> {
  const auto format = preprocessor_param_.dst_image_format;
  const auto& shape = input.shape();
  const auto nchw = input_layout_ == engine::DataLayout::Nchw;
  if (shape.size() != 4 || shape[0] != 1 || (!is_yuv(format) && is_planar(format) != nchw)) {
    KZ_LOG_ERROR("ImageModel: image input must be batch-1 4-D and match dst_image_format's layout");
    return std::nullopt;
  }
  core::Size size = nchw ? core::Size{static_cast<int>(shape[3]), static_cast<int>(shape[2])}
                         : core::Size{static_cast<int>(shape[2]), static_cast<int>(shape[1])};
  if (is_yuv(format))
    size.height = size.height * 2 / 3;
  const auto& stride = input.stride();
  core::Stride image_stride{stride[0]};
  image_stride.insert(image_stride.end(), stride.begin() + 2, stride.end());
  core::Image image(input.memory()->ref(), format, input.data_type(), size, image_stride);
  if (!image.valid()) {
    KZ_LOG_ERROR("ImageModel: the engine input does not fit a {}x{} image", size.width, size.height);
    return std::nullopt;
  }
  return image;
}

template <typename Result>
auto ImageModel<Result>::input_image(const core::Buffers& input, std::size_t index) const
    -> std::optional<core::Image> {
  // A batch of 1 keeps the engine's own input memory, as RGA and VPC write it directly.
  if (batch_ == 1)
    return create_input_image(*input.front());
  const auto sample = core::batch_sample(*input.front(), index, true);
  if (sample == nullptr)
    return std::nullopt;
  return create_input_image(*sample);
}

template <typename Result>
auto ImageModel<Result>::process_sync(const core::Image& src, const core::Rect& src_rect) -> std::optional<Result> {
  return run<true>({&src, 1}, {&src_rect, 1});
}

template <typename Result>
auto ImageModel<Result>::process_sync(const Vector<core::Image>& srcs, const Vector<core::Rect>& src_rects)
    -> std::optional<Vector<Result>> {
  return run<false>(srcs, src_rects);
}

template <typename Result>
auto ImageModel<Result>::warmup(std::size_t runs) -> bool {
  if (runs == 0)
    return true;
  context_->set_current();
  auto stream_slot = stream_pool_.acquire();
  auto* stream = stream_slot->get();
  const auto input = input_pool_.acquire();
  const auto output = output_pool_.acquire();
  Vector<decltype(engine_pool_.acquire())> engines;
  engines.reserve(options_.engine);
  for (std::size_t i = 0; i < options_.engine; ++i)
    engines.push_back(engine_pool_.acquire());
  for (auto& engine : engines) {
    if (!(*engine)->set_inputs(*input) || !(*engine)->set_outputs(*output))
      return false;
    for (std::size_t r = 0; r < runs; ++r) {
      const auto ok = (*engine)->inference(stream);
      if (!ok || (engine_type_ != engine::EngineType::TensorRt && engine_type_ != engine::EngineType::Cann))
        stream->synchronize();
      if (!ok)
        return false;
    }
  }
  return true;
}

template <typename Result>
template <bool Single>
auto ImageModel<Result>::run(std::span<const core::Image> srcs, std::span<const core::Rect> src_rects)
    -> std::optional<std::conditional_t<Single, Result, Vector<Result>>> {
  KZ_CHECK_RETURN(!srcs.empty(), std::nullopt, "ImageModel: got no images");
  KZ_CHECK_RETURN(src_rects.empty() || src_rects.size() == srcs.size(), std::nullopt,
                  "ImageModel: got {} source rects for {} images", src_rects.size(), srcs.size());
  for (const auto& src : srcs) {
    KZ_CHECK_RETURN(src.valid() && src.size().width > 0 && src.size().height > 0, std::nullopt,
                    "ImageModel: invalid source image");
  }

  context_->set_current();
  auto stream_slot = stream_pool_.acquire();
  Vector<Result> results;
  results.reserve(srcs.size());
  for (std::size_t first = 0; first < srcs.size(); first += batch_) {
    const auto count = std::min(batch_, srcs.size() - first);
    const auto rects = src_rects.empty() ? src_rects : src_rects.subspan(first, count);
    if (!run_batch(srcs.subspan(first, count), rects, stream_slot->get(), results))
      return std::nullopt;
  }
  if constexpr (Single)
    return std::move(results.front());
  else
    return results;
}

template <typename Result>
auto ImageModel<Result>::run_batch(std::span<const core::Image> srcs, std::span<const core::Rect> src_rects,
                                   core::Stream* stream, Vector<Result>& results) -> bool {
  // Only the given images are preprocessed, each straight into its own sample;
  // the samples after them keep stale data and are not decoded.
  Vector<preprocess::ImageTransform> transforms;
  decltype(output_pool_.acquire()) output;
  {
    const auto input = input_pool_.acquire();
    Vector<core::Image> images;
    images.reserve(srcs.size());
    for (std::size_t i = 0; i < srcs.size(); ++i) {
      auto image = input_image(*input, i);
      if (!image)
        return false;
      images.push_back(std::move(*image));
    }
    {
      auto preprocessor = preprocessor_pool_.acquire();
      auto done = (*preprocessor)->process(images, srcs, src_rects, preprocessor_param_, stream);
      // Scratch buffers may be reused on another stream only after this completes.
      stream->synchronize();
      if (!done)
        return false;
      transforms = std::move(*done);
    }

    output = output_pool_.acquire();
    auto engine = engine_pool_.acquire();
    const auto ran = (*engine)->set_inputs(*input) && (*engine)->set_outputs(*output) && (*engine)->inference(stream);
    // TensorRT and CANN already synchronize `stream` after copying host outputs;
    // synchronize on failure or for backends that leave work on `stream`.
    if (!ran || (engine_type_ != engine::EngineType::TensorRt && engine_type_ != engine::EngineType::Cann))
      stream->synchronize();
    if (!ran)
      return false;
  }
  Vector<Result> batch;
  auto postprocessor = postprocessor_pool_.acquire();
  if (!(*postprocessor)->process(batch, *output, transforms, stream))
    return false;
  std::move(batch.begin(), batch.end(), std::back_inserter(results));
  return true;
}

template class ImageModel<postprocess::DetectResultMap>;
template class ImageModel<postprocess::RotatedResultMap>;
template class ImageModel<postprocess::ClassifyResult>;
template class ImageModel<postprocess::EmbeddingResult>;
template class ImageModel<postprocess::KeypointResultMap>;
template class ImageModel<postprocess::SegmentResultMap>;
template class ImageModel<postprocess::OcrResult>;

} // namespace hrt::model
