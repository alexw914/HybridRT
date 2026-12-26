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

// nullptr when the backend is not compiled in or the model does not load.
auto load_engine(const hrtc::EngineParam& param) -> UniquePtr<engine::Engine> {
  auto engine = engine::Engine::create(param.engine_type);
  if (engine == nullptr || !engine->initialize(param))
    return nullptr;
  return engine;
}

// Picks the context serving both the engine and the preprocessor: a device
// engine fixes it, a CPU engine takes the preprocessor's device, and both on
// the CPU get a CPU context. Uses `context` when given, else creates one.
auto engine_context(const hrtc::AlgoParam& algo, core::DeviceType preprocess_device, SharedPtr<core::Context> context)
    -> SharedPtr<core::Context> {
  const auto type = engine::engine_type_from(algo.engine.engine_type);
  KZ_CHECK_RETURN(type != engine::EngineType::Unknown, nullptr, "ImageModel: unknown engine {} in algo {}",
                  algo.engine.engine_type, algo.name);
  const auto engine_device = engine::device_type_of(type);
  KZ_CHECK_RETURN(engine_device == core::DeviceType::Cpu || preprocess_device == core::DeviceType::Cpu ||
                      engine_device == preprocess_device,
                  nullptr, "ImageModel: {} of algo {} and the preprocessor need different devices",
                  algo.engine.engine_type, algo.name);
  const auto device = engine_device != core::DeviceType::Cpu ? engine_device : preprocess_device;
  if (context == nullptr) {
    context = core::Context::create(device);
    KZ_CHECK_RETURN(context != nullptr, nullptr, "ImageModel: device of {} in algo {} is not available",
                    algo.engine.engine_type, algo.name);
    return context;
  }
  KZ_CHECK_RETURN(device == core::DeviceType::Cpu || device == context->device_type(), nullptr,
                  "ImageModel: algo {} does not run on the given context", algo.name);
  return context;
}

// Problems in the config of `algo`; the "postprocess" keys besides type are
// left to a custom factory unless `builtin_postprocess`. When `parsed` is given
// and valid, receives the parsed JSON so callers do not parse twice.
auto check(const hrtc::AlgoParam& algo, bool builtin_postprocess, kitzoo::json::Json* parsed = nullptr)
    -> core::Problems {
  const kitzoo::json::Reader reader{algo.config};
  if (!reader.is_parse_success())
    return {"config: invalid JSON: " + reader.error_info()};
  const auto& config = reader.raw();
  core::Problems problems;
  const auto empty = kitzoo::json::Json::object();
  core::check_json(config, {{"preprocess", empty}, {"postprocess", empty}}, "config", {}, problems);
  if (!problems.empty())
    return problems;
  const auto preprocess = core::preprocess_config(config.value("preprocess", empty));
  const auto postprocess = config.value("postprocess", empty);
  core::check_param<preprocess::ImagePreprocessorParam>(preprocess, "preprocess", {}, problems);
  const auto type = postprocess.find("type");
  if (type == postprocess.end() || !type->is_string()) {
    problems.emplace_back("postprocess.type: expected a string");
  } else if (builtin_postprocess) {
    const auto found = postprocess::check_postprocess_config(type->get_ref<const String&>(), postprocess);
    problems.insert(problems.end(), found.begin(), found.end());
  }
  if (problems.empty() && parsed != nullptr)
    *parsed = config;
  return problems;
}

// Views of the first `count` samples of a batch-`batch` input, made per call as
// they mark the host or device side written; a batch of 1 keeps the engine's
// own input memory, as RGA and VPC write it directly.
auto batch_images(const core::Buffers& inputs, std::size_t batch, std::size_t count, core::ImageFormat format,
                  engine::DataLayout layout) -> std::optional<Vector<core::Image>> {
  Vector<core::Image> images;
  images.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    const auto sample = batch == 1 ? inputs.front() : core::batch_sample(*inputs.front(), i, true);
    auto image = sample != nullptr ? core::create_input_image(*sample, format, layout) : std::nullopt;
    if (!image)
      return std::nullopt;
    images.push_back(std::move(*image));
  }
  return images;
}

// TensorRT and CANN already synchronize `stream` after copying host outputs;
// the other backends may leave work on it.
auto infer(engine::Engine& engine, engine::EngineType type, const core::Buffers& inputs, const core::Buffers& outputs,
           core::Stream* stream) -> bool {
  const auto ran = engine.set_inputs(inputs) && engine.set_outputs(outputs) && engine.inference(stream);
  if (!ran || (type != engine::EngineType::TensorRt && type != engine::EngineType::Cann))
    stream->synchronize();
  return ran;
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
auto ImageModel<Result>::create(const hrtc::AlgoParam& algo, SharedPtr<core::Context> context,
                                const ImageModelOptions& options, const PostprocessorFactory& factory)
    -> UniquePtr<ImageModel> {
  return create(algo, std::move(context), options, factory, true);
}

template <typename Result>
auto ImageModel<Result>::create(const hrtc::AlgoParam& algo, const ImageModelOptions& options,
                                const PostprocessorFactory& factory) -> UniquePtr<ImageModel> {
  return create(algo, nullptr, options, factory, false);
}

template <typename Result>
auto ImageModel<Result>::create(const kitzoo::json::Json& algo, SharedPtr<core::Context> context,
                                const ImageModelOptions& options, const PostprocessorFactory& factory)
    -> UniquePtr<ImageModel> {
  const auto param = hrtc::load_algo(algo);
  KZ_CHECK_RETURN(param.has_value(), nullptr, "ImageModel: cannot read the algo JSON");
  return create(*param, std::move(context), options, factory);
}

template <typename Result>
auto ImageModel<Result>::create(const kitzoo::json::Json& algo, const ImageModelOptions& options,
                                const PostprocessorFactory& factory) -> UniquePtr<ImageModel> {
  const auto param = hrtc::load_algo(algo);
  KZ_CHECK_RETURN(param.has_value(), nullptr, "ImageModel: cannot read the algo JSON");
  return create(*param, options, factory);
}

template <typename Result>
auto ImageModel<Result>::create(const hrtc::AlgoParam& algo, SharedPtr<core::Context> context,
                                const ImageModelOptions& options, const PostprocessorFactory& factory,
                                bool needs_context) -> UniquePtr<ImageModel> {
  KZ_CHECK_RETURN(!needs_context || context != nullptr, nullptr, "ImageModel: algo {} needs a context", algo.name);
  for (const auto num : {options.preprocess, options.engine, options.postprocess})
    KZ_CHECK_RETURN(num >= 1 && num <= kMaxStageNum, nullptr, "ImageModel: stage counts of algo {} must be in [1, {}]",
                    algo.name, kMaxStageNum);
  kitzoo::json::Json config;
  const auto problems = check(algo, !factory, &config);
  KZ_CHECK_RETURN(problems.empty(), nullptr, "ImageModel: invalid config of algo {}: {}", algo.name,
                  core::join(problems));
  const auto pre_param = core::preprocess_config(config.value("preprocess", kitzoo::json::Json::object()))
                             .get<preprocess::ImagePreprocessorParam>();
  context = engine_context(algo, core::device_type_of(pre_param.device), std::move(context));
  if (context == nullptr)
    return nullptr;
  context->set_current();
  auto engine = load_engine(algo.engine);
  KZ_CHECK_RETURN(engine != nullptr, nullptr, "ImageModel: engine of algo {} does not load in this build", algo.name);
  UniquePtr<ImageModel> model(new ImageModel(std::move(context), options));
  model->preprocessor_param_ = pre_param;
  if (!model->build(algo, config, factory, std::move(engine)))
    return nullptr;
  return model;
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
auto ImageModel<Result>::process_sync(const core::Image& src, const core::Rect& src_rect) -> std::optional<Result> {
  auto results = run({&src, 1}, {&src_rect, 1});
  if (!results)
    return std::nullopt;
  return std::move(results->front());
}

template <typename Result>
auto ImageModel<Result>::process_sync(const Vector<core::Image>& srcs, const Vector<core::Rect>& src_rects)
    -> std::optional<Vector<Result>> {
  return run(srcs, src_rects);
}

template <typename Result>
auto ImageModel<Result>::warmup(std::size_t runs) -> bool {
  if (runs == 0)
    return true;
  context_->set_current();
  const auto stream = stream_pool_.acquire();
  const auto input = input_pool_.acquire();
  const auto output = output_pool_.acquire();
  Vector<decltype(engine_pool_.acquire())> engines;
  engines.reserve(options_.engine);
  for (std::size_t i = 0; i < options_.engine; ++i)
    engines.push_back(engine_pool_.acquire());
  for (auto& engine : engines) {
    for (std::size_t r = 0; r < runs; ++r) {
      if (!infer(**engine, engine_type_, *input, *output, stream->get()))
        return false;
    }
  }
  return true;
}

template <typename Result>
auto ImageModel<Result>::build(const hrtc::AlgoParam& algo, const kitzoo::json::Json& config,
                               const PostprocessorFactory& factory, UniquePtr<engine::Engine> first) -> bool {
  const auto& engine = *first;
  algo_name_ = algo.name;
  engine_type_ = engine::engine_type_from(algo.engine.engine_type);
  input_layout_ = engine.proto().input_layout;
  input_names_ = engine.input_names();
  output_names_ = engine.output_names();
  input_protos_ = engine.input_protos();
  output_protos_ = engine.output_protos();

  // A batch above 1 has every input sample viewed in place and decoded from
  // the same sample of every output.
  KZ_CHECK_RETURN(input_protos_.size() == 1 && !input_protos_.front().shape.empty() &&
                      input_protos_.front().shape[0] >= 1,
                  false, "ImageModel: algo {} needs one image input with a static batch", algo.name);
  batch_ = static_cast<std::size_t>(input_protos_.front().shape[0]);
  for (const auto& output : output_protos_) {
    KZ_CHECK_RETURN(batch_ == 1 || (!output.shape.empty() && output.shape[0] == input_protos_.front().shape[0]), false,
                    "ImageModel: every output of algo {} needs the input batch {} as its leading dim", algo.name,
                    batch_);
  }

  const auto postprocess_config = config.value("postprocess", kitzoo::json::Json::object());
  for (std::size_t i = 0; i < options_.postprocess; ++i) {
    auto postprocessor = factory ? factory(postprocess_config, engine)
                                 : postprocess::create_postprocessor<Result>(
                                       postprocess_config["type"].get_ref<const String&>(), postprocess_config, engine);
    KZ_CHECK_RETURN(postprocessor != nullptr, false, "ImageModel: no postprocessor for algo {}", algo.name);
    postprocessor_pool_.add(std::make_unique<UniquePtr<postprocess::Postprocessor<Result>>>(std::move(postprocessor)));
  }

  // An input set is held from preprocessing through inference, an output set
  // from inference through postprocessing, and a stream for the whole call;
  // a call above the batch runs its batches one after another.
  const auto input_num = options_.preprocess + options_.engine;
  const auto output_num = options_.engine + options_.postprocess;
  const auto stream_num = options_.preprocess + options_.engine + options_.postprocess;
  // Outputs are read on the host; inputs are written there only by the CPU
  // preprocessor (Auto follows the engine's input memory).
  const auto* host_input_engine =
      preprocessor_param_.device == preprocess::ImagePreprocessorType::Cpu ? &engine : nullptr;
  auto input_memory = core::MemoryType::Cpu;
  for (std::size_t i = 0; i < input_num; ++i) {
    auto buffers = core::create_buffers(input_protos_, host_input_engine);
    KZ_CHECK_RETURN(buffers && !buffers->empty(), false, "ImageModel: cannot allocate the inputs of algo {}",
                    algo.name);
    if (i == 0) {
      const auto probe = batch_images(*buffers, batch_, 1, preprocessor_param_.dst_image_format, input_layout_);
      KZ_CHECK_RETURN(probe.has_value(), false,
                      "ImageModel: the engine input of algo {} does not fit the preprocess config", algo.name);
      input_size_ = probe->front().size();
      input_memory = buffers->front()->memory_type();
    }
    input_pool_.add(std::make_unique<core::Buffers>(std::move(*buffers)));
  }
  for (std::size_t i = 0; i < output_num; ++i) {
    auto buffers = core::create_buffers(output_protos_, &engine);
    KZ_CHECK_RETURN(buffers.has_value(), false, "ImageModel: cannot allocate the outputs of algo {}", algo.name);
    output_pool_.add(std::make_unique<core::Buffers>(std::move(*buffers)));
  }
  for (std::size_t i = 0; i < stream_num; ++i) {
    auto stream = context_->create_stream();
    KZ_CHECK_RETURN(stream != nullptr, false, "ImageModel: cannot create stream for algo {}", algo.name);
    stream_pool_.add(std::make_unique<UniquePtr<core::Stream>>(std::move(stream)));
  }

  // VPC addresses whole DVPP buffers; samples at an offset are not verified.
  KZ_CHECK_RETURN(batch_ == 1 || (input_memory != core::MemoryType::Dvpp &&
                                  preprocessor_param_.device != preprocess::ImagePreprocessorType::Dvpp),
                  false, "ImageModel: the dvpp preprocessor of algo {} supports only a batch of 1", algo.name);
  for (std::size_t i = 0; i < options_.preprocess; ++i) {
    auto preprocessor = preprocess::ImagePreprocessor::create(preprocessor_param_.device, input_memory);
    KZ_CHECK_RETURN(preprocessor != nullptr, false,
                    "ImageModel: preprocess device of algo {} is not available in this build", algo.name);
    if (i == 0)
      preprocessor_type_ = preprocessor->type();
    preprocessor_pool_.add(std::make_unique<UniquePtr<preprocess::ImagePreprocessor>>(std::move(preprocessor)));
  }

  for (std::size_t i = 1; i < options_.engine; ++i) {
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
auto ImageModel<Result>::run(std::span<const core::Image> srcs, std::span<const core::Rect> src_rects)
    -> std::optional<Vector<Result>> {
  KZ_CHECK_RETURN(!srcs.empty(), std::nullopt, "ImageModel: got no images");
  KZ_CHECK_RETURN(src_rects.empty() || src_rects.size() == srcs.size(), std::nullopt,
                  "ImageModel: got {} source rects for {} images", src_rects.size(), srcs.size());
  for (const auto& src : srcs) {
    KZ_CHECK_RETURN(src.valid() && src.size().width > 0 && src.size().height > 0, std::nullopt,
                    "ImageModel: invalid source image");
  }

  context_->set_current();
  const auto stream = stream_pool_.acquire();
  Vector<Result> results;
  results.reserve(srcs.size());
  for (std::size_t first = 0; first < srcs.size(); first += batch_) {
    const auto count = std::min(batch_, srcs.size() - first);
    const auto rects = src_rects.empty() ? src_rects : src_rects.subspan(first, count);
    if (!run_batch(srcs.subspan(first, count), rects, stream->get(), results))
      return std::nullopt;
  }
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
    auto images = batch_images(*input, batch_, srcs.size(), preprocessor_param_.dst_image_format, input_layout_);
    if (!images)
      return false;
    {
      auto preprocessor = preprocessor_pool_.acquire();
      auto done = (*preprocessor)->process(*images, srcs, src_rects, preprocessor_param_, stream);
      // Scratch buffers may be reused on another stream only after this completes.
      stream->synchronize();
      if (!done)
        return false;
      transforms = std::move(*done);
    }
    output = output_pool_.acquire();
    auto engine = engine_pool_.acquire();
    if (!infer(**engine, engine_type_, *input, *output, stream))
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
