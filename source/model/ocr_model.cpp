// -----------------------------------------------------------------------------
// HybridRT | C++20 Model Inference Framework
// File: source/model/ocr_model.cpp
// Description: Implements sequential OCR over detection and recognition stages
//              with reusable buffers and no pools.
// -----------------------------------------------------------------------------

#include <hrt/core/context.hpp>
#include <hrt/engine/engine.hpp>
#include <hrt/model/image_model.hpp>
#include <hrt/model/ocr_model.hpp>
#include <hrt/postprocess/postprocessor_factory.hpp>
#include <hrt/preprocess/image_preprocessor.hpp>

#include <kitzoo/json/reader.hpp>
#include <kitzoo/log/logger.hpp>

#include <algorithm>
#include <cmath>
#include <iterator>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#if CV_VERSION_MAJOR >= 5
#include <opencv2/geometry.hpp>
#endif
#include <span>

#include "include/core/batch_scheduler.hpp"
#include "include/core/config.hpp"

namespace hrt::model {

namespace {

auto check_stage(const hrtc::AlgoParam& algo, std::string_view stage) -> core::Problems {
  auto problems = check_algo_config(algo);
  if (!problems.empty())
    return problems;
  const kitzoo::json::Reader reader{algo.config};
  const auto& post = reader.raw()["postprocess"];
  if (post.value("type", String{}) != "Ocr" || post.value("stage", String{}) != stage)
    problems.emplace_back("postprocess: expected Ocr " + String(stage));
  return problems;
}

// Single-threaded inference stage: one engine, one preprocessor, one postprocessor,
// and one pre-bound pair of IO buffer sets.
struct Stage {
  engine::EngineType engine_type = engine::EngineType::Unknown;
  preprocess::ImagePreprocessorParam preprocessor_param;
  UniquePtr<engine::Engine> engine;
  UniquePtr<preprocess::ImagePreprocessor> preprocessor;
  UniquePtr<postprocess::OcrPostprocessor> postprocessor;
  core::Buffers inputs;
  core::Buffers outputs;
  Vector<core::Image> input_images;
  std::size_t batch = 1;
  core::Size input_size;

  auto init(const hrtc::AlgoParam& algo, SharedPtr<core::Context>& context, std::string_view context_owner) -> bool {
    const kitzoo::json::Reader reader{algo.config};
    const auto& config = reader.raw();
    preprocessor_param = core::preprocess_config(config.value("preprocess", kitzoo::json::Json::object()))
                             .get<preprocess::ImagePreprocessorParam>();
    engine_type = engine::engine_type_from(algo.engine.engine_type);
    if (engine_type == engine::EngineType::Unknown)
      return false;
    const auto engine_device = engine::device_type_of(engine_type);
    const auto pre_device = core::device_type_of(preprocessor_param.device);
    if (engine_device != core::DeviceType::Cpu && pre_device != core::DeviceType::Cpu && engine_device != pre_device) {
      KZ_LOG_ERROR("OcrModel: {} of algo {} and the preprocessor need different devices", algo.engine.engine_type,
                   algo.name);
      return false;
    }
    const auto device = engine_device != core::DeviceType::Cpu ? engine_device : pre_device;
    if (context == nullptr) {
      context = core::Context::create(device);
      KZ_CHECK_RETURN(context != nullptr, false, "OcrModel: device of {} in algo {} is not available",
                      algo.engine.engine_type, algo.name);
    } else if (device != core::DeviceType::Cpu && device != context->device_type()) {
      KZ_LOG_ERROR("OcrModel: algo {} does not run on the device of algo {}", algo.name, context_owner);
      return false;
    }
    context->set_current();
    engine = engine::Engine::create(engine_type);
    if (engine == nullptr || !engine->initialize(algo.engine))
      return false;

    const auto& post_config = config["postprocess"];
    postprocessor = postprocess::create_postprocessor<postprocess::OcrResult>(
        post_config["type"].get_ref<const String&>(), post_config, *engine);
    KZ_CHECK_RETURN(postprocessor != nullptr, false, "OcrModel: no postprocessor for algo {}", algo.name);

    const auto& input_protos = engine->input_protos();
    KZ_CHECK_RETURN(input_protos.size() == 1 && !input_protos.front().shape.empty() &&
                        input_protos.front().shape[0] >= 1,
                    false, "OcrModel: algo {} needs one image input with a static batch", algo.name);
    batch = static_cast<std::size_t>(input_protos.front().shape[0]);
    if (batch > 1) {
      for (const auto& output : engine->output_protos()) {
        KZ_CHECK_RETURN(!output.shape.empty() && output.shape[0] == input_protos.front().shape[0], false,
                        "OcrModel: every output of algo {} needs the input batch {} as its leading dim", algo.name,
                        batch);
      }
    }

    const auto* host_input_engine =
        preprocessor_param.device == preprocess::ImagePreprocessorType::Cpu ? engine.get() : nullptr;
    auto in_buffers = core::create_buffers(input_protos, host_input_engine);
    auto out_buffers = core::create_buffers(engine->output_protos(), engine.get());
    KZ_CHECK_RETURN(in_buffers && !in_buffers->empty() && out_buffers, false,
                    "OcrModel: cannot allocate IO buffers for algo {}", algo.name);
    inputs = std::move(*in_buffers);
    outputs = std::move(*out_buffers);

    const auto input_memory = inputs.front()->memory_type();
    KZ_CHECK_RETURN(batch == 1 || (input_memory != core::MemoryType::Dvpp &&
                                   preprocessor_param.device != preprocess::ImagePreprocessorType::Dvpp),
                    false, "OcrModel: the dvpp preprocessor of algo {} supports only a batch of 1", algo.name);

    input_images.clear();
    input_images.reserve(batch);
    const auto layout = engine->proto().input_layout;
    for (std::size_t i = 0; i < batch; ++i) {
      std::optional<core::Image> image;
      if (batch == 1) {
        image = core::create_input_image(*inputs.front(), preprocessor_param.dst_image_format, layout);
      } else {
        const auto sample = core::batch_sample(*inputs.front(), i, true);
        if (sample != nullptr)
          image = core::create_input_image(*sample, preprocessor_param.dst_image_format, layout);
      }
      KZ_CHECK_RETURN(image.has_value(), false,
                      "OcrModel: the engine input of algo {} does not fit the preprocess config", algo.name);
      input_images.push_back(std::move(*image));
    }
    input_size = input_images.front().size();

    preprocessor = preprocess::ImagePreprocessor::create(preprocessor_param.device, input_memory);
    KZ_CHECK_RETURN(preprocessor != nullptr, false,
                    "OcrModel: preprocess device of algo {} is not available in this build", algo.name);
    return engine->set_inputs(inputs) && engine->set_outputs(outputs);
  }

  auto run(std::span<const core::Image> srcs, std::span<const core::Rect> src_rects, core::Stream* stream)
      -> std::optional<Vector<postprocess::OcrResult>> {
    KZ_CHECK_RETURN(!srcs.empty(), std::nullopt, "OcrModel: got no images");
    KZ_CHECK_RETURN(src_rects.empty() || src_rects.size() == srcs.size(), std::nullopt,
                    "OcrModel: got {} source rects for {} images", src_rects.size(), srcs.size());
    for (const auto& src : srcs) {
      KZ_CHECK_RETURN(src.valid() && src.size().width > 0 && src.size().height > 0, std::nullopt,
                      "OcrModel: invalid source image");
    }

    Vector<postprocess::OcrResult> results;
    results.reserve(srcs.size());
    for (std::size_t first = 0; first < srcs.size(); first += batch) {
      const auto count = std::min(batch, srcs.size() - first);
      const auto dsts = std::span<core::Image>(input_images.data(), count);
      const auto chunk = srcs.subspan(first, count);
      const auto rects = src_rects.empty() ? src_rects : src_rects.subspan(first, count);
      auto transforms = preprocessor->process(dsts, chunk, rects, preprocessor_param, stream);
      stream->synchronize();
      if (!transforms)
        return std::nullopt;
      const auto ran = engine->inference(stream);
      if (!ran || (engine_type != engine::EngineType::TensorRt && engine_type != engine::EngineType::Cann))
        stream->synchronize();
      if (!ran)
        return std::nullopt;
      Vector<postprocess::OcrResult> decoded;
      if (!postprocessor->process(decoded, outputs, *transforms, stream))
        return std::nullopt;
      std::move(decoded.begin(), decoded.end(), std::back_inserter(results));
    }
    return results;
  }
};

// The box clipped to the source image and truncated to whole pixels like PP-OCR;
// degenerate boxes smaller than 2 x 2 pixels are skipped.
auto text_region(const core::Rect2f& rect, core::Size size) -> std::optional<core::Rect> {
  if (!std::isfinite(rect.x) || !std::isfinite(rect.y) || !std::isfinite(rect.width) || !std::isfinite(rect.height))
    return std::nullopt;
  const auto x0 = std::clamp(static_cast<int>(rect.x), 0, size.width);
  const auto y0 = std::clamp(static_cast<int>(rect.y), 0, size.height);
  const auto x1 = std::clamp(static_cast<int>(rect.x + rect.width), 0, size.width);
  const auto y1 = std::clamp(static_cast<int>(rect.y + rect.height), 0, size.height);
  const core::Rect region{x0, y0, x1 - x0, y1 - y0};
  if (region.width < 2 || region.height < 2)
    return std::nullopt;
  return region;
}

auto edge_length(const core::Point2f& a, const core::Point2f& b) -> float {
  return std::hypot(a.x - b.x, a.y - b.y);
}

// True when `points` holds a valid tilted quad rather than an axis-aligned box.
auto is_rotated_quad(const Array<core::Point2f, 4>& points) -> bool {
  for (const auto& point : points) {
    if (!std::isfinite(point.x) || !std::isfinite(point.y))
      return false;
  }
  const auto w = std::max(edge_length(points[0], points[1]), edge_length(points[2], points[3]));
  const auto h = std::max(edge_length(points[0], points[3]), edge_length(points[1], points[2]));
  if (w < 2.0F || h < 2.0F)
    return false;
  return std::abs(points[0].y - points[1].y) >= 1.0F || std::abs(points[0].x - points[3].x) >= 1.0F;
}

auto is_host_bgr(const core::Image& image) -> bool {
  return image.memory()->have_cpu() && image.data_type() == core::DataType::Uint8 &&
         (image.format() == core::ImageFormat::InterBgr || image.format() == core::ImageFormat::InterRgb);
}

// Memory the preprocessors of a `device` context read without staging it.
auto is_native(core::DeviceType device, core::MemoryType type) -> bool {
  switch (device) {
  case core::DeviceType::Cpu:
    return type == core::MemoryType::Cpu || type == core::MemoryType::DmaBuffer;
  case core::DeviceType::Cuda:
    return type == core::MemoryType::Cuda;
  case core::DeviceType::Ascend:
    return type == core::MemoryType::Dvpp;
  }
  return false;
}

} // namespace

struct OcrModel::Impl {
  SharedPtr<core::Context> context;
  UniquePtr<core::Stream> stream;
  Stage detection;
  Stage recognition;
  UniquePtr<preprocess::ImagePreprocessor> host_preprocessor =
      preprocess::ImagePreprocessor::create(preprocess::ImagePreprocessorType::Cpu);
  Vector<core::Image> host_images; // Converted host BGR copies for non-host batch sources.
  Vector<cv::Mat> crops;           // Warped or rotated crops owned for the duration of the call.

  // src when it is host uint8 BGR/RGB, else src converted into `host_images[slot]`.
  auto host_image(const core::Image& src, std::size_t slot) -> const core::Image*;

  // PP-OCR perspective warp of a tilted 4-point quad, rotating tall crops 90 degrees CCW.
  auto warp_quad(const core::Image& host_src, const Array<core::Point2f, 4>& points, cv::Mat& out)
      -> std::optional<core::Image>;

  // PP-OCR turns crops at least 1.5 times taller than wide counterclockwise into lines.
  auto rotate_crop(const core::Image& host_src, const core::Rect& region, cv::Mat& out) -> std::optional<core::Image>;
};

auto OcrModel::Impl::host_image(const core::Image& src, std::size_t slot) -> const core::Image* {
  if (is_host_bgr(src))
    return &src;
  context->set_current();
  auto& host = host_images[slot];
  KZ_CHECK_RETURN(host.reshape(src.size()), nullptr, "OcrModel: cannot allocate host image");
  preprocess::ImagePreprocessorParam param;
  param.dst_image_format = core::ImageFormat::InterBgr;
  param.normalize_type = preprocess::NormalizeType::None;
  return host_preprocessor->process(host, src, {}, param) ? &host : nullptr;
}

auto OcrModel::Impl::warp_quad(const core::Image& host_src, const Array<core::Point2f, 4>& points, cv::Mat& out)
    -> std::optional<core::Image> {
  auto* data = static_cast<std::uint8_t*>(const_cast<void*>(host_src.memory()->cpu()));
  KZ_CHECK_RETURN(data != nullptr, std::nullopt, "OcrModel: cannot map host image");
  const auto crop_w =
      static_cast<int>(std::lround(std::max(edge_length(points[0], points[1]), edge_length(points[2], points[3]))));
  const auto crop_h =
      static_cast<int>(std::lround(std::max(edge_length(points[0], points[3]), edge_length(points[1], points[2]))));
  if (crop_w < 2 || crop_h < 2)
    return std::nullopt;
  const cv::Mat image(host_src.size().height, host_src.size().width, CV_8UC3, data, host_src.stride()[1]);
  const Array<cv::Point2f, 4> src_pts{
      {{points[0].x, points[0].y}, {points[1].x, points[1].y}, {points[2].x, points[2].y}, {points[3].x, points[3].y}}};
  const Array<cv::Point2f, 4> dst_pts{{{0.0F, 0.0F},
                                       {static_cast<float>(crop_w), 0.0F},
                                       {static_cast<float>(crop_w), static_cast<float>(crop_h)},
                                       {0.0F, static_cast<float>(crop_h)}}};
  const auto matrix = cv::getPerspectiveTransform(src_pts.data(), dst_pts.data());
  cv::warpPerspective(image, out, matrix, cv::Size(crop_w, crop_h), cv::INTER_CUBIC, cv::BORDER_REPLICATE);
  if (out.rows >= out.cols * 1.5)
    cv::rotate(out, out, cv::ROTATE_90_COUNTERCLOCKWISE);
  return core::Image::wrap(core::MemoryType::Cpu, out.data, host_src.format(), {out.cols, out.rows},
                           core::DataType::Uint8, out.step);
}

auto OcrModel::Impl::rotate_crop(const core::Image& host_src, const core::Rect& region, cv::Mat& out)
    -> std::optional<core::Image> {
  auto* data = static_cast<std::uint8_t*>(const_cast<void*>(host_src.memory()->cpu()));
  KZ_CHECK_RETURN(data != nullptr, std::nullopt, "OcrModel: cannot map host image");
  const cv::Mat image(host_src.size().height, host_src.size().width, CV_8UC3, data, host_src.stride()[1]);
  cv::rotate(image(cv::Rect(region.x, region.y, region.width, region.height)), out, cv::ROTATE_90_COUNTERCLOCKWISE);
  return core::Image::wrap(core::MemoryType::Cpu, out.data, host_src.format(), {out.cols, out.rows},
                           core::DataType::Uint8, out.step);
}

auto check_ocr_config(const hrtc::AlgoParam& detection, const hrtc::AlgoParam& recognition) -> Vector<String> {
  auto problems = check_stage(detection, "detection");
  const auto rec = check_stage(recognition, "recognition");
  problems.insert(problems.end(), rec.begin(), rec.end());
  return problems;
}

OcrModel::OcrModel() : impl_(std::make_unique<Impl>()) {}

OcrModel::~OcrModel() {
  if (impl_ != nullptr && impl_->context != nullptr)
    impl_->context->set_current();
}

auto OcrModel::create(const hrtc::AlgoParam& detection, const hrtc::AlgoParam& recognition) -> UniquePtr<OcrModel> {
  const auto problems = check_ocr_config(detection, recognition);
  KZ_CHECK_RETURN(problems.empty(), nullptr, "OcrModel: invalid config: {}", core::join(problems));
  UniquePtr<OcrModel> model(new OcrModel);
  if (!model->impl_->detection.init(detection, model->impl_->context, detection.name))
    return nullptr;
  if (!model->impl_->recognition.init(recognition, model->impl_->context, detection.name))
    return nullptr;
  model->impl_->stream = model->impl_->context->create_stream();
  KZ_CHECK_RETURN(model->impl_->stream != nullptr, nullptr, "OcrModel: cannot create stream");
  return model;
}

auto OcrModel::create(const hrtc::Package& package, std::string_view detection, std::string_view recognition)
    -> UniquePtr<OcrModel> {
  const auto* det = package.find(detection);
  const auto* rec = package.find(recognition);
  KZ_CHECK_RETURN(det != nullptr && rec != nullptr, nullptr, "OcrModel: detection or recognition algo is missing");
  return create(*det, *rec);
}

auto OcrModel::process_sync(const core::Image& src) -> std::optional<postprocess::OcrResult> {
  auto results = process_sync(Vector<core::Image>{src});
  if (!results || results->size() != 1)
    return std::nullopt;
  return std::move(results->front());
}

auto OcrModel::process_sync(const Vector<core::Image>& srcs) -> std::optional<Vector<postprocess::OcrResult>> {
  if (srcs.empty())
    return Vector<postprocess::OcrResult>{};
  impl_->context->set_current();
  auto detections = impl_->detection.run(srcs, {}, impl_->stream.get());
  if (!detections || detections->size() != srcs.size())
    return std::nullopt;

  // Prepare every detected line across the batch: tilted quads are perspective-warped,
  // axis-aligned wide lines reference the source ROI, and tall lines are rotated 90 deg CCW.
  if (impl_->host_images.size() < srcs.size()) {
    impl_->host_images.reserve(srcs.size());
    while (impl_->host_images.size() < srcs.size())
      impl_->host_images.emplace_back(core::MemoryType::Cpu, core::ImageFormat::InterBgr);
  }
  Vector<postprocess::OcrResult> outputs(srcs.size());
  Vector<Pair<std::size_t, std::size_t>> owners;
  Vector<core::Image> lines;
  Vector<core::Rect> regions;
  Vector<const core::Image*> hosts(srcs.size(), nullptr);
  std::size_t crop_count = 0;

  for (std::size_t img = 0; img < srcs.size(); ++img) {
    const auto& src = srcs[img];
    auto& det = (*detections)[img];
    if (det.empty())
      continue;
    const core::Image* source = &src;
    if (!is_host_bgr(src) && !is_native(impl_->context->device_type(), src.memory()->memory_type())) {
      hosts[img] = impl_->host_image(src, img);
      if (hosts[img] == nullptr)
        return std::nullopt;
      source = hosts[img];
    }
    outputs[img].reserve(det.size());
    for (auto& text : det) {
      if (is_rotated_quad(text.points)) {
        if (hosts[img] == nullptr)
          hosts[img] = impl_->host_image(src, img);
        if (impl_->crops.size() <= crop_count)
          impl_->crops.resize(crop_count + 1);
        const auto warped =
            hosts[img] != nullptr ? impl_->warp_quad(*hosts[img], text.points, impl_->crops[crop_count]) : std::nullopt;
        if (!warped)
          continue;
        ++crop_count;
        owners.emplace_back(img, outputs[img].size());
        outputs[img].push_back(std::move(text));
        lines.push_back(*warped);
        regions.emplace_back();
        continue;
      }
      const auto region = text_region(text.rect, src.size());
      if (!region)
        continue;
      if (region->height < region->width * 1.5) {
        owners.emplace_back(img, outputs[img].size());
        outputs[img].push_back(std::move(text));
        lines.push_back(*source);
        regions.push_back(*region);
        continue;
      }
      if (hosts[img] == nullptr)
        hosts[img] = impl_->host_image(src, img);
      if (impl_->crops.size() <= crop_count)
        impl_->crops.resize(crop_count + 1);
      const auto rotated =
          hosts[img] != nullptr ? impl_->rotate_crop(*hosts[img], *region, impl_->crops[crop_count++]) : std::nullopt;
      if (!rotated)
        return std::nullopt;
      owners.emplace_back(img, outputs[img].size());
      outputs[img].push_back(std::move(text));
      lines.push_back(*rotated);
      regions.emplace_back();
    }
  }
  if (lines.empty())
    return outputs;

  auto recognitions = impl_->recognition.run(lines, regions, impl_->stream.get());
  if (!recognitions || recognitions->size() != lines.size())
    return std::nullopt;
  for (std::size_t i = 0; i < lines.size(); ++i) {
    auto& recognition = (*recognitions)[i];
    if (recognition.size() != 1)
      return std::nullopt;
    auto& target = outputs[owners[i].first][owners[i].second];
    target.text = std::move(recognition.front().text);
    target.recognition_score = recognition.front().recognition_score;
  }
  return outputs;
}

auto OcrModel::detection_engine_type() const -> engine::EngineType {
  return impl_->detection.engine_type;
}

auto OcrModel::recognition_engine_type() const -> engine::EngineType {
  return impl_->recognition.engine_type;
}

auto OcrModel::detection_input_size() const -> core::Size {
  return impl_->detection.input_size;
}

auto OcrModel::recognition_input_size() const -> core::Size {
  return impl_->recognition.input_size;
}

auto OcrModel::recognition_batch() const -> std::size_t {
  return impl_->recognition.batch;
}

} // namespace hrt::model
