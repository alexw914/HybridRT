// -----------------------------------------------------------------------------
// HybridRT | C++20 Model Inference Framework
// File: source/model/ocr_model.cpp
// Description: Implements OCR as text detection followed by line recognition,
//              each an ImageModel.
// -----------------------------------------------------------------------------

#include <hrt/model/image_model.hpp>
#include <hrt/model/ocr_model.hpp>

#include <kitzoo/json/reader.hpp>
#include <kitzoo/log/logger.hpp>

#include <algorithm>
#include <cmath>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#if CV_VERSION_MAJOR >= 5
#include <opencv2/geometry.hpp>
#endif

#include "include/core/config.hpp"

namespace hrt::model {

namespace {

using Stage = ImageModel<postprocess::OcrResult>;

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

// `host` (host uint8 BGR/RGB) as a cv::Mat sharing its pixels; empty when unmapped.
auto as_cv_mat(const core::Image& host) -> cv::Mat {
  auto* data = const_cast<void*>(host.memory()->cpu());
  if (data == nullptr)
    return {};
  return {host.size().height, host.size().width, CV_8UC3, data, host.stride()[1]};
}

auto as_image(const cv::Mat& mat, core::ImageFormat format) -> std::optional<core::Image> {
  return core::Image::wrap(core::MemoryType::Cpu, mat.data, format, {mat.cols, mat.rows}, core::DataType::Uint8,
                           mat.step);
}

// PP-OCR perspective warp of a tilted 4-point quad, rotating tall crops 90 degrees CCW.
auto warp_quad(const core::Image& host, const Array<core::Point2f, 4>& points, cv::Mat& out)
    -> std::optional<core::Image> {
  const auto image = as_cv_mat(host);
  KZ_CHECK_RETURN(!image.empty(), std::nullopt, "OcrModel: cannot map host image");
  const auto crop_w =
      static_cast<int>(std::lround(std::max(edge_length(points[0], points[1]), edge_length(points[2], points[3]))));
  const auto crop_h =
      static_cast<int>(std::lround(std::max(edge_length(points[0], points[3]), edge_length(points[1], points[2]))));
  if (crop_w < 2 || crop_h < 2)
    return std::nullopt;
  const auto w = static_cast<float>(crop_w), h = static_cast<float>(crop_h);
  const Array<cv::Point2f, 4> src_pts{
      {{points[0].x, points[0].y}, {points[1].x, points[1].y}, {points[2].x, points[2].y}, {points[3].x, points[3].y}}};
  const Array<cv::Point2f, 4> dst_pts{{{0.0F, 0.0F}, {w, 0.0F}, {w, h}, {0.0F, h}}};
  const auto matrix = cv::getPerspectiveTransform(src_pts.data(), dst_pts.data());
  cv::warpPerspective(image, out, matrix, cv::Size(crop_w, crop_h), cv::INTER_CUBIC, cv::BORDER_REPLICATE);
  if (out.rows >= out.cols * 1.5)
    cv::rotate(out, out, cv::ROTATE_90_COUNTERCLOCKWISE);
  return as_image(out, host.format());
}

// PP-OCR turns crops at least 1.5 times taller than wide counterclockwise into lines.
auto rotate_crop(const core::Image& host, const core::Rect& region, cv::Mat& out) -> std::optional<core::Image> {
  const auto image = as_cv_mat(host);
  KZ_CHECK_RETURN(!image.empty(), std::nullopt, "OcrModel: cannot map host image");
  cv::rotate(image(cv::Rect(region.x, region.y, region.width, region.height)), out, cv::ROTATE_90_COUNTERCLOCKWISE);
  return as_image(out, host.format());
}

// A line image for recognition; an empty `region` takes the whole image.
struct Line {
  core::Image image;
  core::Rect region;
};

} // namespace

struct OcrModel::Impl {
  UniquePtr<Stage> detection;
  UniquePtr<Stage> recognition;
  UniquePtr<preprocess::ImagePreprocessor> host_preprocessor =
      preprocess::ImagePreprocessor::create(preprocess::ImagePreprocessorType::Cpu);
  Vector<core::Image> host_images; // Host BGR copies of sources the lines cannot be read from directly.
  Vector<cv::Mat> crops;           // Warped or rotated crops, reused across calls.
  std::size_t crop_count = 0;      // Crops used by the current call.

  // `src` converted into `host_images[slot]`; nullptr on failure.
  auto host_image(const core::Image& src, std::size_t slot) -> const core::Image*;

  // Tilted quads are perspective-warped, axis-aligned wide lines reference the
  // source region, and tall lines are rotated 90 degrees CCW on the host.
  // `host` is the host copy of `src`, made on first use. Leaves `line` empty to
  // skip a degenerate box; false on failure.
  auto prepare_line(const core::Image& src, const core::Image& source, const core::Image*& host, std::size_t slot,
                    const postprocess::OcrText& text, std::optional<Line>& line) -> bool;

  auto next_crop() -> cv::Mat&;
};

auto OcrModel::Impl::host_image(const core::Image& src, std::size_t slot) -> const core::Image* {
  while (host_images.size() <= slot)
    host_images.emplace_back(core::MemoryType::Cpu, core::ImageFormat::InterBgr);
  auto& host = host_images[slot];
  KZ_CHECK_RETURN(host.reshape(src.size()), nullptr, "OcrModel: cannot allocate host image");
  preprocess::ImagePreprocessorParam param;
  param.dst_image_format = core::ImageFormat::InterBgr;
  param.normalize_type = preprocess::NormalizeType::None;
  KZ_CHECK_RETURN(host_preprocessor->process(host, src, {}, param), nullptr, "OcrModel: cannot copy image to host");
  return &host;
}

auto OcrModel::Impl::prepare_line(const core::Image& src, const core::Image& source, const core::Image*& host,
                                  std::size_t slot, const postprocess::OcrText& text, std::optional<Line>& line)
    -> bool {
  const auto rotated = is_rotated_quad(text.points);
  const auto region = rotated ? std::nullopt : text_region(text.rect, src.size());
  if (!rotated && !region)
    return true;
  if (!rotated && region->height < region->width * 1.5) {
    line = Line{source, *region};
    return true;
  }
  if (host == nullptr) {
    host = is_host_bgr(src) ? &src : host_image(src, slot);
    if (host == nullptr)
      return false;
  }
  if (rotated) {
    if (auto image = warp_quad(*host, text.points, next_crop()))
      line = Line{std::move(*image), {}};
    return true;
  }
  auto image = rotate_crop(*host, *region, next_crop());
  if (!image)
    return false;
  line = Line{std::move(*image), {}};
  return true;
}

auto OcrModel::Impl::next_crop() -> cv::Mat& {
  if (crops.size() <= crop_count)
    crops.resize(crop_count + 1);
  return crops[crop_count++];
}

auto check_ocr_config(const hrtc::AlgoParam& detection, const hrtc::AlgoParam& recognition) -> Vector<String> {
  auto problems = check_stage(detection, "detection");
  const auto rec = check_stage(recognition, "recognition");
  problems.insert(problems.end(), rec.begin(), rec.end());
  return problems;
}

OcrModel::OcrModel() : impl_(std::make_unique<Impl>()) {}

OcrModel::~OcrModel() = default;

auto OcrModel::create(const hrtc::AlgoParam& detection, const hrtc::AlgoParam& recognition) -> UniquePtr<OcrModel> {
  const auto problems = check_ocr_config(detection, recognition);
  KZ_CHECK_RETURN(problems.empty(), nullptr, "OcrModel: invalid config: {}", core::join(problems));
  UniquePtr<OcrModel> model(new OcrModel);
  auto& impl = *model->impl_;
  impl.detection = Stage::create(detection);
  if (impl.detection == nullptr)
    return nullptr;
  impl.recognition = Stage::create(recognition, impl.detection->context());
  KZ_CHECK_RETURN(impl.recognition != nullptr, nullptr, "OcrModel: recognition algo {} does not run with algo {}",
                  recognition.name, detection.name);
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
  auto& impl = *impl_;
  auto detections = impl.detection->process_sync(srcs);
  if (!detections || detections->size() != srcs.size())
    return std::nullopt;

  // Every detected line across the batch is recognized in one call.
  impl.detection->context()->set_current();
  impl.crop_count = 0;
  Vector<postprocess::OcrResult> outputs(srcs.size());
  Vector<Pair<std::size_t, std::size_t>> owners;
  Vector<core::Image> lines;
  Vector<core::Rect> regions;
  for (std::size_t img = 0; img < srcs.size(); ++img) {
    const auto& src = srcs[img];
    auto& texts = (*detections)[img];
    if (texts.empty())
      continue;
    const core::Image* host = nullptr;
    if (!is_host_bgr(src) && !is_native(impl.detection->context()->device_type(), src.memory()->memory_type())) {
      host = impl.host_image(src, img);
      if (host == nullptr)
        return std::nullopt;
    }
    const auto& source = host != nullptr ? *host : src;
    outputs[img].reserve(texts.size());
    for (auto& text : texts) {
      std::optional<Line> line;
      if (!impl.prepare_line(src, source, host, img, text, line))
        return std::nullopt;
      if (!line)
        continue;
      owners.emplace_back(img, outputs[img].size());
      outputs[img].push_back(std::move(text));
      lines.push_back(std::move(line->image));
      regions.push_back(line->region);
    }
  }
  if (lines.empty())
    return outputs;

  auto recognitions = impl.recognition->process_sync(lines, regions);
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
  return impl_->detection->engine_type();
}

auto OcrModel::recognition_engine_type() const -> engine::EngineType {
  return impl_->recognition->engine_type();
}

auto OcrModel::detection_input_size() const -> core::Size {
  return impl_->detection->input_size();
}

auto OcrModel::recognition_input_size() const -> core::Size {
  return impl_->recognition->input_size();
}

auto OcrModel::recognition_batch() const -> std::size_t {
  return impl_->recognition->batch();
}

} // namespace hrt::model
