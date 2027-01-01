// -----------------------------------------------------------------------------
// HybridRT | C++20 Model Inference Framework
// File: source/postprocess/keypoint/general_keypoint.cpp
// Description: Implements top-down keypoint decoding from heatmaps, SimCC
//              distributions or coordinate outputs.
// -----------------------------------------------------------------------------

#include <kitzoo/core/macro.hpp>
#include <kitzoo/log/logger.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <opencv2/imgproc.hpp>

#include "include/postprocess/common.hpp"
#include "include/postprocess/postprocessor_creators.hpp"
#include "include/postprocess/postprocessor_params.hpp"

namespace hrt::postprocess {

namespace {

enum class KeypointOutput {
  Heatmap,           // One heatmap per keypoint: [.., K, H, W] (HRNet, SimpleBaseline, ViTPose).
  HeatmapUdp,        // Heatmaps of UDP-trained models (HRNet-UDP); corner cells align with the input corners.
  Simcc,             // SimCC x and y distributions: [1, K, W * r] and [1, K, H * r] (RTMPose).
  PointWithVisible,  // SimCC-style x, y and visibility distributions: three [1, K, bins].
  PointChannelFirst, // Normalized coordinates as x row then y row: [.., 2, K].
  PointChannelLast,  // Normalized (x, y) pairs: [.., K, 2].
};

NLOHMANN_JSON_SERIALIZE_ENUM(KeypointOutput, {
                                                 {KeypointOutput::Heatmap, "heatmap"},
                                                 {KeypointOutput::HeatmapUdp, "heatmap_udp"},
                                                 {KeypointOutput::Simcc, "simcc"},
                                                 {KeypointOutput::PointWithVisible, "point_with_visible"},
                                                 {KeypointOutput::PointChannelFirst, "point_channel_first"},
                                                 {KeypointOutput::PointChannelLast, "point_channel_last"},
                                             })

enum class HeatmapRefine {
  None,
  Dark,
};

NLOHMANN_JSON_SERIALIZE_ENUM(HeatmapRefine, {
                                                {HeatmapRefine::None, "none"},
                                                {HeatmapRefine::Dark, "dark"},
                                            })

// heatmap_refine applies to heatmaps; score_activation and keypoint_threshold
// to heatmap and simcc scores, whose keypoints are visible at or above the threshold.
struct GeneralKeypointParam {
  KeypointOutput general_keypoint_type = KeypointOutput::Heatmap;
  HeatmapRefine heatmap_refine = HeatmapRefine::Dark;
  ScoreActivation score_activation = ScoreActivation::None;
  float keypoint_threshold = 0.0F;
};

NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(GeneralKeypointParam, general_keypoint_type, heatmap_refine,
                                                score_activation, keypoint_threshold)

auto argmax(const float* begin, std::int64_t count) -> std::int64_t {
  return std::distance(begin, std::max_element(begin, begin + count));
}

// One contiguous output sample: float32, or int8 ranked as integers
// (positive scale) and dequantized only where a value is used.
class OutputValues {
public:
  OutputValues() = default;
  explicit OutputValues(const float* data) : data_(data) {}
  OutputValues(const core::Buffer& buffer, std::size_t index)
      : data_(sample_data(buffer, index)), int8_(true), scale_(buffer.scale()), zero_point_(buffer.zero_point()) {}

  // float32 data; only for float outputs.
  KZ_NODISCARD auto floats() const -> const float* { return static_cast<const float*>(data_); }

  KZ_NODISCARD auto argmax(std::int64_t first, std::int64_t count) const -> std::int64_t {
    if (!int8_)
      return postprocess::argmax(floats() + first, count);
    return static_cast<std::int64_t>(
        first_max(static_cast<const std::int8_t*>(data_) + first, static_cast<std::size_t>(count)));
  }

  KZ_NODISCARD auto operator[](std::int64_t index) const -> float {
    return int8_ ? core::dequantize(static_cast<const std::int8_t*>(data_)[index], scale_, zero_point_)
                 : floats()[index];
  }

private:
  const void* data_ = nullptr;
  bool int8_ = false;
  float scale_ = 1.0F;
  std::int32_t zero_point_ = 0;
};

class GeneralKeypoint final : public KeypointPostprocessor {
public:
  auto init(const kitzoo::json::Json& config, const engine::Engine& engine) -> bool override {
    if (!is_float_outputs(engine, "general_keypoint"))
      return false;
    param_ = config.get<GeneralKeypointParam>();
    const auto type = param_.general_keypoint_type;
    if (engine.proto().output_layout != engine::DataLayout::Nchw) {
      KZ_LOG_ERROR("general_keypoint: needs NCHW outputs");
      return false;
    }
    const auto& outputs = engine.output_protos();
    KZ_CHECK_RETURN(!outputs.empty(), false, "general_keypoint: needs at least one output");
    KZ_CHECK_RETURN(type != KeypointOutput::Simcc || outputs.size() == 2, false,
                    "general_keypoint: simcc needs 2 outputs (x, y)");
    KZ_CHECK_RETURN(type != KeypointOutput::PointWithVisible || outputs.size() == 3, false,
                    "general_keypoint: point_with_visible needs 3 outputs");
    const auto batch = engine.input_protos().front().shape.front();
    for (const auto& output : outputs) {
      const auto& shape = output.shape;
      const auto heatmap = type == KeypointOutput::Heatmap || type == KeypointOutput::HeatmapUdp;
      const std::size_t dimensions = heatmap ? 3 : 2;
      KZ_CHECK_RETURN(
          shape.size() >= dimensions &&
              std::all_of(shape.begin(), shape.end(), [](std::int64_t value) -> bool { return value > 0; }) &&
              (shape.size() == dimensions
                   ? batch == 1
                   : shape.front() == batch &&
                         std::all_of(shape.begin() + 1, shape.end() - static_cast<std::ptrdiff_t>(dimensions),
                                     [](std::int64_t value) -> bool { return value == 1; })),
          false, "general_keypoint: needs positive dimensions, matching batch and one keypoint set per sample");
      switch (type) {
      case KeypointOutput::Heatmap:
      case KeypointOutput::HeatmapUdp:
        KZ_CHECK_RETURN(shape[shape.size() - 2] <= std::numeric_limits<int>::max() &&
                            shape.back() <= std::numeric_limits<int>::max(),
                        false, "general_keypoint: heatmap dimensions exceed OpenCV limits");
        KZ_CHECK_RETURN(type != KeypointOutput::HeatmapUdp || (shape[shape.size() - 2] > 1 && shape.back() > 1), false,
                        "general_keypoint: heatmap_udp needs at least 2 x 2 maps");
        break;
      case KeypointOutput::PointChannelFirst:
        KZ_CHECK_RETURN(shape[shape.size() - 2] == 2, false, "general_keypoint: needs [..., 2, K] coordinates");
        break;
      case KeypointOutput::PointChannelLast:
        KZ_CHECK_RETURN(shape.back() == 2, false, "general_keypoint: needs [..., K, 2] coordinates");
        break;
      case KeypointOutput::Simcc:
      case KeypointOutput::PointWithVisible:
        KZ_CHECK_RETURN(shape.size() == 3 && shape[1] == outputs[0].shape[1], false,
                        "general_keypoint: needs [batch, K, bins] outputs with matching K");
        break;
      }
    }
    KZ_CHECK_RETURN(type != KeypointOutput::PointWithVisible || outputs[2].shape[2] == 3, false,
                    "general_keypoint: visibility needs 3 states (unlabeled, invisible, visible)");
    scratch_ = create_scratch(engine);
    data_.resize(outputs.size());
    return true;
  }

  KZ_NODISCARD auto check_config(const kitzoo::json::Json& config) const -> Vector<String> override {
    core::Problems problems;
    core::check_param<GeneralKeypointParam>(config, "postprocess", {"type"}, problems);
    if (problems.empty() && config.get<GeneralKeypointParam>().score_activation == ScoreActivation::Softmax)
      problems.emplace_back("postprocess.score_activation: softmax is not supported for keypoints");
    return problems;
  }

protected:
  auto decode(KeypointResultMap& result, const core::Buffers& outputs, std::size_t index,
              const preprocess::ImageTransform& transform) -> bool override {
    const auto type = param_.general_keypoint_type;
    const auto heatmap = type == KeypointOutput::Heatmap || type == KeypointOutput::HeatmapUdp;
    for (std::size_t i = 0; i < outputs.size(); ++i) {
      const auto& output = *outputs[i];
      // Contiguous int8 outputs are read in place, except heatmaps, which DARK refines as float maps.
      // Outputs without a batch dimension ([K, H, W] or [2, K], batch 1) are one sample.
      const auto unbatched = output.shape().size() == (heatmap ? 3U : 2U);
      if (!heatmap && output.data_type() == core::DataType::Int8 && output.is_contiguous() && output.scale() > 0.0F)
        data_[i] = OutputValues(output, index);
      else if (unbatched)
        data_[i] = OutputValues(output_floats(output, scratch_[i]));
      else
        data_[i] = OutputValues(sample_floats(output, index, scratch_[i]));
    }
    auto& objects = result[0];
    switch (type) {
    case KeypointOutput::Heatmap:
    case KeypointOutput::HeatmapUdp:
      for (std::size_t i = 0; i < outputs.size(); ++i)
        decode_heatmaps(objects.emplace_back().keypoints, data_[i].floats(), outputs[i]->shape());
      break;
    case KeypointOutput::Simcc:
      decode_simcc(objects.emplace_back().keypoints, data_, outputs);
      break;
    case KeypointOutput::PointWithVisible:
      decode_point_with_visible(objects.emplace_back().keypoints, data_, outputs);
      break;
    case KeypointOutput::PointChannelFirst:
    case KeypointOutput::PointChannelLast:
      for (std::size_t i = 0; i < outputs.size(); ++i) {
        const auto& shape = outputs[i]->shape();
        auto& points = objects.emplace_back().keypoints;
        const auto first = type == KeypointOutput::PointChannelFirst;
        const auto count = first ? shape.back() : shape[shape.size() - 2];
        for (std::int64_t k = 0; k < count; ++k) {
          const auto x = first ? data_[i][k] : data_[i][k * 2];
          const auto y = first ? data_[i][count + k] : data_[i][k * 2 + 1];
          points.push_back({{x, y}, KeypointVisible::Visible, 1.0F});
        }
      }
      break;
    }
    const auto scored =
        type == KeypointOutput::Heatmap || type == KeypointOutput::HeatmapUdp || type == KeypointOutput::Simcc;
    const auto width = static_cast<float>(transform.input_size.width);
    const auto height = static_cast<float>(transform.input_size.height);
    for (auto& object : objects) {
      const auto& region = transform.src_roi;
      object.box = {core::Rect2f(region), 1.0F, 0, -1};
      for (auto& keypoint : object.keypoints) {
        keypoint.point = transform.reverse(core::Point2f{keypoint.point.x * width, keypoint.point.y * height});
        if (!scored)
          continue;
        if (param_.score_activation == ScoreActivation::Sigmoid)
          keypoint.score = core::sigmoid(keypoint.score);
        keypoint.visible =
            keypoint.score >= param_.keypoint_threshold ? KeypointVisible::Visible : KeypointVisible::Invisible;
      }
    }
    return true;
  }

private:
  // Bins normalized by the bin count, as mmpose divides them by the split
  // ratio (bins = input size * ratio); score min(max x, max y).
  static auto decode_simcc(Vector<Keypoint>& points, const Vector<OutputValues>& data, const core::Buffers& outputs)
      -> void {
    const auto count = outputs[0]->shape()[1];
    const auto x_bins = outputs[0]->shape()[2];
    const auto y_bins = outputs[1]->shape()[2];
    for (std::int64_t k = 0; k < count; ++k) {
      const auto x = data[0].argmax(k * x_bins, x_bins);
      const auto y = data[1].argmax(k * y_bins, y_bins);
      points.push_back(
          {{static_cast<float>(x) / static_cast<float>(x_bins), static_cast<float>(y) / static_cast<float>(y_bins)},
           KeypointVisible::Visible,
           std::min(data[0][k * x_bins + x], data[1][k * y_bins + y])});
    }
  }

  static auto decode_point_with_visible(Vector<Keypoint>& points, const Vector<OutputValues>& data,
                                        const core::Buffers& outputs) -> void {
    const auto count = outputs[0]->shape()[1];
    const auto x_bins = outputs[0]->shape()[2];
    const auto y_bins = outputs[1]->shape()[2];
    const auto v_bins = outputs[2]->shape()[2];
    for (std::int64_t k = 0; k < count; ++k) {
      const auto x = data[0].argmax(k * x_bins, x_bins);
      const auto y = data[1].argmax(k * y_bins, y_bins);
      const auto v = data[2].argmax(k * v_bins, v_bins);
      points.push_back(
          {{static_cast<float>(x) / static_cast<float>(x_bins), static_cast<float>(y) / static_cast<float>(y_bins)},
           static_cast<KeypointVisible>(v),
           data[2][k * v_bins + 2]});
    }
  }

  // Argmax per map; peak cells normalized by the map size, as the MSRA codec
  // scales them by input / heatmap size, or by size - 1 for UDP, whose codec
  // scales them by input / (heatmap - 1).
  auto decode_heatmaps(Vector<Keypoint>& points, const float* data, const core::Shape& shape) -> void {
    const auto height = shape[shape.size() - 2];
    const auto width = shape.back();
    const auto maps = shape[shape.size() - 3];
    for (std::int64_t k = 0; k < maps; ++k) {
      const auto* map = data + k * height * width;
      const auto index = argmax(map, height * width);
      auto x = static_cast<float>(index % width);
      auto y = static_cast<float>(index / width);
      const auto udp = param_.general_keypoint_type == KeypointOutput::HeatmapUdp;
      if (param_.heatmap_refine == HeatmapRefine::Dark && udp)
        refine_dark_udp(x, y, map, height, width);
      else if (param_.heatmap_refine == HeatmapRefine::Dark)
        refine_dark(x, y, map, height, width);
      const auto cells_x = static_cast<float>(udp ? width - 1 : width);
      const auto cells_y = static_cast<float>(udp ? height - 1 : height);
      points.push_back({{x / cells_x, y / cells_y}, KeypointVisible::Visible, map[index]});
    }
  }

  // DARK as in mmpose refine_keypoints_dark: second-order Taylor expansion of
  // the log of the map blurred by an 11 x 11 Gaussian (sigma 2, zero border),
  // at peaks at least 2 cells inside. Only a maximum of the blurred map
  // (negative definite Hessian) moves, by less than one cell; logit heatmaps
  // whose blurred values are not positive keep the argmax.
  auto refine_dark(float& x, float& y, const float* map, std::int64_t height, std::int64_t width) -> void {
    const auto px = static_cast<int>(x);
    const auto py = static_cast<int>(y);
    const auto rows = static_cast<int>(height);
    const auto cols = static_cast<int>(width);
    if (px < 2 || py < 2 || px > cols - 3 || py > rows - 3)
      return;
    // An 11x11 blur (radius 5) over the 5x5 neighborhood [py-2..py+2, px-2..px+2]
    // depends only on [py-7..py+7, px-7..px+7] with zero border outside the map.
    const auto x0 = std::max(0, px - 7);
    const auto y0 = std::max(0, py - 7);
    const auto x1 = std::min(cols, px + 8);
    const auto y1 = std::min(rows, py + 8);
    const cv::Mat raw(rows, cols, CV_32FC1, const_cast<float*>(map));
    cv::GaussianBlur(raw(cv::Rect(x0, y0, x1 - x0, y1 - y0)), blurred_, cv::Size(11, 11), 0.0, 0.0,
                     cv::BORDER_CONSTANT);
    const auto lx = px - x0;
    const auto ly = py - y0;
    auto at = [&](int dy, int dx) -> float { return std::log(std::max(blurred_.at<float>(ly + dy, lx + dx), 1e-10F)); };
    const auto center = at(0, 0);
    const auto dx = 0.5F * (at(0, 1) - at(0, -1));
    const auto dy = 0.5F * (at(1, 0) - at(-1, 0));
    const auto dxx = 0.25F * (at(0, 2) - 2.0F * center + at(0, -2));
    const auto dyy = 0.25F * (at(2, 0) - 2.0F * center + at(-2, 0));
    const auto dxy = 0.25F * (at(1, 1) - at(-1, 1) - at(1, -1) + at(-1, -1));
    const auto det = dxx * dyy - dxy * dxy;
    if (!(dxx < 0.0F && det > 0.0F))
      return;
    const auto offset_x = (dyy * dx - dxy * dy) / det;
    const auto offset_y = (dxx * dy - dxy * dx) / det;
    if (std::abs(offset_x) >= 1.0F || std::abs(offset_y) >= 1.0F)
      return;
    x -= offset_x;
    y -= offset_y;
  }

  // DARK as in mmpose refine_keypoints_dark_udp: the blurred map rescaled to
  // the raw peak, clipped to [1e-3, 50] before the log, edge-padded by one
  // cell and expanded with unit-step differences. Offsets of one cell or more
  // keep the argmax, as for refine_dark().
  auto refine_dark_udp(float& x, float& y, const float* map, std::int64_t height, std::int64_t width) -> void {
    const auto px = static_cast<int>(x);
    const auto py = static_cast<int>(y);
    const auto rows = static_cast<int>(height);
    const auto cols = static_cast<int>(width);
    const cv::Mat raw(rows, cols, CV_32FC1, const_cast<float*>(map));
    cv::GaussianBlur(raw, blurred_, cv::Size(11, 11), 0.0, 0.0, cv::BORDER_CONSTANT);
    double raw_max = 0.0;
    double blurred_max = 0.0;
    cv::minMaxLoc(raw, nullptr, &raw_max);
    cv::minMaxLoc(blurred_, nullptr, &blurred_max);
    const auto scale = static_cast<float>(raw_max / blurred_max);
    auto at = [&](int dy, int dx) -> float {
      const auto value = blurred_.at<float>(std::clamp(py + dy, 0, rows - 1), std::clamp(px + dx, 0, cols - 1));
      return std::log(std::clamp(value * scale, 1e-3F, 50.0F));
    };
    const auto center = at(0, 0);
    const auto dx = 0.5F * (at(0, 1) - at(0, -1));
    const auto dy = 0.5F * (at(1, 0) - at(-1, 0));
    const auto dxx = at(0, 1) - 2.0F * center + at(0, -1);
    const auto dyy = at(1, 0) - 2.0F * center + at(-1, 0);
    const auto dxy = 0.5F * (at(1, 1) - at(0, 1) - at(1, 0) + 2.0F * center - at(0, -1) - at(-1, 0) + at(-1, -1));
    const auto epsilon = std::numeric_limits<float>::epsilon();
    const auto a = dxx + epsilon;
    const auto d = dyy + epsilon;
    const auto det = a * d - dxy * dxy;
    if (!(std::abs(det) > 0.0F))
      return;
    const auto offset_x = (d * dx - dxy * dy) / det;
    const auto offset_y = (a * dy - dxy * dx) / det;
    if (!(std::abs(offset_x) < 1.0F && std::abs(offset_y) < 1.0F))
      return;
    x -= offset_x;
    y -= offset_y;
  }

  GeneralKeypointParam param_;
  Vector<core::Buffer> scratch_;
  Vector<OutputValues> data_;
  cv::Mat blurred_;
};

} // namespace

auto create_general_keypoint() -> UniquePtr<KeypointPostprocessor> {
  return std::make_unique<GeneralKeypoint>();
}

} // namespace hrt::postprocess
