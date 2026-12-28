// -----------------------------------------------------------------------------
// HybridRT | C++20 Model Inference Framework
// File: source/postprocess/rotated/yolo_rotated.cpp
// Description: Implements YOLOv8 (DFL) and YOLO26 (direct distance)
//              oriented-box decoding.
// -----------------------------------------------------------------------------

#include <kitzoo/core/macro.hpp>

#include <numbers>

#include "include/postprocess/common.hpp"
#include "include/postprocess/nms.hpp"
#include "include/postprocess/postprocessor_creators.hpp"

namespace hrt::postprocess {

namespace {

// Channels per cell: 4 * bins box distances, theta, classes.
class YoloRotated final : public RotatedPostprocessor {
public:
  explicit YoloRotated(bool use_dfl) : use_dfl_(use_dfl) {}

  auto init(const kitzoo::json::Json& config, const engine::Engine& engine) -> bool override {
    if (!is_float_outputs(engine, use_dfl_ ? "yolov8_rotated" : "yolo26_rotated"))
      return false;
    Vector<float> confidence;
    if (use_dfl_) {
      auto param = config.get<YoloV8Param>();
      KZ_CHECK_RETURN(!config.contains("reg_max") || param.reg_max > 0, false,
                      "reg_max must be positive when supplied");
      if (!check_yolov8_heads(param, engine, 1))
        return false;
      class_num_ = param.class_num;
      strides_ = std::move(param.strides);
      confidence = std::move(param.confidence_threshold);
      iou_threshold_ = std::move(param.iou_threshold);
      bins_ = param.reg_max;
    } else {
      auto param = config.get<Yolo26Param>();
      if (!check_yolo26_heads(param, engine, 1))
        return false;
      class_num_ = param.class_num;
      strides_ = std::move(param.strides);
      confidence = std::move(param.confidence_threshold);
      iou_threshold_ = std::move(param.iou_threshold);
      bins_ = 1;
    }
    min_logit_ = init_logit_thresholds(confidence, logit_threshold_);
    layout_ = engine.proto().output_layout;
    tables_.resize(engine.output_protos().size());
    return true;
  }

  KZ_NODISCARD auto check_config(const kitzoo::json::Json& config) const -> Vector<String> override {
    core::Problems problems;
    if (use_dfl_)
      core::check_param<YoloV8Param>(config, "postprocess", {"type"}, problems);
    else
      core::check_param<Yolo26Param>(config, "postprocess", {"type"}, problems);
    return problems;
  }

protected:
  auto decode(RotatedResultMap& result, const core::Buffers& outputs, std::size_t index,
              const preprocess::ImageTransform& transform) -> bool override {
    for (std::size_t head = 0; head < outputs.size(); ++head) {
      const HeadGridView grid(*outputs[head], index, layout_);
      tables_[head].bind(grid, logit_threshold_);
      decode_head(result, grid, tables_[head], strides_[head]);
    }
    const auto mapped = nms_rotated_reverse(result, iou_threshold_, transform);
    sigmoid_scores(result);
    return mapped;
  }

private:
  auto decode_head(RotatedResultMap& result, const HeadGridView& grid, const QuantTables& tables, core::Point2f stride)
      -> void {
    const auto box_channels = bins_ * 4;
    const auto first_class = box_channels + 1;
    const auto min_score = grid.raw_bound(min_logit_);
    for (const auto cell : scan_.scan_max_score(grid, first_class, class_num_, min_score)) {
      const std::int64_t y = cell / grid.cols();
      const std::int64_t x = cell % grid.cols();
      bool decoded = false;
      core::RotatedRect rect;
      for (std::size_t cls = 0; cls < class_num_; ++cls) {
        if (grid.raw(y, x, first_class + cls) < tables.bound(cls))
          continue;
        // The logit ranks candidates in NMS; only kept ones take the sigmoid.
        const auto score = grid.at(y, x, first_class + cls);
        if (!decoded) {
          const auto rad = use_dfl_ ? (sigmoid_at(grid, tables, y, x, box_channels) - 0.25F) * std::numbers::pi_v<float>
                                    : grid.at(y, x, box_channels);
          const auto cos = std::cos(rad);
          const auto sin = std::sin(rad);
          const auto d = decode_ltrb(grid, tables, y, x, bins_, use_dfl_);
          const auto xf = (d[2] - d[0]) / 2.0F;
          const auto yf = (d[3] - d[1]) / 2.0F;
          rect.center = {(xf * cos - yf * sin + static_cast<float>(x) + 0.5F) * stride.x,
                         (xf * sin + yf * cos + static_cast<float>(y) + 0.5F) * stride.y};
          rect.size = {(d[2] + d[0]) * stride.x, (d[3] + d[1]) * stride.y};
          rect.angle = rad * 180.0F / std::numbers::pi_v<float>;
          decoded = true;
        }
        // The box is shared by every class of this cell; also skips NaN sizes.
        if (!(rect.size.width > 0.0F && rect.size.height > 0.0F))
          break;
        result[cls].push_back({rect, score, static_cast<std::int64_t>(cls)});
      }
    }
  }

  bool use_dfl_ = true;
  unsigned int class_num_ = 0;
  Vector<core::Point2f> strides_;
  Vector<float> iou_threshold_;
  std::size_t bins_ = 1;
  CellScanner scan_;
  Vector<QuantTables> tables_;
  Vector<float> logit_threshold_;
  float min_logit_ = 0.0F;
  engine::DataLayout layout_ = engine::DataLayout::Nchw;
};

} // namespace

auto create_yolov8_rotated() -> UniquePtr<RotatedPostprocessor> {
  return std::make_unique<YoloRotated>(true);
}

auto create_yolo26_rotated() -> UniquePtr<RotatedPostprocessor> {
  return std::make_unique<YoloRotated>(false);
}

} // namespace hrt::postprocess
