// -----------------------------------------------------------------------------
// HybridRT | C++20 Model Inference Framework
// File: source/postprocess/detect/yolo_detect.cpp
// Description: Implements YOLOv8 (DFL) and YOLO26 (direct distance) detection
//              decoding.
// -----------------------------------------------------------------------------

#include <kitzoo/core/macro.hpp>

#include "include/postprocess/common.hpp"
#include "include/postprocess/nms.hpp"
#include "include/postprocess/postprocessor_creators.hpp"

namespace hrt::postprocess {

namespace {

class YoloDetect final : public DetectPostprocessor {
public:
  explicit YoloDetect(bool use_dfl) : use_dfl_(use_dfl) {}

  auto init(const kitzoo::json::Json& config, const engine::Engine& engine) -> bool override {
    if (!is_float_outputs(engine, use_dfl_ ? "yolov8_detect" : "yolo26_detect"))
      return false;
    Vector<float> confidence;
    if (use_dfl_) {
      auto param = config.get<YoloV8Param>();
      KZ_CHECK_RETURN(!config.contains("reg_max") || param.reg_max > 0, false,
                      "reg_max must be positive when supplied");
      if (!check_yolov8_heads(param, engine, 0))
        return false;
      class_num_ = param.class_num;
      strides_ = std::move(param.strides);
      confidence = std::move(param.confidence_threshold);
      iou_threshold_ = std::move(param.iou_threshold);
      bins_ = param.reg_max;
    } else {
      auto param = config.get<Yolo26Param>();
      if (!check_yolo26_heads(param, engine, 0))
        return false;
      class_num_ = param.class_num;
      strides_ = std::move(param.strides);
      confidence = std::move(param.confidence_threshold);
      iou_threshold_ = std::move(param.iou_threshold);
      bins_ = 1;
    }
    // Scores are compared as logits so most cells skip the sigmoid.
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
  auto decode(DetectResultMap& result, const core::Buffers& outputs, std::size_t index,
              const preprocess::ImageTransform& transform) -> bool override {
    for (std::size_t head = 0; head < outputs.size(); ++head) {
      const HeadGridView grid(*outputs[head], index, layout_);
      tables_[head].bind(grid, logit_threshold_);
      decode_head(result, grid, tables_[head], strides_[head]);
    }
    nms_reverse(result, iou_threshold_, transform);
    sigmoid_scores(result);
    return true;
  }

private:
  auto decode_head(DetectResultMap& result, const HeadGridView& grid, const QuantTables& tables, core::Point2f stride)
      -> void {
    const auto box_channels = bins_ * 4;
    const auto min_score = grid.raw_bound(min_logit_);
    for (const auto cell : scan_.scan_max_score(grid, box_channels, class_num_, min_score)) {
      const std::int64_t y = cell / grid.cols();
      const std::int64_t x = cell % grid.cols();
      bool decoded = false;
      core::Rect2f box;
      for (std::size_t cls = 0; cls < class_num_; ++cls) {
        if (grid.raw(y, x, box_channels + cls) < tables.bound(cls))
          continue;
        // The logit ranks candidates in NMS; only kept ones take the sigmoid.
        const auto score = grid.at(y, x, box_channels + cls);
        if (!decoded) {
          box = ltrb_box(x, y, decode_ltrb(grid, tables, y, x, bins_, use_dfl_), stride);
          decoded = true;
        }
        result[cls].push_back({box, score, static_cast<std::int64_t>(cls)});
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

auto create_yolov8_detect() -> UniquePtr<DetectPostprocessor> {
  return std::make_unique<YoloDetect>(true);
}

auto create_yolo26_detect() -> UniquePtr<DetectPostprocessor> {
  return std::make_unique<YoloDetect>(false);
}

} // namespace hrt::postprocess
