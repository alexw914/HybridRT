// -----------------------------------------------------------------------------
// HybridRT | C++20 Model Inference Framework
// File: source/postprocess/keypoint/yolo_keypoint.cpp
// Description: Implements YOLOv8 (DFL) and YOLO26 (direct distance) pose
//              decoding, one output per stride, with any number of keypoints.
// -----------------------------------------------------------------------------

#include <kitzoo/core/macro.hpp>
#include <kitzoo/log/logger.hpp>

#include "include/postprocess/common.hpp"
#include "include/postprocess/nms.hpp"
#include "include/postprocess/postprocessor_creators.hpp"

namespace hrt::postprocess {

namespace {

struct YoloKeypointParam {
  unsigned int class_num = 0;
  unsigned int keypoint_num = 17;
  Vector<core::Point2f> strides; // Inferred in init from the input and head sizes; not a config key.
  std::size_t reg_max = 16;
  Vector<float> confidence_threshold;
  Vector<float> iou_threshold;
  // Visibility score above which a keypoint counts as visible.
  float keypoint_threshold = 0.5F;
};

NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(YoloKeypointParam, class_num, keypoint_num, reg_max,
                                                confidence_threshold, iou_threshold, keypoint_threshold)

// One output per stride with channels 4 * bins box distances, class logits,
// then x, y and visibility logit per keypoint. YOLOv8 keypoints lie at
// ((raw * 2 + x) * stride.x, (raw * 2 + y) * stride.y); YOLO26 keypoints lie
// at ((raw + x + 0.5) * stride.x, (raw + y + 0.5) * stride.y).
class YoloKeypoint final : public KeypointPostprocessor {
public:
  explicit YoloKeypoint(bool use_dfl) : use_dfl_(use_dfl) {}

  auto init(const kitzoo::json::Json& config, const engine::Engine& engine) -> bool override {
    const auto* name = use_dfl_ ? "yolov8_keypoint" : "yolo26_keypoint";
    if (!is_float_outputs(engine, name))
      return false;
    auto param = config.get<YoloKeypointParam>();
    KZ_CHECK_RETURN(param.keypoint_num > 0, false, "{}: keypoint_num must be positive", name);
    Vector<float> confidence;
    if (use_dfl_) {
      KZ_CHECK_RETURN(param.reg_max > 0, false, "yolov8_keypoint: reg_max must be positive");
      YoloV8Param heads{param.class_num, param.strides, param.reg_max, param.confidence_threshold, param.iou_threshold};
      if (!check_yolov8_heads(heads, engine, param.keypoint_num * kKeypointValues))
        return false;
      strides_ = std::move(heads.strides);
      confidence = std::move(heads.confidence_threshold);
      iou_threshold_ = std::move(heads.iou_threshold);
      bins_ = param.reg_max;
    } else {
      Yolo26Param heads{param.class_num, param.strides, param.confidence_threshold, param.iou_threshold};
      if (!check_yolo26_heads(heads, engine, param.keypoint_num * kKeypointValues))
        return false;
      strides_ = std::move(heads.strides);
      confidence = std::move(heads.confidence_threshold);
      iou_threshold_ = std::move(heads.iou_threshold);
      bins_ = 1;
    }
    class_num_ = param.class_num;
    keypoint_num_ = param.keypoint_num;
    keypoint_threshold_ = param.keypoint_threshold;
    // Scores are compared as logits so most cells skip the sigmoid.
    min_logit_ = init_logit_thresholds(confidence, logit_threshold_);
    layout_ = engine.proto().output_layout;
    tables_.resize(engine.output_protos().size());
    return true;
  }

  KZ_NODISCARD auto check_config(const kitzoo::json::Json& config) const -> Vector<String> override {
    core::Problems problems;
    core::check_param<YoloKeypointParam>(config, "postprocess", {"type"}, problems);
    if (!use_dfl_ && config.contains("reg_max"))
      problems.emplace_back("postprocess.reg_max: unknown key");
    return problems;
  }

protected:
  auto decode(KeypointResultMap& result, const core::Buffers& outputs, std::size_t index,
              const preprocess::ImageTransform& transform) -> bool override {
    for (auto& per_class : candidates_)
      per_class.clear();
    candidates_.resize(class_num_);
    for (std::size_t head = 0; head < outputs.size(); ++head) {
      const HeadGridView grid(*outputs[head], index, layout_);
      tables_[head].bind(grid, logit_threshold_);
      decode_head(grid, tables_[head], strides_[head]);
    }
    for (std::size_t cls = 0; cls < class_num_; ++cls) {
      auto& objects = candidates_[cls];
      rects_.clear();
      scores_.clear();
      for (const auto& object : objects) {
        rects_.push_back(object.box.rect);
        scores_.push_back(object.box.score);
      }
      for (auto k : nms_indices(rects_, scores_, iou_threshold_[cls])) {
        auto& object = objects[k];
        object.box.rect = transform.clip_reverse(object.box.rect);
        if (object.box.rect.empty())
          continue;
        object.box.score = core::sigmoid(object.box.score);
        for (auto& keypoint : object.keypoints)
          keypoint.point = transform.reverse(keypoint.point);
        result[static_cast<std::int64_t>(cls)].push_back(std::move(object));
      }
    }
    return true;
  }

private:
  auto decode_head(const HeadGridView& grid, const QuantTables& tables, core::Point2f stride) -> void {
    const auto box_channels = bins_ * 4;
    const auto first_keypoint = box_channels + class_num_;
    const auto min_score = grid.raw_bound(min_logit_);
    for (const auto cell : scan_.scan_max_score(grid, box_channels, class_num_, min_score)) {
      const std::int64_t y = cell / grid.cols();
      const std::int64_t x = cell % grid.cols();
      for (std::size_t cls = 0; cls < class_num_; ++cls) {
        if (grid.raw(y, x, box_channels + cls) < tables.bound(cls))
          continue;
        // The logit ranks candidates in NMS; only kept ones take the sigmoid.
        const auto score = grid.at(y, x, box_channels + cls);
        auto& object = candidates_[cls].emplace_back();
        object.box = {ltrb_box(x, y, decode_ltrb(grid, tables, y, x, bins_, use_dfl_), stride), score,
                      static_cast<std::int64_t>(cls), -1};
        object.keypoints.reserve(keypoint_num_);
        const auto kp_scale = use_dfl_ ? 2.0F : 1.0F;
        const auto ox = static_cast<float>(x) + (use_dfl_ ? 0.0F : 0.5F);
        const auto oy = static_cast<float>(y) + (use_dfl_ ? 0.0F : 0.5F);
        for (std::size_t j = 0; j < keypoint_num_; ++j) {
          const auto channel = first_keypoint + j * kKeypointValues;
          const core::Point2f point{(grid.at(y, x, channel) * kp_scale + ox) * stride.x,
                                    (grid.at(y, x, channel + 1) * kp_scale + oy) * stride.y};
          const auto visibility = sigmoid_at(grid, tables, y, x, channel + 2);
          object.keypoints.push_back(
              {point, visibility >= keypoint_threshold_ ? KeypointVisible::Visible : KeypointVisible::Invisible,
               visibility});
        }
      }
    }
  }

  bool use_dfl_ = true;
  unsigned int class_num_ = 0;
  unsigned int keypoint_num_ = 17;
  Vector<core::Point2f> strides_;
  Vector<float> iou_threshold_;
  float keypoint_threshold_ = 0.5F;
  std::size_t bins_ = 1;
  CellScanner scan_;
  Vector<QuantTables> tables_;
  Vector<float> logit_threshold_;
  float min_logit_ = 0.0F;
  engine::DataLayout layout_ = engine::DataLayout::Nchw;
  Vector<KeypointResult> candidates_;
  Vector<core::Rect2f> rects_;
  Vector<float> scores_;
};

} // namespace

auto create_yolov8_keypoint() -> UniquePtr<KeypointPostprocessor> {
  return std::make_unique<YoloKeypoint>(true);
}

auto create_yolo26_keypoint() -> UniquePtr<KeypointPostprocessor> {
  return std::make_unique<YoloKeypoint>(false);
}

} // namespace hrt::postprocess
