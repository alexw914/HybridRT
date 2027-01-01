// -----------------------------------------------------------------------------
// HybridRT | C++20 Model Inference Framework
// File: source/postprocess/segment/yolo_segment.cpp
// Description: Implements YOLOv8 (DFL) and YOLO26 (direct distance) instance
//              segmentation decoding, one output per stride plus prototypes.
// -----------------------------------------------------------------------------

#include <kitzoo/core/macro.hpp>
#include <kitzoo/log/logger.hpp>

#include "include/postprocess/common.hpp"
#include "include/postprocess/mask_decoder.hpp"
#include "include/postprocess/nms.hpp"
#include "include/postprocess/postprocessor_creators.hpp"

namespace hrt::postprocess {

namespace {

struct YoloSegmentParam {
  unsigned int class_num = 0;
  Vector<core::Point2f> strides; // Inferred in init from the input and head sizes; not a config key.
  std::size_t reg_max = 0;
  Vector<float> confidence_threshold;
  Vector<float> iou_threshold;
  float mask_threshold = 0.5F;
};

NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(YoloSegmentParam, class_num, reg_max, confidence_threshold,
                                                iou_threshold, mask_threshold)

class YoloSegment final : public SegmentPostprocessor {
public:
  explicit YoloSegment(bool use_dfl) : use_dfl_(use_dfl) {}

  auto init(const kitzoo::json::Json& config, const engine::Engine& engine) -> bool override {
    const auto* name = use_dfl_ ? "yolov8_segment" : "yolo26_segment";
    if (!is_float_outputs(engine, name))
      return false;
    auto param = config.get<YoloSegmentParam>();
    if (use_dfl_) {
      KZ_CHECK_RETURN(!config.contains("reg_max") || param.reg_max > 0, false,
                      "reg_max must be positive when supplied");
    }
    if (!expand_per_class(param.confidence_threshold, param.class_num, "confidence_threshold") ||
        !expand_per_class(param.iou_threshold, param.class_num, "iou_threshold"))
      return false;
    auto box_channels = use_dfl_ ? param.reg_max * 4 : std::size_t{4};
    const auto outputs = find_raw_segment_outputs(engine, param.strides, box_channels, param.class_num, name);
    if (!outputs)
      return false;
    class_num_ = param.class_num;
    strides_ = std::move(param.strides);
    iou_threshold_ = std::move(param.iou_threshold);
    bins_ = box_channels / 4;
    outputs_ = *outputs;
    // Scores are compared as logits so most cells skip the sigmoid.
    min_logit_ = init_logit_thresholds(param.confidence_threshold, logit_threshold_);
    mask_logit_ = core::logit(param.mask_threshold);
    layout_ = engine.proto().output_layout;
    tables_.resize(outputs_.heads.size());
    coefficients_.resize(outputs_.masks);
    return true;
  }

  KZ_NODISCARD auto check_config(const kitzoo::json::Json& config) const -> Vector<String> override {
    core::Problems problems;
    core::check_param<YoloSegmentParam>(config, "postprocess", {"type"}, problems);
    if (!use_dfl_ && config.contains("reg_max"))
      problems.emplace_back("postprocess.reg_max: unknown key");
    return problems;
  }

protected:
  auto decode(SegmentResultMap& result, const core::Buffers& outputs, std::size_t index,
              const preprocess::ImageTransform& transform) -> bool override {
    const HeadGridView prototypes(*outputs[outputs_.prototypes], index, layout_);
    rects_.resize(class_num_);
    scores_.resize(class_num_);
    cells_.resize(class_num_);
    for (std::size_t cls = 0; cls < class_num_; ++cls) {
      rects_[cls].clear();
      scores_[cls].clear();
      cells_[cls].clear();
    }
    Vector<HeadGridView> grids;
    grids.reserve(outputs_.heads.size());
    for (std::size_t k = 0; k < outputs_.heads.size(); ++k) {
      const auto& grid = grids.emplace_back(*outputs[outputs_.heads[k]], index, layout_);
      tables_[k].bind(grid, logit_threshold_);
      decode_head(k, grid, tables_[k], strides_[k]);
    }
    const auto first_mask = bins_ * 4 + class_num_;
    for (std::size_t cls = 0; cls < class_num_; ++cls) {
      for (auto k : nms_indices(rects_[cls], scores_[cls], iou_threshold_[cls])) {
        const auto box = transform.clip_reverse(rects_[cls][k]);
        if (box.empty())
          continue;
        const auto& ref = cells_[cls][k];
        const auto& grid = grids[ref.head];
        for (std::size_t j = 0; j < outputs_.masks; ++j)
          coefficients_[j] = grid.at(ref.y, ref.x, first_mask + j);
        auto& objects = result[static_cast<std::int64_t>(cls)];
        objects.emplace_back().box = {box, core::sigmoid(scores_[cls][k]), static_cast<std::int64_t>(cls), -1};
        masks_.add(coefficients_, rects_[cls][k], box, static_cast<std::int64_t>(cls), objects.size() - 1);
      }
    }
    masks_.decode(prototypes, transform, mask_logit_, result);
    return true;
  }

private:
  struct CellRef {
    std::size_t head = 0;
    std::int64_t x = 0;
    std::int64_t y = 0;
  };

  auto decode_head(std::size_t head, const HeadGridView& grid, const QuantTables& tables, core::Point2f stride)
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
        rects_[cls].push_back(box);
        scores_[cls].push_back(score);
        cells_[cls].push_back({head, x, y});
      }
    }
  }

  bool use_dfl_ = true;
  unsigned int class_num_ = 0;
  Vector<core::Point2f> strides_;
  Vector<float> iou_threshold_;
  std::size_t bins_ = 1;
  RawSegmentOutputs outputs_;
  CellScanner scan_;
  Vector<QuantTables> tables_;
  Vector<float> logit_threshold_;
  float min_logit_ = 0.0F;
  float mask_logit_ = 0.0F;
  engine::DataLayout layout_ = engine::DataLayout::Nchw;
  Vector<Vector<core::Rect2f>> rects_;
  Vector<Vector<float>> scores_;
  Vector<Vector<CellRef>> cells_;
  Vector<float> coefficients_;
  MaskBatch masks_;
};

} // namespace

auto create_yolov8_segment() -> UniquePtr<SegmentPostprocessor> {
  return std::make_unique<YoloSegment>(true);
}

auto create_yolo26_segment() -> UniquePtr<SegmentPostprocessor> {
  return std::make_unique<YoloSegment>(false);
}

} // namespace hrt::postprocess
