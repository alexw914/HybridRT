// -----------------------------------------------------------------------------
// HybridRT | C++20 Model Inference Framework
// File: source/postprocess/detect/e2e_detect.cpp
// Description: Implements decoding of Ultralytics end-to-end detection
//              exports, [1, N, 6] without NMS.
// -----------------------------------------------------------------------------

#include <kitzoo/core/macro.hpp>
#include <kitzoo/log/logger.hpp>

#include "include/postprocess/common.hpp"
#include "include/postprocess/postprocessor_creators.hpp"

namespace hrt::postprocess {

namespace {

struct E2EDetectParam {
  unsigned int class_num = 0;
  Vector<float> confidence_threshold;
};

NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(E2EDetectParam, class_num, confidence_threshold)

// One output [1, N, 6]: per row x1, y1, x2, y2 in network-input pixels, score
// and class id, as YOLOv10/YOLO26 (and YOLOv8 with nms=True) export them.
// Rows are already deduplicated; unused rows score 0.
class E2EDetect final : public DetectPostprocessor {
public:
  auto init(const kitzoo::json::Json& config, const engine::Engine& engine) -> bool override {
    if (!is_float_outputs(engine, "e2e_detect"))
      return false;
    param_ = config.get<E2EDetectParam>();
    if (!expand_per_class(param_.confidence_threshold, param_.class_num, "confidence_threshold"))
      return false;
    const auto& outputs = engine.output_protos();
    KZ_CHECK_RETURN(engine.input_protos().size() == 1 && outputs.size() == 1 && outputs[0].shape.size() == 3 &&
                        outputs[0].shape[0] >= 1 && outputs[0].shape[1] > 0 && outputs[0].shape[2] == 6,
                    false, "e2e_detect: needs one input and one [batch, N, 6] output");
    return true;
  }

  KZ_NODISCARD auto check_config(const kitzoo::json::Json& config) const -> Vector<String> override {
    core::Problems problems;
    core::check_param<E2EDetectParam>(config, "postprocess", {"type"}, problems);
    return problems;
  }

protected:
  auto decode(DetectResultMap& result, const core::Buffers& outputs, std::size_t index,
              const preprocess::ImageTransform& transform) -> bool override {
    const HeadGridView output(*outputs[0], index, std::nullopt);
    const auto count = static_cast<std::size_t>(outputs[0]->shape()[1]);
    for (std::size_t i = 0; i < count; ++i) {
      const auto match = read_e2e_score(output, i, param_.class_num, param_.confidence_threshold);
      if (!match)
        continue;
      const auto net_box = read_e2e_box(output, i);
      if (!net_box)
        continue;
      const auto rect = transform.clip_reverse(*net_box);
      if (!rect.empty())
        result[match->cls].push_back({rect, match->score, static_cast<std::int64_t>(match->cls)});
    }
    return true;
  }

private:
  E2EDetectParam param_;
};

} // namespace

auto create_e2e_detect() -> UniquePtr<DetectPostprocessor> {
  return std::make_unique<E2EDetect>();
}

} // namespace hrt::postprocess
