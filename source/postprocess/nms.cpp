// -----------------------------------------------------------------------------
// HybridRT | C++20 Model Inference Framework
// File: source/postprocess/nms.cpp
// Description: Implements the greedy non-maximum suppression shared by the
//              postprocessors and its mapping of kept boxes to the source.
// -----------------------------------------------------------------------------

#include "include/postprocess/nms.hpp"

#include <algorithm>
#include <numeric>

#include "include/postprocess/common.hpp"

// OpenCV 5 moved rotatedRectangleIntersection and contourArea to geometry.
#if __has_include(<opencv2/geometry.hpp>)
#include <opencv2/geometry.hpp>
#else
#include <opencv2/imgproc.hpp>
#endif

namespace hrt::postprocess {

namespace {

auto rotated_iou(const core::RotatedRect& a, const core::RotatedRect& b, Vector<cv::Point2f>& polygon) -> float {
  polygon.clear();
  const cv::RotatedRect lhs({a.center.x, a.center.y}, {a.size.width, a.size.height}, a.angle);
  const cv::RotatedRect rhs({b.center.x, b.center.y}, {b.size.width, b.size.height}, b.angle);
  const auto kind = cv::rotatedRectangleIntersection(lhs, rhs, polygon);
  if (kind == cv::INTERSECT_NONE || polygon.empty())
    return 0.0F;
  const auto inter = kind == cv::INTERSECT_FULL ? std::min(a.size.area(), b.size.area())
                                                : static_cast<float>(cv::contourArea(polygon));
  return inter / (a.size.area() + b.size.area() - inter);
}

auto nms(DetectResult& boxes, float iou_threshold) -> void {
  if (boxes.size() <= 1)
    return;
  std::sort(boxes.begin(), boxes.end(),
            [](const ObjectBox& a, const ObjectBox& b) -> bool { return a.score > b.score; });
  std::size_t kept = 0;
  for (std::size_t i = 0; i < boxes.size(); ++i) {
    const auto& rect = boxes[i].rect;
    bool overlaps = false;
    for (std::size_t j = 0; j < kept; ++j) {
      if (core::iou(rect, boxes[j].rect) >= iou_threshold) {
        overlaps = true;
        break;
      }
    }
    if (!overlaps) {
      if (kept != i)
        boxes[kept] = boxes[i];
      ++kept;
    }
  }
  boxes.resize(kept);
}

} // namespace

auto nms_indices(const Vector<core::Rect2f>& rects, const Vector<float>& scores, float iou_threshold)
    -> Vector<std::size_t> {
  if (rects.empty())
    return {};
  if (rects.size() == 1)
    return {0};
  Vector<std::size_t> order(rects.size());
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) -> bool { return scores[a] > scores[b]; });
  Vector<std::size_t> kept;
  kept.reserve(rects.size());
  for (auto index : order) {
    const auto& rect = rects[index];
    const auto overlaps = std::any_of(kept.begin(), kept.end(), [&](std::size_t other) -> bool {
      return core::iou(rect, rects[other]) >= iou_threshold;
    });
    if (!overlaps)
      kept.push_back(index);
  }
  return kept;
}

auto nms_rotated(RotatedResult& boxes, float iou_threshold) -> void {
  if (boxes.size() <= 1)
    return;
  std::sort(boxes.begin(), boxes.end(),
            [](const RotatedBox& a, const RotatedBox& b) -> bool { return a.score > b.score; });
  Vector<cv::Point2f> polygon;
  polygon.reserve(8);
  std::size_t kept = 0;
  for (std::size_t i = 0; i < boxes.size(); ++i) {
    const auto& rect = boxes[i].rect;
    bool overlaps = false;
    for (std::size_t j = 0; j < kept; ++j) {
      if (rotated_iou(rect, boxes[j].rect, polygon) >= iou_threshold) {
        overlaps = true;
        break;
      }
    }
    if (!overlaps) {
      if (kept != i)
        boxes[kept] = boxes[i];
      ++kept;
    }
  }
  boxes.resize(kept);
}

auto nms_reverse(DetectResultMap& result, const Vector<float>& iou_threshold,
                 const preprocess::ImageTransform& transform) -> void {
  for (auto& [cls, boxes] : result) {
    nms(boxes, iou_threshold[cls]);
    for (auto& box : boxes)
      box.rect = transform.clip_reverse(box.rect);
    std::erase_if(boxes, [](const ObjectBox& box) -> bool { return box.rect.empty(); });
  }
}

auto nms_rotated_reverse(RotatedResultMap& result, const Vector<float>& iou_threshold,
                         const preprocess::ImageTransform& transform) -> bool {
  if (!check_rotated_transform(transform)) {
    result.clear();
    return false;
  }
  for (auto& [cls, boxes] : result) {
    nms_rotated(boxes, iou_threshold[cls]);
    for (auto& box : boxes)
      box.rect = transform.reverse(box.rect);
  }
  return true;
}

} // namespace hrt::postprocess
