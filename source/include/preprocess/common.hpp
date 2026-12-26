// -----------------------------------------------------------------------------
// HybridRT | C++20 Model Inference Framework
// File: source/include/preprocess/common.hpp
// Description: Declares shared helpers for image preprocessors.
// -----------------------------------------------------------------------------

#ifndef HRT_PREPROCESS_COMMON_HPP
#define HRT_PREPROCESS_COMMON_HPP

#include <hrt/core/image.hpp>

namespace hrt::preprocess {

inline auto is_rgb(core::ImageFormat format) -> bool {
  return format == core::ImageFormat::InterRgb || format == core::ImageFormat::PlanarRgb ||
         format == core::ImageFormat::InterRgba;
}

inline auto is_identity(const Array<float, 3>& mean, const Array<float, 3>& stddev) -> bool {
  return mean == Array<float, 3>{0.0F, 0.0F, 0.0F} && stddev == Array<float, 3>{1.0F, 1.0F, 1.0F};
}

} // namespace hrt::preprocess

#endif // HRT_PREPROCESS_COMMON_HPP
