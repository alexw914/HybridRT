// -----------------------------------------------------------------------------
// HybridRT | C++20 Model Inference Framework
// File: source/include/preprocess/common.hpp
// Description: Declares shared helpers for image preprocessors.
// -----------------------------------------------------------------------------

#ifndef HRT_PREPROCESS_COMMON_HPP
#define HRT_PREPROCESS_COMMON_HPP

#include <hrt/preprocess/image_preprocessor.hpp>

#include <algorithm>
#include <cmath>

namespace hrt::preprocess {

struct ChannelNormalization {
  double alpha = 1.0;
  double beta = 0.0;
  double pad = 0.0;
};

// For odd integer ratios the linear sample (d + 0.5) * step - 0.5 is exactly a source pixel center.
constexpr auto linear_sample_step(core::Size from, core::Size to) -> core::Size {
  if (from.width % to.width != 0 || from.height % to.height != 0) {
    return {};
  }
  const core::Size step{from.width / to.width, from.height / to.height};
  return step.width % 2 == 1 && step.height % 2 == 1 ? step : core::Size{};
}

inline auto is_rgb(core::ImageFormat format) -> bool {
  return format == core::ImageFormat::InterRgb || format == core::ImageFormat::PlanarRgb ||
         format == core::ImageFormat::InterRgba;
}

inline auto is_identity(const Array<float, 3>& mean, const Array<float, 3>& stddev) -> bool {
  return mean == Array<float, 3>{0.0F, 0.0F, 0.0F} && stddev == Array<float, 3>{1.0F, 1.0F, 1.0F};
}

inline auto clamp_pad(float value) -> double {
  return std::clamp(std::nearbyint(static_cast<double>(value)), 0.0, 255.0);
}

// Per-channel scale, offset and padding value in input channel order.
inline auto channel_normalization(const ImagePreprocessorParam& param, std::size_t channel) -> ChannelNormalization {
  const bool normalize = param.normalize_type != NormalizeType::None && !is_identity(param.mean, param.std);
  const auto alpha = normalize ? 1.0 / static_cast<double>(param.std[channel]) : 1.0;
  const auto beta = normalize ? -static_cast<double>(param.mean[channel]) * alpha : 0.0;
  const auto pad = clamp_pad(param.pad_value[channel]);
  return {alpha, beta, param.normalize_type == NormalizeType::Roi ? pad : pad * alpha + beta};
}

} // namespace hrt::preprocess

#endif // HRT_PREPROCESS_COMMON_HPP
