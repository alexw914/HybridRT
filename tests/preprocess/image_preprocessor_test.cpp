// -----------------------------------------------------------------------------
// HybridRT | C++20 Model Inference Framework
// File: tests/preprocess/image_preprocessor_test.cpp
// Description: Tests preprocessing parameters and resize geometry.
// -----------------------------------------------------------------------------

#include <hrt/core/context.hpp>
#include <hrt/preprocess/image_preprocessor.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <future>
#include <gtest/gtest.h>
#include <numeric>
#include <opencv2/core/utility.hpp>
#include <opencv2/imgproc.hpp>

namespace {

class UnsupportedPreprocessor : public hrt::preprocess::ImagePreprocessor {
public:
  KZ_NODISCARD auto type() const -> hrt::preprocess::ImagePreprocessorType override {
    return hrt::preprocess::ImagePreprocessorType::Auto;
  }

  KZ_NODISCARD auto memory_type() const -> hrt::core::MemoryType override { return hrt::core::MemoryType::Cpu; }

  KZ_NODISCARD auto accepts(hrt::core::MemoryType type) const -> bool override {
    return type == hrt::core::MemoryType::Cpu;
  }

  KZ_NODISCARD auto supports(hrt::preprocess::ImageOperation /*op*/, const hrt::core::Image& /*dst*/,
                             const hrt::core::Image& /*src*/) const -> bool override {
    return false;
  }
};

// Force both staging copies on the host. A crop can lose the original row alignment and require CPU fallback.
class StagingPreprocessor final : public UnsupportedPreprocessor {
public:
  KZ_NODISCARD auto accepts(hrt::core::MemoryType /*type*/) const -> bool override { return false; }

  KZ_NODISCARD auto supports(hrt::preprocess::ImageOperation op, const hrt::core::Image& /*dst*/,
                             const hrt::core::Image& src) const -> bool override {
    return op == hrt::preprocess::ImageOperation::Fused && src.stride().at(1) % 16 == 0;
  }

protected:
  auto fused(hrt::core::Image& dst, const hrt::preprocess::ImageTransform& transform, const hrt::core::Image& src,
             const hrt::preprocess::ImagePreprocessorParam& param, hrt::core::Stream* stream) -> bool override {
    return supports(hrt::preprocess::ImageOperation::Fused, dst, src) &&
           cpu_resize(dst, transform.dst_roi, src, transform.src_roi, param.interpolation_mode, stream);
  }
};

auto param_with(hrt::preprocess::ResizeType type) -> hrt::preprocess::ImagePreprocessorParam {
  hrt::preprocess::ImagePreprocessorParam param;
  param.resize_type = type;
  return param;
}

TEST(ImagePreprocessorTest, ParsesParams) {
  auto param = kitzoo::json::Json::parse(R"({
    "resize_type": "letter_box", "dst_image_format": "inter_bgr",
    "std": [255, 255, 255], "pad_scale": 1.5
  })")
                   .get<hrt::preprocess::ImagePreprocessorParam>();
  EXPECT_EQ(param.resize_type, hrt::preprocess::ResizeType::LetterBox);
  EXPECT_EQ(param.dst_image_format, hrt::core::ImageFormat::InterBgr);
  EXPECT_FLOAT_EQ(param.std[2], 255.0F);
  EXPECT_FLOAT_EQ(param.pad_scale, 1.5F);
  EXPECT_EQ(param.interpolation_mode, hrt::preprocess::InterpolationMode::Linear);
  EXPECT_EQ(param.device, hrt::preprocess::ImagePreprocessorType::Auto);
}

TEST(ImagePreprocessorTest, ReversesRotatedBoxesWithUniformScaling) {
  const hrt::core::RotatedRect rect{{20.0F, 15.0F}, {20.0F, 10.0F}, 45.0F};
  const hrt::preprocess::ImageTransform uniform{{0, 0, 64, 64}, {10, 20, 128, 128}, {64, 64}};
  const auto mapped = uniform.reverse(rect);
  EXPECT_FLOAT_EQ(mapped.center.x, 50.0F);
  EXPECT_FLOAT_EQ(mapped.center.y, 50.0F);
  EXPECT_FLOAT_EQ(mapped.size.width, 40.0F);
  EXPECT_FLOAT_EQ(mapped.size.height, 20.0F);
  EXPECT_FLOAT_EQ(mapped.angle, rect.angle);
}

TEST(ImagePreprocessorTest, LetterBoxCentersTheImage) {
  hrt::core::Rect dst_roi;
  hrt::core::Rect src_roi;
  ASSERT_TRUE(hrt::preprocess::calc_resize_position(dst_roi, src_roi, {0, 0, 640, 640}, {0, 0, 1280, 720}, {1280, 720},
                                                    param_with(hrt::preprocess::ResizeType::LetterBox)));
  EXPECT_EQ(dst_roi, (hrt::core::Rect{0, 140, 640, 360}));
  EXPECT_EQ(src_roi, (hrt::core::Rect{0, 0, 1280, 720}));
}

TEST(ImagePreprocessorTest, LetterBoxRoundsTheScaledSizeAsUltralytics) {
  const auto param = param_with(hrt::preprocess::ResizeType::LetterBox);
  hrt::core::Rect dst_roi;
  hrt::core::Rect src_roi;
  // 768 * 640 / 1366 = 359.82 rounds to 360, as Ultralytics' new_unpad.
  ASSERT_TRUE(
      hrt::preprocess::calc_resize_position(dst_roi, src_roi, {0, 0, 640, 640}, {0, 0, 1366, 768}, {1366, 768}, param));
  EXPECT_EQ(dst_roi, (hrt::core::Rect{0, 140, 640, 360}));
  // 727 / 2 = 363.5 rounds half to even, as Python's round(), leaving 138 rows of padding on each side.
  ASSERT_TRUE(
      hrt::preprocess::calc_resize_position(dst_roi, src_roi, {0, 0, 640, 640}, {0, 0, 1280, 727}, {1280, 727}, param));
  EXPECT_EQ(dst_roi, (hrt::core::Rect{0, 138, 640, 364}));
  // A thin source keeps at least one row.
  ASSERT_TRUE(
      hrt::preprocess::calc_resize_position(dst_roi, src_roi, {0, 0, 640, 640}, {0, 0, 2000, 1}, {2000, 1}, param));
  EXPECT_EQ(dst_roi, (hrt::core::Rect{0, 319, 640, 1}));
  // keep_ratio and center_crop truncate instead, so a degenerate region is rejected.
  EXPECT_FALSE(hrt::preprocess::calc_resize_position(dst_roi, src_roi, {0, 0, 640, 640}, {0, 0, 2000, 1}, {2000, 1},
                                                     param_with(hrt::preprocess::ResizeType::KeepRatio)));
  auto crop = param_with(hrt::preprocess::ResizeType::CenterCrop);
  crop.resize_short_size = 256;
  EXPECT_FALSE(hrt::preprocess::calc_resize_position(dst_roi, src_roi, {0, 0, 224, 224}, {0, 0, 1, 1}, {1, 1}, crop));
}

TEST(ImagePreprocessorTest, KeepRatioAnchorsTopLeft) {
  hrt::core::Rect dst_roi;
  hrt::core::Rect src_roi;
  ASSERT_TRUE(hrt::preprocess::calc_resize_position(dst_roi, src_roi, {0, 0, 640, 640}, {0, 0, 720, 1280}, {720, 1280},
                                                    param_with(hrt::preprocess::ResizeType::KeepRatio)));
  EXPECT_EQ(dst_roi, (hrt::core::Rect{0, 0, 360, 640}));
}

TEST(ImagePreprocessorTest, CenterCropUsesShortSide) {
  auto param = param_with(hrt::preprocess::ResizeType::CenterCrop);
  param.resize_short_size = 256;
  hrt::core::Rect dst_roi;
  hrt::core::Rect src_roi;
  ASSERT_TRUE(
      hrt::preprocess::calc_resize_position(dst_roi, src_roi, {0, 0, 224, 224}, {0, 0, 512, 256}, {512, 256}, param));
  EXPECT_EQ(dst_roi, (hrt::core::Rect{0, 0, 224, 224}));
  EXPECT_EQ(src_roi, (hrt::core::Rect{144, 16, 224, 224}));

  param.resize_short_size = -1;
  EXPECT_FALSE(
      hrt::preprocess::calc_resize_position(dst_roi, src_roi, {0, 0, 224, 224}, {0, 0, 512, 256}, {512, 256}, param));
}

TEST(ImagePreprocessorTest, PadOutsideClipsAtImageBorder) {
  hrt::core::Rect dst_roi;
  hrt::core::Rect src_roi;
  // A 50x100 box at the left edge padded to a square spans x in [-25, 75),
  // so the left quarter of the input stays as padding.
  ASSERT_TRUE(hrt::preprocess::calc_resize_position(dst_roi, src_roi, {0, 0, 200, 200}, {0, 0, 50, 100}, {640, 480},
                                                    param_with(hrt::preprocess::ResizeType::PadOutside)));
  EXPECT_EQ(src_roi, (hrt::core::Rect{0, 0, 75, 100}));
  EXPECT_EQ(dst_roi, (hrt::core::Rect{50, 0, 150, 200}));
}

TEST(ImagePreprocessorTest, TextLineUsesCeilingWidthAndZeroNormalizedPadding) {
  hrt::core::Image source(hrt::core::MemoryType::Cpu, hrt::core::ImageFormat::InterBgr, hrt::core::DataType::Uint8,
                          {5, 3});
  auto* pixels = static_cast<std::uint8_t*>(source.memory()->mutable_cpu());
  std::fill(pixels, pixels + source.buffer()->bytes(), std::uint8_t{255});
  hrt::core::Image output(hrt::core::MemoryType::Cpu, hrt::core::ImageFormat::PlanarBgr, hrt::core::DataType::Float32,
                          {16, 4});
  auto processor = hrt::preprocess::ImagePreprocessor::create(hrt::preprocess::ImagePreprocessorType::Cpu);
  hrt::preprocess::ImagePreprocessorParam param;
  param.dst_image_format = hrt::core::ImageFormat::PlanarBgr;
  param.resize_type = hrt::preprocess::ResizeType::TextLine;
  param.normalize_type = hrt::preprocess::NormalizeType::Roi;
  param.mean = {127.5F, 127.5F, 127.5F};
  param.std = param.mean;
  const auto transform = processor->process(output, source, {}, param);
  ASSERT_TRUE(transform);
  EXPECT_EQ(transform->dst_roi, (hrt::core::Rect{0, 0, 7, 4}));
  const auto* data = static_cast<const float*>(output.memory()->cpu());
  EXPECT_FLOAT_EQ(data[0], 1);
  EXPECT_FLOAT_EQ(data[15], 0);
}

} // namespace

namespace {

// BGR image of one color, optionally with padded rows.
struct HostImage {
  hrt::Vector<std::uint8_t> pixels;
  hrt::core::Image image;
};

auto uniform_bgr(int width, int height, hrt::Array<std::uint8_t, 3> bgr, std::size_t pitch = 0) -> HostImage {
  const auto row = pitch == 0 ? static_cast<std::size_t>(width) * 3 : pitch;
  hrt::Vector<std::uint8_t> pixels(row * static_cast<std::size_t>(height), 0);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      auto* px = pixels.data() + static_cast<std::size_t>(y) * row + static_cast<std::size_t>(x) * 3;
      px[0] = bgr[0];
      px[1] = bgr[1];
      px[2] = bgr[2];
    }
  }
  auto image = hrt::core::Image::wrap(hrt::core::MemoryType::Cpu, pixels.data(), hrt::core::ImageFormat::InterBgr,
                                      {width, height}, hrt::core::DataType::Uint8, pitch);
  return {std::move(pixels), std::move(*image)};
}

auto planar_at(const hrt::core::Image& image, int plane, int x, int y) -> float {
  const auto* base = static_cast<const std::byte*>(image.memory()->cpu());
  const auto& stride = image.stride();
  const auto* row = base + static_cast<std::size_t>(plane) * stride[1] + static_cast<std::size_t>(y) * stride[2];
  return reinterpret_cast<const float*>(row)[x];
}

TEST(ImagePreprocessorTest, LetterBoxesBgrIntoNormalizedPlanarRgb) {
  // Wrapped with padded rows to exercise strided host input.
  auto src = uniform_bgr(8, 4, {10, 20, 30}, 32);
  hrt::core::Image dst(hrt::core::MemoryType::Cpu, hrt::core::ImageFormat::PlanarRgb, hrt::core::DataType::Float32,
                       {8, 8});

  hrt::preprocess::ImagePreprocessorParam param;
  param.resize_type = hrt::preprocess::ResizeType::LetterBox;
  param.std = {255.0F, 255.0F, 255.0F};
  param.pad_value = {114.0F, 114.0F, 114.0F};
  auto preprocessor = hrt::preprocess::ImagePreprocessor::create(hrt::preprocess::ImagePreprocessorType::Cpu);

  auto transform = preprocessor->process(dst, src.image, {}, param);
  ASSERT_TRUE(transform);
  EXPECT_EQ(transform->dst_roi, (hrt::core::Rect{0, 2, 8, 4}));
  EXPECT_EQ(transform->src_roi, (hrt::core::Rect{0, 0, 8, 4}));
  EXPECT_EQ(transform->input_size, (hrt::core::Size{8, 8}));
  EXPECT_FLOAT_EQ(planar_at(dst, 0, 3, 3), 30.0F / 255.0F);
  EXPECT_FLOAT_EQ(planar_at(dst, 1, 3, 3), 20.0F / 255.0F);
  EXPECT_FLOAT_EQ(planar_at(dst, 2, 3, 3), 10.0F / 255.0F);
  EXPECT_FLOAT_EQ(planar_at(dst, 0, 0, 0), 114.0F / 255.0F);
  EXPECT_FLOAT_EQ(planar_at(dst, 2, 7, 7), 114.0F / 255.0F);
}

TEST(ImagePreprocessorTest, FallsBackToCpuWithoutStepOverrides) {
  auto src = uniform_bgr(8, 4, {10, 20, 30}, 32);
  hrt::core::Image dst(hrt::core::MemoryType::Cpu, hrt::core::ImageFormat::PlanarRgb, hrt::core::DataType::Float32,
                       {8, 8});
  hrt::preprocess::ImagePreprocessorParam param;
  param.resize_type = hrt::preprocess::ResizeType::LetterBox;
  param.std = {255.0F, 255.0F, 255.0F};
  param.pad_value = {114.0F, 114.0F, 114.0F};
  UnsupportedPreprocessor processor;

  const auto transform = processor.process(dst, src.image, {}, param);
  ASSERT_TRUE(transform);
  EXPECT_EQ(transform->dst_roi, (hrt::core::Rect{0, 2, 8, 4}));
  EXPECT_EQ(transform->src_roi, src.image.rect());
  EXPECT_FLOAT_EQ(planar_at(dst, 0, 3, 3), 30.0F / 255.0F);
  EXPECT_FLOAT_EQ(planar_at(dst, 1, 3, 3), 20.0F / 255.0F);
  EXPECT_FLOAT_EQ(planar_at(dst, 2, 3, 3), 10.0F / 255.0F);
  EXPECT_FLOAT_EQ(planar_at(dst, 0, 0, 0), 114.0F / 255.0F);
  EXPECT_FLOAT_EQ(planar_at(dst, 2, 7, 7), 114.0F / 255.0F);
}

TEST(ImagePreprocessorTest, NormalizesOnlyTheRoiWhenAsked) {
  auto src = uniform_bgr(8, 4, {10, 20, 30});
  hrt::core::Image dst(hrt::core::MemoryType::Cpu, hrt::core::ImageFormat::PlanarBgr, hrt::core::DataType::Float32,
                       {8, 8});

  hrt::preprocess::ImagePreprocessorParam param;
  param.resize_type = hrt::preprocess::ResizeType::LetterBox;
  param.normalize_type = hrt::preprocess::NormalizeType::Roi;
  param.mean = {10.0F, 10.0F, 10.0F};
  param.std = {2.0F, 2.0F, 2.0F};
  param.pad_value = {1.0F, 2.0F, 3.0F};
  auto preprocessor = hrt::preprocess::ImagePreprocessor::create(hrt::preprocess::ImagePreprocessorType::Cpu);

  ASSERT_TRUE(preprocessor->process(dst, src.image, {}, param));
  EXPECT_FLOAT_EQ(planar_at(dst, 0, 4, 4), 0.0F);
  EXPECT_FLOAT_EQ(planar_at(dst, 2, 4, 4), 10.0F);
  EXPECT_FLOAT_EQ(planar_at(dst, 0, 0, 0), 1.0F);
  EXPECT_FLOAT_EQ(planar_at(dst, 2, 0, 7), 3.0F);
}

TEST(ImagePreprocessorTest, ConvertsAndNormalizesAllByteValuesWithChannelOrderAndPadding) {
  using namespace hrt::core;
  using namespace hrt::preprocess;
  auto src = uniform_bgr(256, 4, {0, 0, 0}, 784);
  for (int y = 0; y < 4; ++y) {
    for (int x = 0; x < 256; ++x) {
      auto* pixel = src.pixels.data() + y * 784 + x * 3;
      pixel[0] = static_cast<std::uint8_t>(x);
      pixel[1] = static_cast<std::uint8_t>(255 - x);
      pixel[2] = static_cast<std::uint8_t>((x + 127) % 256);
    }
  }
  auto processor = ImagePreprocessor::create(ImagePreprocessorType::Cpu);
  ASSERT_NE(processor, nullptr);
  for (const auto source_format : {ImageFormat::InterRgb, ImageFormat::InterBgr}) {
    auto source = Image::wrap(MemoryType::Cpu, src.pixels.data(), source_format, {256, 4}, DataType::Uint8, 784);
    ASSERT_TRUE(source);
    for (const auto target_format : {ImageFormat::PlanarRgb, ImageFormat::PlanarBgr}) {
      Image dst(MemoryType::Cpu, target_format, DataType::Float32, {256, 8}, {25344, 8448, 1056});
      ASSERT_TRUE(dst.valid());
      for (const auto mode : {NormalizeType::Full, NormalizeType::Roi, NormalizeType::None}) {
        for (const bool identity : {false, true}) {
          ImagePreprocessorParam param;
          param.resize_type = ResizeType::LetterBox;
          param.dst_image_format = target_format;
          param.normalize_type = mode;
          param.mean = identity ? hrt::Array<float, 3>{0, 0, 0} : hrt::Array<float, 3>{10, 20, 30};
          param.std = identity ? hrt::Array<float, 3>{1, 1, 1} : hrt::Array<float, 3>{2, 3, 4};
          param.pad_value = {11, 22, 33};
          ASSERT_TRUE(processor->process(dst, *source, {}, param));
          const auto swap = (source_format == ImageFormat::InterRgb) != (target_format == ImageFormat::PlanarRgb);
          for (int c = 0; c < 3; ++c) {
            const auto channel = static_cast<std::size_t>(c);
            const auto input_channel = swap ? 2 - c : c;
            for (int y = 0; y < 8; ++y) {
              const auto padding = y < 2 || y >= 6;
              for (int x = 0; x < 256; ++x) {
                float expected = padding ? param.pad_value[channel]
                                         : src.pixels[static_cast<std::size_t>((y - 2) * 784 + x * 3 + input_channel)];
                if (mode == NormalizeType::Full || (mode == NormalizeType::Roi && !padding))
                  expected = (expected - param.mean[channel]) / param.std[channel];
                EXPECT_NEAR(planar_at(dst, c, x, y), expected, 1.0e-5F);
              }
            }
          }
        }
      }
    }
  }
}

TEST(ImagePreprocessorTest, NormalizesInterleavedFloatOutputThroughFallback) {
  using namespace hrt::core;
  using namespace hrt::preprocess;
  auto src = uniform_bgr(8, 4, {10, 20, 30});
  Image dst(MemoryType::Cpu, ImageFormat::InterRgb, DataType::Float32, {8, 4});
  ImagePreprocessorParam param;
  param.dst_image_format = ImageFormat::InterRgb;
  param.mean = {10, 20, 30};
  param.std = {2, 3, 4};
  auto processor = ImagePreprocessor::create(ImagePreprocessorType::Cpu);
  ASSERT_TRUE(processor->process(dst, src.image, {}, param));
  const auto* values = static_cast<const float*>(dst.memory()->cpu());
  for (int i = 0; i < 8 * 4; ++i) {
    EXPECT_FLOAT_EQ(values[i * 3], 10.0F);
    EXPECT_FLOAT_EQ(values[i * 3 + 1], 0.0F);
    EXPECT_FLOAT_EQ(values[i * 3 + 2], -5.0F);
  }
}

// Element (c, x, y) of a planar, gray or interleaved uint8 or float32 host
// image; stride[i] steps dim i - 1 and the last dim is packed.
auto value_at(const hrt::core::Image& image, int c, int x, int y) -> float {
  const auto* base = static_cast<const std::byte*>(image.memory()->cpu());
  const auto& stride = image.stride();
  const auto element = image.data_type() == hrt::core::DataType::Float32 ? sizeof(float) : 1;
  const auto planar = image.format() == hrt::core::ImageFormat::PlanarRgb ||
                      image.format() == hrt::core::ImageFormat::PlanarBgr ||
                      image.format() == hrt::core::ImageFormat::Gray;
  const auto offset = planar ? static_cast<std::size_t>(c) * stride[1] + static_cast<std::size_t>(y) * stride[2] +
                                   static_cast<std::size_t>(x) * element
                             : static_cast<std::size_t>(y) * stride[1] + static_cast<std::size_t>(x) * stride[2] +
                                   static_cast<std::size_t>(c) * element;
  if (image.data_type() == hrt::core::DataType::Float32)
    return *reinterpret_cast<const float*>(base + offset);
  return static_cast<float>(*reinterpret_cast<const std::uint8_t*>(base + offset));
}

TEST(ImagePreprocessorTest, MatchesOpenCvForOddEvenAndFractionalCrops) {
  using namespace hrt::core;
  using namespace hrt::preprocess;
  auto src = uniform_bgr(20, 18, {}, 64);
  cv::Mat frame(18, 20, CV_8UC3, src.pixels.data(), 64);
  cv::RNG(42).fill(frame, cv::RNG::UNIFORM, 0, 256);
  auto cpu = ImagePreprocessor::create(ImagePreprocessorType::Cpu);
  Image dst(MemoryType::Cpu, ImageFormat::PlanarRgb, DataType::Float32, {5, 3}, {288, 96, 32});
  ImagePreprocessorParam param;
  for (const auto size : {Size{15, 9}, Size{15, 15}, Size{15, 12}, Size{14, 9}, Size{5, 3}}) {
    const Rect crop{3, 1, size.width, size.height};
    for (const auto& [mode, method] : {hrt::Pair{InterpolationMode::Linear, cv::INTER_LINEAR},
                                       hrt::Pair{InterpolationMode::Nearest, cv::INTER_NEAREST},
                                       hrt::Pair{InterpolationMode::Cubic, cv::INTER_CUBIC}}) {
      param.interpolation_mode = mode;
      const auto transform = cpu->process(dst, src.image, crop, param);
      if (!transform) {
        FAIL() << "Preprocessing failed";
      }
      EXPECT_EQ(transform->src_roi, crop);
      EXPECT_EQ(transform->dst_roi, dst.rect());
      cv::Mat reference;
      cv::resize(frame(cv::Rect(crop.x, crop.y, crop.width, crop.height)), reference, {5, 3}, 0, 0, method);
      for (int y = 0; y < 3; ++y) {
        for (int x = 0; x < 5; ++x) {
          const auto pixel = reference.at<cv::Vec3b>(y, x);
          EXPECT_EQ(planar_at(dst, 0, x, y), pixel(2));
          EXPECT_EQ(planar_at(dst, 1, x, y), pixel(1));
          EXPECT_EQ(planar_at(dst, 2, x, y), pixel(0));
        }
      }
    }
  }
}

TEST(ImagePreprocessorTest, ConvertsPaddedBytePlanesAndSwapsEqualSizeCrops) {
  using namespace hrt::core;
  using namespace hrt::preprocess;
  auto src = uniform_bgr(9, 5, {}, 32);
  std::iota(src.pixels.begin(), src.pixels.end(), std::uint8_t{0});
  auto cpu = ImagePreprocessor::create(ImagePreprocessorType::Cpu);
  const Rect crop{2, 1, 5, 3};
  for (const auto format : {ImageFormat::PlanarRgb, ImageFormat::PlanarBgr, ImageFormat::InterRgb}) {
    const bool planar = format != ImageFormat::InterRgb;
    const Stride stride = planar ? Stride{96, 32, 8} : Stride{60, 20, 3};
    Image converted(MemoryType::Cpu, format, DataType::Uint8, crop.size(), stride);
    std::memset(converted.memory()->mutable_cpu(), 255, converted.buffer()->bytes());
    ImagePreprocessorParam param;
    param.dst_image_format = format;
    ASSERT_TRUE(cpu->process(converted, src.image, crop, param));
    const auto* bytes = static_cast<const std::uint8_t*>(converted.memory()->cpu());
    Image back(MemoryType::Cpu, ImageFormat::InterBgr, DataType::Uint8, crop.size(), {60, 20, 3});
    param.dst_image_format = ImageFormat::InterBgr;
    ASSERT_TRUE(cpu->process(back, converted, {}, param));
    for (int y = 0; y < crop.height; ++y) {
      EXPECT_EQ(bytes[planar ? (y * 8) + 5 : (y * 20) + 15], 255);
      for (int x = 0; x < crop.width; ++x) {
        for (int c = 0; c < 3; ++c) {
          const auto value = value_at(src.image, c, x + crop.x, y + crop.y);
          EXPECT_EQ(value_at(converted, format == ImageFormat::PlanarBgr ? c : 2 - c, x, y), value);
          EXPECT_EQ(value_at(back, c, x, y), value);
        }
      }
    }
  }
}

TEST(ImagePreprocessorTest, NormalizesZeroMeanInterleavedOutputWithFullOrRoiPadding) {
  using namespace hrt::core;
  using namespace hrt::preprocess;
  const auto src = uniform_bgr(4, 2, {7, 11, 19}, 16);
  Image dst(MemoryType::Cpu, ImageFormat::InterRgb, DataType::Float32, {4, 4}, {256, 64, 12});
  auto cpu = ImagePreprocessor::create(ImagePreprocessorType::Cpu);
  ImagePreprocessorParam param;
  param.dst_image_format = ImageFormat::InterRgb;
  param.resize_type = ResizeType::LetterBox;
  param.pad_value = {13, 17, 23};
  param.std = {255, 3, 4};
  for (const auto mode : {NormalizeType::Full, NormalizeType::Roi}) {
    param.normalize_type = mode;
    ASSERT_TRUE(cpu->process(dst, src.image, {}, param));
    EXPECT_FLOAT_EQ(value_at(dst, 0, 1, 1), 19.0F / 255);
    EXPECT_FLOAT_EQ(value_at(dst, 1, 1, 1), 11.0F / 3);
    EXPECT_FLOAT_EQ(value_at(dst, 2, 1, 1), 7.0F / 4);
    EXPECT_FLOAT_EQ(value_at(dst, 0, 1, 0), mode == NormalizeType::Full ? 13.0F / 255 : 13.0F);
    EXPECT_FLOAT_EQ(value_at(dst, 2, 1, 3), mode == NormalizeType::Full ? 23.0F / 4 : 23.0F);
  }
}

// A CUDA batch runs as one launch per 16 samples and must match single calls, whatever mix of sources it holds.
TEST(ImagePreprocessorTest, CudaBatchMatchesSingleCalls) {
  using namespace hrt::core;
  using namespace hrt::preprocess;
  auto context = Context::create(DeviceType::Cuda);
  if (!context)
    GTEST_SKIP() << "CUDA unavailable";
  context->set_current();
  auto stream = context->create_stream();
  auto batched = ImagePreprocessor::create(ImagePreprocessorType::Cuda);
  auto single = ImagePreprocessor::create(ImagePreprocessorType::Cuda);
  ASSERT_TRUE(stream && batched && single);
  constexpr std::size_t kSamples = 20;
  hrt::Vector<hrt::Vector<std::uint8_t>> pixels(kSamples);
  hrt::Vector<Image> hosts;
  hrt::Vector<Image> srcs;
  hrt::Vector<Rect> rects;
  for (std::size_t i = 0; i < kSamples; ++i) {
    const Size size{40 + static_cast<int>(i) * 6, 30 + static_cast<int>(i % 5) * 8};
    const auto nv12 = i % 3 == 1;
    pixels[i].resize(static_cast<std::size_t>(size.width * size.height) * 3);
    for (std::size_t k = 0; k < pixels[i].size(); ++k)
      pixels[i][k] = static_cast<std::uint8_t>((k * 31 + i * 17) % 256);
    auto host = Image::wrap(MemoryType::Cpu, pixels[i].data(), nv12 ? ImageFormat::Nv12 : ImageFormat::InterBgr, size);
    ASSERT_TRUE(host);
    hosts.push_back(*host);
    if (i % 2 == 0) {
      Image device(MemoryType::Cuda, host->format(), DataType::Uint8, size);
      ASSERT_TRUE(Buffer::copy(*device.buffer(), *host->buffer(), CopyPolicy::AutoDstStride, stream.get()));
      srcs.push_back(std::move(device));
    } else {
      srcs.push_back(*host);
    }
    rects.push_back(i % 4 == 3 ? Rect{3, 1, size.width - 8, size.height - 4} : Rect{});
  }
  ImagePreprocessorParam param;
  param.resize_type = ResizeType::LetterBox;
  param.mean = {2, 4, 6};
  param.std = {2, 4, 8};
  param.pad_value = {114, 20, 250};
  for (const bool device_target : {true, false}) {
    SCOPED_TRACE(device_target);
    const auto memory = device_target ? MemoryType::Cuda : MemoryType::Cpu;
    hrt::Vector<Image> outputs;
    hrt::Vector<Image> expected;
    for (std::size_t i = 0; i < kSamples; ++i) {
      outputs.emplace_back(memory, ImageFormat::PlanarRgb, DataType::Float32, Size{32, 24});
      expected.emplace_back(memory, ImageFormat::PlanarRgb, DataType::Float32, Size{32, 24});
    }
    for (int run = 0; run < 2; ++run) {
      const auto transforms = batched->process(outputs, srcs, rects, param, stream.get());
      ASSERT_TRUE(transforms);
      for (std::size_t i = 0; i < kSamples; ++i) {
        SCOPED_TRACE(i);
        const auto transform = single->process(expected[i], srcs[i], rects[i], param, stream.get());
        ASSERT_TRUE(transform);
        EXPECT_EQ((*transforms)[i].dst_roi, transform->dst_roi);
        EXPECT_EQ((*transforms)[i].src_roi, transform->src_roi);
        Image a(MemoryType::Cpu, ImageFormat::PlanarRgb, DataType::Float32, Size{32, 24});
        Image b(MemoryType::Cpu, ImageFormat::PlanarRgb, DataType::Float32, Size{32, 24});
        ASSERT_TRUE(Buffer::copy(*a.buffer(), *outputs[i].buffer(), CopyPolicy::DirectCopy, stream.get()));
        ASSERT_TRUE(Buffer::copy(*b.buffer(), *expected[i].buffer(), CopyPolicy::DirectCopy, stream.get()));
        stream->synchronize();
        EXPECT_EQ(std::memcmp(a.memory()->cpu(), b.memory()->cpu(), a.buffer()->bytes()), 0);
      }
    }
  }
}

// Conversions the CUDA kernel does not run go to the CPU operators, with the same result.
TEST(ImagePreprocessorTest, CudaLeavesUnfusedConversionsToTheCpu) {
  using namespace hrt::core;
  using namespace hrt::preprocess;
  auto context = Context::create(DeviceType::Cuda);
  if (!context)
    GTEST_SKIP() << "CUDA unavailable";
  context->set_current();
  auto stream = context->create_stream();
  auto cuda = ImagePreprocessor::create(ImagePreprocessorType::Cuda);
  auto cpu = ImagePreprocessor::create(ImagePreprocessorType::Cpu);
  ASSERT_TRUE(stream && cuda && cpu);
  auto bgr = uniform_bgr(24, 16, {0, 0, 0});
  for (std::size_t i = 0; i < bgr.pixels.size(); ++i)
    bgr.pixels[i] = static_cast<std::uint8_t>((i * 37) % 251);
  hrt::Vector<std::uint8_t> yuv(24 * 16 * 3 / 2);
  for (std::size_t i = 0; i < yuv.size(); ++i)
    yuv[i] = static_cast<std::uint8_t>((i * 53) % 241);
  const auto nv12 = Image::wrap(MemoryType::Cpu, yuv.data(), ImageFormat::Nv12, {24, 16});
  Image gray(MemoryType::Cpu, ImageFormat::Gray, DataType::Uint8, {24, 16});
  hrt::Vector<std::uint8_t> rgba_pixels(24 * 16 * 4);
  for (std::size_t i = 0; i < rgba_pixels.size(); ++i)
    rgba_pixels[i] = static_cast<std::uint8_t>((i * 29) % 239);
  const auto rgba = Image::wrap(MemoryType::Cpu, rgba_pixels.data(), ImageFormat::InterRgba, {24, 16});
  ASSERT_TRUE(nv12 && rgba && gray.valid() && cpu->process(gray, bgr.image, {}, {}));

  struct Case {
    const Image* source;
    ImageFormat format;
    InterpolationMode mode;
  };

  for (const auto& item : {Case{&*rgba, ImageFormat::PlanarRgb, InterpolationMode::Cubic},
                           Case{&bgr.image, ImageFormat::Gray, InterpolationMode::Linear},
                           Case{&*nv12, ImageFormat::Gray, InterpolationMode::Linear},
                           Case{&gray, ImageFormat::Gray, InterpolationMode::Nearest}}) {
    for (const bool device_source : {false, true}) {
      SCOPED_TRACE(testing::Message() << "format " << static_cast<int>(item.format) << " mode "
                                      << static_cast<int>(item.mode) << " device " << device_source);
      ImagePreprocessorParam param;
      param.resize_type = ResizeType::LetterBox;
      param.interpolation_mode = item.mode;
      param.dst_image_format = item.format;
      param.mean = {2, 4, 6};
      param.std = {2, 4, 8};
      param.pad_value = {114, 20, 250};
      Image device(MemoryType::Cuda, item.source->format(), item.source->data_type(), item.source->size());
      ASSERT_TRUE(Buffer::copy(*device.buffer(), *item.source->buffer(), CopyPolicy::AutoDstStride, stream.get()));
      const auto& source = device_source ? device : *item.source;
      Image expected(MemoryType::Cpu, item.format, DataType::Float32, {16, 16});
      Image actual(MemoryType::Cuda, item.format, DataType::Float32, {16, 16});
      Image host(MemoryType::Cpu, item.format, DataType::Float32, {16, 16});
      ASSERT_TRUE(cpu->process(expected, *item.source, {1, 1, 20, 13}, param));
      ASSERT_TRUE(cuda->process(actual, source, {1, 1, 20, 13}, param, stream.get()));
      ASSERT_TRUE(Buffer::copy(*host.buffer(), *actual.buffer(), CopyPolicy::DirectCopy, stream.get()));
      stream->synchronize();
      EXPECT_EQ(std::memcmp(host.memory()->cpu(), expected.memory()->cpu(), expected.buffer()->bytes()), 0);
    }
  }
}

TEST(ImagePreprocessorTest, CropsTheSourceRect) {
  // Left half blue, right half red; cropping the right half yields pure red.
  auto src = uniform_bgr(8, 4, {255, 0, 0});
  auto* pixels = src.pixels.data();
  for (int y = 0; y < 4; ++y) {
    for (int x = 4; x < 8; ++x) {
      auto* px = pixels + (y * 8 + x) * 3;
      px[0] = 0;
      px[2] = 255;
    }
  }
  hrt::core::Image dst(hrt::core::MemoryType::Cpu, hrt::core::ImageFormat::InterRgb, hrt::core::DataType::Uint8,
                       {2, 2});
  auto preprocessor = hrt::preprocess::ImagePreprocessor::create(hrt::preprocess::ImagePreprocessorType::Cpu);
  const hrt::preprocess::ImagePreprocessorParam param;

  auto transform = preprocessor->process(dst, src.image, {4, 0, 4, 4}, param);
  ASSERT_TRUE(transform);
  EXPECT_EQ(transform->src_roi, (hrt::core::Rect{4, 0, 4, 4}));
  const auto* out = static_cast<const std::uint8_t*>(dst.memory()->cpu());
  for (int i = 0; i < 4; ++i) {
    EXPECT_EQ(out[i * 3 + 0], 255);
    EXPECT_EQ(out[i * 3 + 2], 0);
  }
}

TEST(ImagePreprocessorTest, ProcessesABatchLikeSingleCalls) {
  using namespace hrt::core;
  using namespace hrt::preprocess;
  // Several OpenCV threads let the CPU run the samples in parallel.
  const auto threads = cv::getNumThreads();
  cv::setNumThreads(4);
  hrt::Vector<HostImage> sources;
  sources.push_back(uniform_bgr(16, 8, {10, 20, 30}));
  sources.push_back(uniform_bgr(9, 13, {40, 50, 60}, 32));
  sources.push_back(uniform_bgr(20, 20, {70, 80, 90}));
  sources.push_back(uniform_bgr(7, 3, {100, 110, 120}));
  hrt::Vector<Image> srcs;
  for (const auto& source : sources)
    srcs.push_back(source.image);
  const hrt::Vector<Rect> rects{{}, {1, 2, 6, 9}, {4, 4, 12, 8}, {}};
  ImagePreprocessorParam param;
  param.resize_type = ResizeType::LetterBox;
  param.mean = {1, 2, 3};
  param.std = {2, 4, 8};
  param.pad_value = {114, 114, 114};
  auto make = []() -> hrt::Vector<Image> {
    hrt::Vector<Image> images;
    for (int i = 0; i < 4; ++i)
      images.emplace_back(MemoryType::Cpu, ImageFormat::PlanarRgb, DataType::Float32, Size{12, 10});
    return images;
  };
  auto batched = make();
  auto single = make();
  auto processor = ImagePreprocessor::create(ImagePreprocessorType::Cpu);
  for (int run = 0; run < 2; ++run) {
    const auto transforms = processor->process(batched, srcs, rects, param);
    ASSERT_TRUE(transforms);
    ASSERT_EQ(transforms->size(), srcs.size());
    auto reference = ImagePreprocessor::create(ImagePreprocessorType::Cpu);
    for (std::size_t i = 0; i < srcs.size(); ++i) {
      SCOPED_TRACE(i);
      const auto expected = reference->process(single[i], srcs[i], rects[i], param);
      ASSERT_TRUE(expected);
      EXPECT_EQ((*transforms)[i].dst_roi, expected->dst_roi);
      EXPECT_EQ((*transforms)[i].src_roi, expected->src_roi);
      const auto bytes = batched[i].buffer()->bytes();
      EXPECT_EQ(std::memcmp(batched[i].memory()->cpu(), single[i].memory()->cpu(), bytes), 0);
    }
  }

  // Mismatched counts and a failing sample fail the whole batch.
  EXPECT_FALSE(processor->process(std::span(batched).first(3), srcs, {}, param));
  EXPECT_FALSE(processor->process(batched, srcs, std::span(rects).first(2), param));
  EXPECT_FALSE(processor->process(std::span<Image>{}, std::span<const Image>{}, {}, param));
  auto outside = rects;
  outside[2] = {10, 10, 20, 20};
  EXPECT_FALSE(processor->process(batched, srcs, outside, param));
  cv::setNumThreads(threads);
}

TEST(ImagePreprocessorTest, CopiesStagedBatchesBackAfterFusionOrFallback) {
  using namespace hrt::core;
  using namespace hrt::preprocess;
  auto first = uniform_bgr(16, 8, {}, 64);
  std::iota(first.pixels.begin(), first.pixels.end(), std::uint8_t{0});
  const auto second = uniform_bgr(16, 8, {10, 20, 30}, 64);
  const hrt::Array<Image, 2> srcs{first.image, second.image};
  hrt::Array<Image, 2> dsts{Image(MemoryType::Cpu, ImageFormat::InterRgb, DataType::Uint8, {5, 3}, {60, 20, 3}),
                            Image(MemoryType::Cpu, ImageFormat::InterRgb, DataType::Uint8, {5, 3}, {60, 20, 3})};
  Image reference(MemoryType::Cpu, ImageFormat::InterRgb, DataType::Uint8, {5, 3});
  auto cpu = ImagePreprocessor::create(ImagePreprocessorType::Cpu);
  StagingPreprocessor processor;
  ImagePreprocessorParam param;
  param.dst_image_format = ImageFormat::InterRgb;
  for (const auto crop : {Rect{}, Rect{4, 3, 5, 3}, Rect{3, 1, 7, 6}, Rect{}}) {
    const hrt::Array<Rect, 2> rects{crop, Rect{}};
    const auto transforms = processor.process(dsts, srcs, rects, param);
    if (!transforms) {
      FAIL() << "Preprocessing failed";
    }
    for (std::size_t i = 0; i < srcs.size(); ++i) {
      const auto expected = cpu->process(reference, srcs.at(i), rects.at(i), param);
      if (!expected) {
        FAIL() << "Preprocessing failed";
      }
      EXPECT_EQ(transforms->at(i).src_roi, expected->src_roi);
      EXPECT_EQ(transforms->at(i).dst_roi, expected->dst_roi);
      const auto* actual = static_cast<const std::byte*>(dsts.at(i).memory()->cpu());
      const auto* wanted = static_cast<const std::byte*>(reference.memory()->cpu());
      for (std::size_t y = 0; y < 3; ++y) {
        EXPECT_EQ(std::memcmp(actual + (y * 20), wanted + (y * 15), 15), 0);
      }
    }
  }
}

TEST(ImagePreprocessorTest, CudaConvertsGrayInputs) {
  using namespace hrt::core;
  using namespace hrt::preprocess;
  auto cuda = ImagePreprocessor::create(ImagePreprocessorType::Cuda);
  if (!cuda)
    GTEST_SKIP() << "CUDA preprocessing unavailable";
  auto cpu = ImagePreprocessor::create(ImagePreprocessorType::Cpu);
  const Size src_size{64, 48};
  constexpr std::size_t kPitch = 72; // Padded row stride.
  hrt::Vector<std::uint8_t> pixels(static_cast<std::size_t>(src_size.height) * kPitch, 0);
  for (int y = 0; y < src_size.height; ++y) {
    for (int x = 0; x < src_size.width; ++x)
      pixels[static_cast<std::size_t>(y) * kPitch + static_cast<std::size_t>(x)] =
          static_cast<std::uint8_t>((x * 3 + y * 5) % 256);
  }
  auto src = Image::wrap(MemoryType::Cpu, pixels.data(), ImageFormat::Gray, src_size, DataType::Uint8, kPitch);
  ASSERT_TRUE(src);
  Image device(MemoryType::Cuda, ImageFormat::Gray, DataType::Uint8, src_size);
  ASSERT_TRUE(Buffer::copy(*device.buffer(), *src->buffer(), CopyPolicy::AutoDstStride));

  ImagePreprocessorParam param;
  param.resize_type = ResizeType::LetterBox;
  param.std = {255, 255, 255};
  param.pad_value = {114, 114, 114};
  const Rect crop{6, 4, 52, 40};
  Image expected(MemoryType::Cpu, ImageFormat::PlanarRgb, DataType::Float32, {32, 32});
  Image from_host(MemoryType::Cpu, ImageFormat::PlanarRgb, DataType::Float32, {32, 32});
  Image from_device(MemoryType::Cpu, ImageFormat::PlanarRgb, DataType::Float32, {32, 32});
  ASSERT_TRUE(cuda->supports(ImageOperation::Fused, from_host, *src));
  ASSERT_TRUE(cpu->process(expected, *src, crop, param));
  ASSERT_TRUE(cuda->process(from_host, *src, crop, param));
  ASSERT_TRUE(cuda->process(from_device, device, crop, param));
  const auto* want = static_cast<const float*>(expected.memory()->cpu());
  const auto* host_got = static_cast<const float*>(from_host.memory()->cpu());
  const auto* device_got = static_cast<const float*>(from_device.memory()->cpu());
  for (std::size_t i = 0; i < 3 * 32 * 32; ++i) {
    EXPECT_NEAR(host_got[i], want[i], 2.0F / 255.0F) << "host index " << i;
    EXPECT_NEAR(device_got[i], want[i], 2.0F / 255.0F) << "device index " << i;
  }
}

TEST(ImagePreprocessorTest, CudaStagesOnlyTheCroppedHostRegion) {
  using namespace hrt::core;
  using namespace hrt::preprocess;
  auto cuda = ImagePreprocessor::create(ImagePreprocessorType::Cuda);
  if (!cuda)
    GTEST_SKIP() << "CUDA preprocessing unavailable";
  const auto pitch = std::size_t{64 * 3 + 8};
  auto src = uniform_bgr(64, 48, {0, 0, 0}, pitch);
  for (std::size_t i = 0; i < src.pixels.size(); ++i)
    src.pixels[i] = static_cast<std::uint8_t>((i * 37) % 251);
  Image device(MemoryType::Cuda, ImageFormat::InterBgr, DataType::Uint8, {64, 48});
  ASSERT_TRUE(Buffer::copy(*device.buffer(), *src.image.buffer(), CopyPolicy::AutoDstStride));
  // Staging only the crop and its margin must not change what resize reads, borders included.
  for (const auto crop : {Rect{10, 6, 30, 20}, Rect{0, 0, 17, 48}, Rect{50, 40, 14, 8}}) {
    for (const auto interpolation : {InterpolationMode::Linear, InterpolationMode::Nearest, InterpolationMode::Cubic}) {
      ImagePreprocessorParam param;
      param.resize_type = ResizeType::LetterBox;
      param.interpolation_mode = interpolation;
      Image from_host(MemoryType::Cpu, ImageFormat::PlanarRgb, DataType::Float32, {32, 32});
      Image from_device(MemoryType::Cpu, ImageFormat::PlanarRgb, DataType::Float32, {32, 32});
      const auto host_transform = cuda->process(from_host, src.image, crop, param);
      const auto device_transform = cuda->process(from_device, device, crop, param);
      ASSERT_TRUE(host_transform);
      ASSERT_TRUE(device_transform);
      EXPECT_EQ(host_transform->src_roi, crop);
      EXPECT_EQ(host_transform->dst_roi, device_transform->dst_roi);
      for (int c = 0; c < 3; ++c)
        for (int y = 0; y < 32; ++y)
          for (int x = 0; x < 32; ++x)
            ASSERT_EQ(planar_at(from_host, c, x, y), planar_at(from_device, c, x, y));
    }
  }
}

TEST(ImagePreprocessorTest, CudaFusedKernelMatchesCpu) {
  using namespace hrt::core;
  using namespace hrt::preprocess;
  auto context = Context::create(DeviceType::Cuda);
  if (!context)
    GTEST_SKIP() << "CUDA unavailable";
  context->set_current();
  auto stream = context->create_stream();
  auto cuda = ImagePreprocessor::create(ImagePreprocessorType::Cuda);
  auto cpu = ImagePreprocessor::create(ImagePreprocessorType::Cpu);
  ASSERT_TRUE(stream && cuda && cpu);
  auto src = uniform_bgr(97, 61, {0, 0, 0}, 97 * 3 + 5);
  for (std::size_t i = 0; i < src.pixels.size(); ++i)
    src.pixels[i] = static_cast<std::uint8_t>((i * 7919 + i / 13) % 256);
  const auto rgb =
      Image::wrap(MemoryType::Cpu, src.pixels.data(), ImageFormat::InterRgb, {97, 61}, DataType::Uint8, 97 * 3 + 5);
  // YUV of even size with a padded pitch; the crop below starts at odd coordinates.
  hrt::Vector<std::uint8_t> yuv(104 * 60 * 3 / 2);
  for (std::size_t i = 0; i < yuv.size(); ++i)
    yuv[i] = static_cast<std::uint8_t>((i * 4111 + i / 7) % 256);
  const auto nv12 = Image::wrap(MemoryType::Cpu, yuv.data(), ImageFormat::Nv12, {96, 60}, DataType::Uint8, 104);
  const auto nv21 = Image::wrap(MemoryType::Cpu, yuv.data(), ImageFormat::Nv21, {96, 60}, DataType::Uint8, 104);
  const auto i420 = Image::wrap(MemoryType::Cpu, yuv.data(), ImageFormat::Yu12, {96, 60}, DataType::Uint8, 104);
  const auto yv12 = Image::wrap(MemoryType::Cpu, yuv.data(), ImageFormat::Yv12, {96, 60}, DataType::Uint8, 104);
  ASSERT_TRUE(rgb && nv12 && nv21 && i420 && yv12);
  std::size_t checked = 0;
  std::size_t exact = 0;
  for (const auto* source : hrt::Array<const Image*, 6>{&src.image, &*rgb, &*nv12, &*nv21, &*i420, &*yv12}) {
    for (const auto format : {ImageFormat::PlanarRgb, ImageFormat::PlanarBgr, ImageFormat::InterRgb}) {
      for (const auto type : {DataType::Float32, DataType::Uint8}) {
        for (const auto resize : {ResizeType::LetterBox, ResizeType::Normal, ResizeType::KeepRatio}) {
          for (const auto mode : {InterpolationMode::Linear, InterpolationMode::Nearest, InterpolationMode::Cubic}) {
            for (const auto normalize : {NormalizeType::Full, NormalizeType::Roi, NormalizeType::None}) {
              // Downscaling and upscaling, from the whole source and from a crop.
              for (const auto size : {Size{40, 32}, Size{160, 128}}) {
                for (const auto crop : {Rect{}, Rect{9, 5, 50, 41}}) {
                  if (type == DataType::Uint8 && normalize != NormalizeType::None)
                    continue;
                  SCOPED_TRACE(testing::Message()
                               << "format " << static_cast<int>(format) << " type " << static_cast<int>(type)
                               << " resize " << static_cast<int>(resize) << " mode " << static_cast<int>(mode)
                               << " normalize " << static_cast<int>(normalize) << " size " << size.width << " crop "
                               << crop.width << " source " << static_cast<int>(source->format()));
                  ImagePreprocessorParam param;
                  param.resize_type = resize;
                  param.interpolation_mode = mode;
                  param.normalize_type = normalize;
                  param.dst_image_format = format;
                  param.mean = {3, 6, 9};
                  param.std = {2, 4, 8};
                  param.pad_value = {114.4F, 20, 250};
                  Image expected(MemoryType::Cpu, format, type, size);
                  Image device(MemoryType::Cuda, format, type, size);
                  Image actual(MemoryType::Cpu, format, type, size);
                  ASSERT_TRUE(cpu->process(expected, *source, crop, param));
                  ASSERT_TRUE(cuda->process(device, *source, crop, param, stream.get()));
                  ASSERT_TRUE(Buffer::copy(*actual.buffer(), *device.buffer(), CopyPolicy::DirectCopy, stream.get()));
                  stream->synchronize();
                  for (int c = 0; c < 3; ++c) {
                    // One uint8 step of rounding in the resize, scaled by normalization.
                    const auto step =
                        normalize == NormalizeType::None ? 1.0F : 1.0F / param.std[static_cast<std::size_t>(c)];
                    for (int y = 0; y < size.height; ++y) {
                      for (int x = 0; x < size.width; ++x) {
                        const auto diff = std::abs(value_at(actual, c, x, y) - value_at(expected, c, x, y));
                        ASSERT_LE(diff, step + 1.0e-4F)
                            << "c " << c << " x " << x << " y " << y << " cpu " << value_at(expected, c, x, y)
                            << " cuda " << value_at(actual, c, x, y);
                        ++checked;
                        exact += diff <= 1.0e-4F ? 1 : 0;
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  }
  // The kernel follows the rounding of OpenCV's vectorized fixed-point paths, which differs slightly in its scalar row
  // tails and between OpenCV builds (99.87% identical with Ubuntu's OpenCV 4.6, 98.7% with the Windows build and IPP).
  EXPECT_GT(static_cast<double>(exact), 0.98 * static_cast<double>(checked)) << exact << " of " << checked;
}

// A batch on the RGA runs as one job and must match single calls; a crop scaled beyond 8 times sends the batch through
// the steps, with that resize on the CPU.
TEST(ImagePreprocessorTest, RgaBatchMatchesSingleCalls) {
  using namespace hrt::core;
  using namespace hrt::preprocess;
  auto batched = ImagePreprocessor::create(ImagePreprocessorType::Rga);
  auto single = ImagePreprocessor::create(ImagePreprocessorType::Rga);
  if (!batched || !single)
    GTEST_SKIP() << "RGA preprocessing unavailable";
  hrt::Vector<HostImage> sources;
  for (int i = 0; i < 5; ++i) {
    auto src = uniform_bgr(320 + 48 * i, 180 + 30 * i, {0, 0, 0});
    for (std::size_t k = 0; k < src.pixels.size(); ++k)
      src.pixels[k] = static_cast<std::uint8_t>((k / 3 % 640) * 200 / 640 + static_cast<std::size_t>(i) * 10);
    sources.push_back(std::move(src));
  }
  hrt::Vector<Image> srcs;
  for (const auto& source : sources)
    srcs.push_back(source.image);
  ImagePreprocessorParam param;
  param.resize_type = ResizeType::LetterBox;
  param.dst_image_format = ImageFormat::InterRgb;
  param.pad_value = {114, 20, 250};
  for (const bool tiny : {false, true}) {
    for (const auto memory : {MemoryType::DmaBuffer, MemoryType::Cpu}) {
      SCOPED_TRACE(testing::Message() << "tiny " << tiny << " memory " << static_cast<int>(memory));
      const hrt::Vector<Rect> rects{{}, {}, {16, 8, 120, 90}, {}, tiny ? Rect{40, 40, 8, 6} : Rect{}};
      hrt::Vector<Image> outputs;
      hrt::Vector<Image> expected;
      for (std::size_t i = 0; i < srcs.size(); ++i) {
        outputs.emplace_back(memory, ImageFormat::InterRgb, DataType::Uint8, Size{320, 256});
        expected.emplace_back(memory, ImageFormat::InterRgb, DataType::Uint8, Size{320, 256});
      }
      const auto transforms = batched->process(outputs, srcs, rects, param);
      ASSERT_TRUE(transforms);
      for (std::size_t i = 0; i < srcs.size(); ++i) {
        SCOPED_TRACE(i);
        const auto transform = single->process(expected[i], srcs[i], rects[i], param);
        ASSERT_TRUE(transform);
        EXPECT_EQ((*transforms)[i].dst_roi, transform->dst_roi);
        const auto* got = static_cast<const std::uint8_t*>(outputs[i].memory()->cpu());
        const auto* want = static_cast<const std::uint8_t*>(expected[i].memory()->cpu());
        EXPECT_EQ(std::memcmp(got, want, 320 * 256 * 3), 0);
        // Padding takes the default color in input (RGB) order.
        EXPECT_EQ(got[0], 114);
        EXPECT_EQ(got[1], 20);
        EXPECT_EQ(got[2], 250);
      }
    }
  }
}

TEST(ImagePreprocessorTest, RgaMatchesCpuForAlignedAndUnalignedRowStrides) {
  using namespace hrt::core;
  using namespace hrt::preprocess;
  auto rga = ImagePreprocessor::create(ImagePreprocessorType::Rga);
  if (!rga)
    GTEST_SKIP() << "RGA preprocessing unavailable";
  auto cpu = ImagePreprocessor::create(ImagePreprocessorType::Cpu);
  // Host images are staged into dma-bufs, whose rows RGA can address at any image width.
  for (const int width : {800, 810}) {
    // Smooth gradients: RGA and OpenCV sample differently, which only matters at sharp edges.
    auto src = uniform_bgr(width, 1080, {0, 0, 0});
    for (int y = 0; y < 1080; ++y) {
      for (int x = 0; x < width; ++x) {
        auto* px = src.pixels.data() +
                   (static_cast<std::size_t>(y) * static_cast<std::size_t>(width) + static_cast<std::size_t>(x)) * 3;
        px[0] = static_cast<std::uint8_t>(y * 200 / 1080);
        px[1] = static_cast<std::uint8_t>(x * 200 / width);
        px[2] = static_cast<std::uint8_t>(250 - y * 200 / 1080);
      }
    }
    ImagePreprocessorParam param;
    param.resize_type = ResizeType::LetterBox;
    param.dst_image_format = ImageFormat::InterRgb;
    param.pad_value = {114, 114, 114};
    Image expected(MemoryType::Cpu, ImageFormat::InterRgb, DataType::Uint8, {256, 256});
    Image actual(MemoryType::DmaBuffer, ImageFormat::InterRgb, DataType::Uint8, {256, 256});
    ASSERT_TRUE(actual.valid());
    const auto reference = cpu->process(expected, src.image, {}, param);
    const auto result = rga->process(actual, src.image, {}, param);
    ASSERT_TRUE(reference);
    ASSERT_TRUE(result) << "width " << width;
    EXPECT_EQ(result->dst_roi, reference->dst_roi);
    const auto* want = static_cast<const std::uint8_t*>(expected.memory()->cpu());
    const auto* got = static_cast<const std::uint8_t*>(actual.memory()->cpu());
    for (std::size_t i = 0; i < 256 * 256 * 3; ++i)
      ASSERT_NEAR(got[i], want[i], 2) << "width " << width << " byte " << i;
  }
}

TEST(ImagePreprocessorTest, RgaMatchesCpuForCroppedSources) {
  using namespace hrt::core;
  using namespace hrt::preprocess;
  auto rga = ImagePreprocessor::create(ImagePreprocessorType::Rga);
  if (!rga)
    GTEST_SKIP() << "RGA preprocessing unavailable";
  auto cpu = ImagePreprocessor::create(ImagePreprocessorType::Cpu);
  constexpr int kWidth = 1270;
  constexpr int kHeight = 717;
  constexpr std::size_t kPitch = static_cast<std::size_t>(kWidth) * 3;
  auto host = uniform_bgr(kWidth, kHeight, {0, 0, 0});
  for (int y = 0; y < kHeight; ++y) {
    for (int x = 0; x < kWidth; ++x) {
      auto* px = host.pixels.data() + static_cast<std::size_t>(y) * kPitch + static_cast<std::size_t>(x) * 3;
      px[0] = static_cast<std::uint8_t>(x * 200 / kWidth);
      px[1] = static_cast<std::uint8_t>(y * 200 / kHeight);
      px[2] = static_cast<std::uint8_t>(30 + (x + y) * 200 / (kWidth + kHeight));
    }
  }
  // The same pixels in a dma-buf (RGA reads the crop in place), and in one with packed, unaligned rows (RGA
  // cannot address them, so resize falls back to the CPU).
  Image device(MemoryType::DmaBuffer, ImageFormat::InterBgr, DataType::Uint8, {kWidth, kHeight});
  ASSERT_TRUE(Buffer::copy(*device.buffer(), *host.image.buffer(), CopyPolicy::AutoDstStride));
  Image packed(MemoryType::DmaBuffer, ImageFormat::InterBgr, DataType::Uint8, {kWidth, kHeight},
               {kPitch * static_cast<std::size_t>(kHeight), kPitch, 3});
  ASSERT_TRUE(packed.valid());
  ASSERT_TRUE(Buffer::copy(*packed.buffer(), *host.image.buffer(), CopyPolicy::DirectCopy));
  // A caller's frame wrapped by fd, as from a decoder: RGA reads it without staging.
  const auto fd = device.memory()->mutable_device();
  auto frame = Image::wrap(MemoryType::DmaBuffer, reinterpret_cast<void*>(fd), ImageFormat::InterBgr, {kWidth, kHeight},
                           DataType::Uint8, device.stride()[1]);
  ASSERT_TRUE(frame);
  const hrt::Array<const Image*, 4> sources{&host.image, &device, &packed, &*frame};
  // Interior, offset 1 (RGA shifts it to 0), right and bottom edges, a 7x9 box upscaled past RGA3's 8x,
  // a box thinner than the input aspect (and below RGA3's 128px minimum), and the whole image.
  const Rect crops[] = {{301, 157, 333, 219}, {1, 1, 200, 160},   {1001, 517, 269, 200},
                        {640, 300, 7, 9},     {100, 40, 50, 600}, {0, 0, kWidth, kHeight}};
  for (std::size_t s = 0; s < sources.size(); ++s) {
    const auto* source = sources[s];
    for (const auto& crop : crops) {
      for (const auto resize :
           {ResizeType::Normal, ResizeType::LetterBox, ResizeType::PadOutside, ResizeType::TextLine}) {
        for (const auto format : {ImageFormat::InterRgb, ImageFormat::PlanarRgb}) {
          SCOPED_TRACE(testing::Message() << "source " << s << " crop " << crop.x << ',' << crop.y << ' ' << crop.width
                                          << 'x' << crop.height << " resize " << static_cast<int>(resize) << " format "
                                          << static_cast<int>(format));
          ImagePreprocessorParam param;
          param.resize_type = resize;
          param.dst_image_format = format;
          param.pad_value = {114, 114, 114};
          param.pad_scale = 1.2F;
          const auto type = format == ImageFormat::InterRgb ? DataType::Uint8 : DataType::Float32;
          Image expected(MemoryType::Cpu, format, type, {256, 200});
          Image actual(MemoryType::DmaBuffer, format, type, {256, 200});
          const auto reference = cpu->process(expected, host.image, crop, param);
          const auto result = rga->process(actual, *source, crop, param);
          ASSERT_TRUE(reference);
          ASSERT_TRUE(result);
          EXPECT_EQ(result->dst_roi, reference->dst_roi);
          const auto row = [](const Image& image, int y) -> const std::byte* {
            return static_cast<const std::byte*>(image.memory()->cpu()) +
                   static_cast<std::size_t>(y) * image.stride()[image.stride().size() - 2];
          };
          float worst = 0.0F;
          for (int c = 0; c < 3; ++c) {
            for (int y = 0; y < 200; ++y) {
              for (int x = 0; x < 256; ++x) {
                float want = 0.0F;
                float got = 0.0F;
                if (type == DataType::Uint8) {
                  const auto offset = static_cast<std::size_t>(x * 3 + c);
                  want = static_cast<float>(reinterpret_cast<const std::uint8_t*>(row(expected, y))[offset]);
                  got = static_cast<float>(reinterpret_cast<const std::uint8_t*>(row(actual, y))[offset]);
                } else {
                  want = planar_at(expected, c, x, y);
                  got = planar_at(actual, c, x, y);
                }
                worst = std::max(worst, std::abs(got - want));
              }
            }
          }
          // RGA and OpenCV bilinear sampling differ by a level or two on these gradients.
          EXPECT_LE(worst, 3.0F);
        }
      }
    }
  }
}

TEST(ImagePreprocessorTest, RgaConvertsYuvInputs) {
  using namespace hrt::core;
  using namespace hrt::preprocess;
  auto rga = ImagePreprocessor::create(ImagePreprocessorType::Rga);
  if (!rga)
    GTEST_SKIP() << "RGA preprocessing unavailable";
  auto cpu = ImagePreprocessor::create(ImagePreprocessorType::Cpu);
  const Size size{256, 256};
  for (const auto format : {ImageFormat::Nv12, ImageFormat::Nv21}) {
    hrt::Vector<std::uint8_t> yuv(static_cast<std::size_t>(size.width * size.height * 3 / 2), 128);
    for (int y = 0; y < size.height; ++y) {
      for (int x = 0; x < size.width; ++x)
        yuv[static_cast<std::size_t>(y * size.width + x)] = static_cast<std::uint8_t>(40 + (x + y) * 160 / 512);
    }
    auto src = Image::wrap(MemoryType::Cpu, yuv.data(), format, size);
    ASSERT_TRUE(src);
    ImagePreprocessorParam param;
    param.dst_image_format = ImageFormat::InterRgb;
    Image expected(MemoryType::Cpu, ImageFormat::InterRgb, DataType::Uint8, size);
    Image actual(MemoryType::DmaBuffer, ImageFormat::InterRgb, DataType::Uint8, size);
    ASSERT_TRUE(cpu->process(expected, *src, {}, param));
    ASSERT_TRUE(rga->process(actual, *src, {}, param));
    const auto* want = static_cast<const std::uint8_t*>(expected.memory()->cpu());
    const auto* got = static_cast<const std::uint8_t*>(actual.memory()->cpu());
    for (std::size_t i = 0; i < static_cast<std::size_t>(size.width * size.height * 3); ++i)
      ASSERT_NEAR(got[i], want[i], 3) << "format " << static_cast<int>(format) << " byte " << i;
  }
}

TEST(ImagePreprocessorTest, ConvertsNv12Input) {
  // Mid-gray NV12: Y = U = V = 128.
  hrt::Vector<std::uint8_t> nv12(4 * 4 * 3 / 2, 128);
  auto src = hrt::core::Image::wrap(hrt::core::MemoryType::Cpu, nv12.data(), hrt::core::ImageFormat::Nv12, {4, 4});
  ASSERT_TRUE(src);
  hrt::core::Image dst(hrt::core::MemoryType::Cpu, hrt::core::ImageFormat::PlanarRgb, hrt::core::DataType::Float32,
                       {4, 4});
  auto preprocessor = hrt::preprocess::ImagePreprocessor::create(hrt::preprocess::ImagePreprocessorType::Cpu);
  const hrt::preprocess::ImagePreprocessorParam param;

  ASSERT_TRUE(preprocessor->process(dst, *src, {}, param));
  EXPECT_NEAR(planar_at(dst, 0, 1, 1), 128.0F, 2.0F);
  EXPECT_NEAR(planar_at(dst, 2, 3, 3), 128.0F, 2.0F);
}

// DVPP only runs the fused crop, resize and border step, on uint8 images whose rows VPC can address.
TEST(ImagePreprocessorTest, DvppMatchesCpuForCropsAndResizes) {
  using namespace hrt::core;
  using namespace hrt::preprocess;
  auto context = Context::create(DeviceType::Ascend);
  if (context == nullptr)
    GTEST_SKIP() << "Ascend device unavailable";
  context->set_current();
  auto dvpp = ImagePreprocessor::create(ImagePreprocessorType::Dvpp);
  if (!dvpp)
    GTEST_SKIP() << "DVPP unavailable";
  auto cpu = ImagePreprocessor::create(ImagePreprocessorType::Cpu);
  auto stream = context->create_stream();
  constexpr int kWidth = 64;
  constexpr int kHeight = 48;
  auto src = uniform_bgr(kWidth, kHeight, {0, 0, 0});
  for (std::size_t i = 0; i < src.pixels.size(); ++i)
    src.pixels[i] = static_cast<std::uint8_t>((i * 37) % 251);
  Image device(MemoryType::Dvpp, ImageFormat::InterBgr, DataType::Uint8, {kWidth, kHeight});
  ASSERT_TRUE(device.valid());
  ASSERT_TRUE(Buffer::copy(*device.buffer(), *src.image.buffer(), CopyPolicy::AutoDstStride, stream.get()));
  stream->synchronize();
  Image probe(MemoryType::Dvpp, ImageFormat::InterRgb, DataType::Uint8, {32, 24});
  ASSERT_TRUE(probe.valid());
  if (!dvpp->supports(ImageOperation::Fused, probe, device))
    GTEST_SKIP() << "VPC cannot run on this device";

  // 1:1 crops: VPC copies the pixels, so every byte must equal the CPU result. Scaled cases only
  // check that the geometry and channel order agree, as VPC resamples differently from OpenCV.
  for (const auto size : {Size{kWidth, kHeight}, Size{32, 24}}) {
    for (const auto crop : {Rect{}, Rect{8, 6, 32, 24}, Rect{0, 0, 16, 48}}) {
      SCOPED_TRACE(testing::Message() << "size " << size.width << 'x' << size.height << " crop " << crop.x << ','
                                      << crop.y << ' ' << crop.width << 'x' << crop.height);
      ImagePreprocessorParam param;
      param.dst_image_format = ImageFormat::InterRgb;
      param.normalize_type = NormalizeType::None;
      param.pad_value = {114, 114, 114};
      Image expected(MemoryType::Cpu, ImageFormat::InterRgb, DataType::Uint8, size);
      Image actual(MemoryType::Cpu, ImageFormat::InterRgb, DataType::Uint8, size);
      const auto reference = cpu->process(expected, src.image, crop, param);
      const auto result = dvpp->process(actual, device, crop, param, stream.get());
      ASSERT_TRUE(reference);
      ASSERT_TRUE(result);
      stream->synchronize();
      EXPECT_EQ(result->src_roi, reference->src_roi);
      EXPECT_EQ(result->dst_roi, reference->dst_roi);
      const auto* want = static_cast<const std::uint8_t*>(expected.memory()->cpu());
      const auto* got = static_cast<const std::uint8_t*>(actual.memory()->cpu());
      ASSERT_NE(want, nullptr);
      ASSERT_NE(got, nullptr);
      const auto scaled =
          result->dst_roi.width != result->src_roi.width || result->dst_roi.height != result->src_roi.height;
      double error = 0;
      for (int y = 0; y < size.height; ++y) {
        for (int x = 0; x < size.width * 3; ++x) {
          const auto a = want[static_cast<std::size_t>(y) * expected.stride()[1] + static_cast<std::size_t>(x)];
          const auto b = got[static_cast<std::size_t>(y) * actual.stride()[1] + static_cast<std::size_t>(x)];
          if (!scaled) {
            ASSERT_EQ(a, b);
          }
          error += std::abs(static_cast<double>(a) - static_cast<double>(b));
        }
      }
      error /= static_cast<double>(size.width) * size.height * 3;
      EXPECT_LT(error, 24.0);
    }
  }
}

#ifdef __APPLE__
TEST(ImagePreprocessorTest, MetalSamplesOddIntegerCropsAtPixelCenters) {
  using namespace hrt::core;
  using namespace hrt::preprocess;
  auto metal = ImagePreprocessor::create(ImagePreprocessorType::Metal);
  if (!metal) {
    GTEST_SKIP() << "Metal GPU unavailable";
  }
  auto src = uniform_bgr(32, 20, {}, 112);
  cv::Mat frame(20, 32, CV_8UC3, src.pixels.data(), 112);
  cv::RNG(61).fill(frame, cv::RNG::UNIFORM, 0, 256);
  Image dst(MemoryType::Cpu, ImageFormat::PlanarRgb, DataType::Float32, {5, 3}, {288, 96, 32});
  const ImagePreprocessorParam param;
  for (const auto step : {Size{3, 3}, Size{5, 3}, Size{1, 5}, Size{3, 1}}) {
    const Rect crop{3, 1, 5 * step.width, 3 * step.height};
    ASSERT_TRUE(metal->process(dst, src.image, crop, param));
    for (int y = 0; y < 3; ++y) {
      for (int x = 0; x < 5; ++x) {
        const int sx = crop.x + (x * step.width) + (step.width / 2);
        const int sy = crop.y + (y * step.height) + (step.height / 2);
        for (int c = 0; c < 3; ++c) {
          EXPECT_EQ(planar_at(dst, c, x, y), value_at(src.image, 2 - c, sx, sy));
        }
      }
    }
  }
}

TEST(ImagePreprocessorTest, MetalReadsUpdatedPixelsAfterResizingSharedStorage) {
  using namespace hrt::core;
  using namespace hrt::preprocess;
  auto metal = ImagePreprocessor::create(ImagePreprocessorType::Metal);
  if (!metal) {
    GTEST_SKIP() << "Metal GPU unavailable";
  }
  const Size size{128, 64};
  Image storage(MemoryType::Cpu, ImageFormat::InterBgr, DataType::Uint8, size);
  const Image view(storage.memory()->ref(), storage.format(), storage.data_type(), size);
  Image dst(MemoryType::Cpu, ImageFormat::InterRgb, DataType::Uint8, size);
  ImagePreprocessorParam param;
  param.dst_image_format = dst.format();
  auto cpu = ImagePreprocessor::create(ImagePreprocessorType::Cpu);
  Image expected(MemoryType::Cpu, dst.format(), dst.data_type(), size);
  cv::RNG random(73);
  for (const auto current : {size, size, Size{512, 256}, size, Size{256, 128}}) {
    ASSERT_TRUE(storage.reshape(current));
    ASSERT_TRUE(storage.memory()->shrink_to_fit());
    ASSERT_TRUE(dst.reshape(current));
    ASSERT_TRUE(dst.memory()->shrink_to_fit());
    cv::Mat pixels(size.height, size.width, CV_8UC3, storage.memory()->mutable_cpu());
    random.fill(pixels, cv::RNG::UNIFORM, 0, 256);
    ASSERT_TRUE(cpu->process(expected, view, {}, param));
    ASSERT_TRUE(dst.reshape(size));
    ASSERT_TRUE(metal->process(dst, view, {}, param));
    EXPECT_EQ(std::memcmp(expected.memory()->cpu(), dst.memory()->cpu(), expected.buffer()->bytes()), 0);
  }
}

TEST(ImagePreprocessorTest, MetalSharesInputAcrossConcurrentCrops) {
  using namespace hrt::core;
  using namespace hrt::preprocess;
  auto first = ImagePreprocessor::create(ImagePreprocessorType::Metal);
  auto second = ImagePreprocessor::create(ImagePreprocessorType::Metal);
  if (!first || !second) {
    GTEST_SKIP() << "Metal GPU unavailable";
  }
  auto src = uniform_bgr(320, 240, {}, 1024);
  cv::Mat frame(240, 320, CV_8UC3, src.pixels.data(), 1024);
  cv::RNG(29).fill(frame, cv::RNG::UNIFORM, 0, 256);
  const auto run = [&](ImagePreprocessor& processor, int start) -> bool {
    const Size size{60, 32};
    Image dst(MemoryType::Cpu, ImageFormat::InterBgr, DataType::Uint8, size);
    ImagePreprocessorParam param;
    param.dst_image_format = dst.format();
    for (int i = 0; i < 24; ++i) {
      const Rect crop{3 + i, (start + (i * 64)) % 192, size.width, size.height};
      if (!processor.process(dst, src.image, crop, param)) {
        return false;
      }
      const auto* output = static_cast<const std::byte*>(dst.memory()->cpu());
      const auto row = dst.stride().at(1);
      for (int y = 0; y < size.height; ++y) {
        const auto* input = frame.ptr(crop.y + y, crop.x);
        if (std::memcmp(input, output + (row * static_cast<std::size_t>(y)), row) != 0) {
          return false;
        }
      }
    }
    return true;
  };
  auto worker = std::async(std::launch::async, [&]() -> bool { return run(*first, 1); });
  EXPECT_TRUE(run(*second, 97));
  EXPECT_TRUE(worker.get());
}

TEST(ImagePreprocessorTest, MetalConvertsGrayInputs) {
  using namespace hrt::core;
  using namespace hrt::preprocess;
  auto metal = ImagePreprocessor::create(ImagePreprocessorType::Metal);
  if (!metal)
    GTEST_SKIP() << "Metal GPU unavailable";
  auto cpu = ImagePreprocessor::create(ImagePreprocessorType::Cpu);
  const Size src_size{64, 48};
  hrt::Vector<std::uint8_t> pixels(static_cast<std::size_t>(src_size.width * src_size.height));
  for (int y = 0; y < src_size.height; ++y) {
    for (int x = 0; x < src_size.width; ++x)
      pixels[static_cast<std::size_t>(y * src_size.width + x)] = static_cast<std::uint8_t>((x * 3 + y * 5) % 256);
  }
  auto src = Image::wrap(MemoryType::Cpu, pixels.data(), ImageFormat::Gray, src_size);
  ASSERT_TRUE(src);
  ImagePreprocessorParam param;
  param.resize_type = ResizeType::LetterBox;
  param.std = {255, 255, 255};
  param.pad_value = {114, 114, 114};
  Image expected(MemoryType::Cpu, ImageFormat::PlanarRgb, DataType::Float32, {32, 32});
  Image actual(MemoryType::Cpu, ImageFormat::PlanarRgb, DataType::Float32, {32, 32});
  ASSERT_TRUE(metal->supports(ImageOperation::Fused, actual, *src));
  ASSERT_TRUE(cpu->process(expected, *src, {}, param));
  ASSERT_TRUE(metal->process(actual, *src, {}, param));
  const auto* want = static_cast<const float*>(expected.memory()->cpu());
  const auto* got = static_cast<const float*>(actual.memory()->cpu());
  for (std::size_t i = 0; i < 3 * 32 * 32; ++i)
    EXPECT_NEAR(got[i], want[i], 2.0F / 255.0F) << "index " << i;
}

TEST(ImagePreprocessorTest, MetalBatchMatchesSingleCalls) {
  using namespace hrt::core;
  using namespace hrt::preprocess;
  auto batch = ImagePreprocessor::create(ImagePreprocessorType::Metal);
  auto single = ImagePreprocessor::create(ImagePreprocessorType::Metal);
  if (!batch || !single)
    GTEST_SKIP() << "Metal GPU unavailable";
  hrt::Vector<hrt::Vector<std::uint8_t>> data(8);
  hrt::Vector<Image> sources, actual, expected;
  hrt::Vector<Rect> rects;
  for (std::size_t i = 0; i < data.size(); ++i) {
    const Size size{40 + static_cast<int>(i) * 2, 30 + static_cast<int>(i) * 2};
    const auto format = i % 3 == 0 ? ImageFormat::InterBgr : i % 3 == 1 ? ImageFormat::Nv12 : ImageFormat::Nv21;
    data[i].resize(static_cast<std::size_t>(size.width * size.height * 3));
    for (std::size_t j = 0; j < data[i].size(); ++j)
      data[i][j] = static_cast<std::uint8_t>((j * 17 + i * 31) % 256);
    auto src = Image::wrap(MemoryType::Cpu, data[i].data(), format, size);
    ASSERT_TRUE(src);
    sources.push_back(*src);
    rects.push_back({1, 1, size.width - 2, size.height - 2});
    actual.emplace_back(MemoryType::Cpu, ImageFormat::PlanarRgb, DataType::Float32, Size{32, 24});
    expected.emplace_back(MemoryType::Cpu, ImageFormat::PlanarRgb, DataType::Float32, Size{32, 24});
  }
  ImagePreprocessorParam param;
  param.resize_type = ResizeType::LetterBox;
  param.std = {255, 255, 255};
  for (const auto count : {8U, 4U, 1U, 8U}) {
    for (const auto interpolation : {InterpolationMode::Nearest, InterpolationMode::Linear, InterpolationMode::Cubic}) {
      param.interpolation_mode = interpolation;
      const auto transforms = batch->process(std::span{actual}.first(count), std::span{sources}.first(count),
                                             std::span{rects}.first(count), param);
      ASSERT_TRUE(transforms);
      for (std::size_t i = 0; i < count; ++i) {
        const auto transform = single->process(expected[i], sources[i], rects[i], param);
        ASSERT_TRUE(transform);
        EXPECT_EQ((*transforms)[i].src_roi, transform->src_roi);
        EXPECT_EQ((*transforms)[i].dst_roi, transform->dst_roi);
        EXPECT_EQ(std::memcmp(actual[i].memory()->cpu(), expected[i].memory()->cpu(), actual[i].buffer()->bytes()), 0);
      }
    }
  }
}

TEST(ImagePreprocessorTest, MetalConvertsYuvInputs) {
  using namespace hrt::core;
  using namespace hrt::preprocess;
  auto metal = ImagePreprocessor::create(ImagePreprocessorType::Metal);
  if (!metal)
    GTEST_SKIP() << "Metal GPU unavailable";
  // BT.601 limited-range black, white, red and blue, one chroma sample per 2x2 block.
  const hrt::Array<std::uint8_t, 16> luma{16, 16, 235, 235, 16, 16, 235, 235, 81, 81, 41, 41, 81, 81, 41, 41};
  const hrt::Array<std::uint8_t, 8> chroma{128, 128, 128, 128, 90, 240, 240, 110};
  const hrt::Array<hrt::Array<int, 3>, 4> rgb{{{0, 0, 0}, {255, 255, 255}, {255, 0, 0}, {0, 0, 255}}};
  for (const auto source_format : {ImageFormat::Nv12, ImageFormat::Nv21}) {
    hrt::Array<std::uint8_t, 24> bytes{};
    std::copy(luma.begin(), luma.end(), bytes.begin());
    for (std::size_t i = 0; i < chroma.size(); i += 2) {
      bytes[16 + i] = chroma[i + (source_format == ImageFormat::Nv21 ? 1 : 0)];
      bytes[17 + i] = chroma[i + (source_format == ImageFormat::Nv21 ? 0 : 1)];
    }
    auto source = Image::wrap(MemoryType::Cpu, bytes.data(), source_format, {4, 4});
    ASSERT_TRUE(source);
    for (const auto format :
         {ImageFormat::PlanarRgb, ImageFormat::PlanarBgr, ImageFormat::InterRgb, ImageFormat::InterBgr}) {
      Image actual(MemoryType::Cpu, format, DataType::Float32, {4, 4});
      ImagePreprocessorParam param;
      param.dst_image_format = format;
      param.normalize_type = NormalizeType::None;
      param.interpolation_mode = InterpolationMode::Nearest;
      ASSERT_TRUE(metal->supports(ImageOperation::Fused, actual, *source));
      ASSERT_TRUE(metal->process(actual, *source, {}, param));
      const bool bgr = format == ImageFormat::PlanarBgr || format == ImageFormat::InterBgr;
      for (int y = 0; y < 4; ++y)
        for (int x = 0; x < 4; ++x)
          for (int c = 0; c < 3; ++c) {
            const auto block = static_cast<std::size_t>((y / 2) * 2 + x / 2);
            const auto channel = static_cast<std::size_t>(bgr ? 2 - c : c);
            EXPECT_NEAR(value_at(actual, c, x, y), rgb[block][channel], 2.0F);
          }
    }
  }
  auto cpu = ImagePreprocessor::create(ImagePreprocessorType::Cpu);
  for (const auto format : {ImageFormat::Nv12, ImageFormat::Nv21}) {
    hrt::Array<std::uint8_t, 96> pixels{};
    for (std::size_t i = 0; i < 64; ++i)
      pixels[i] = static_cast<std::uint8_t>(16 + (i * 31) % 220);
    for (std::size_t i = 64; i < pixels.size(); ++i)
      pixels[i] = static_cast<std::uint8_t>(64 + (i * 17) % 128);
    auto source = Image::wrap(MemoryType::Cpu, pixels.data(), format, {8, 8});
    ASSERT_TRUE(source);
    for (const auto type : {DataType::Float32, DataType::Uint8}) {
      for (const auto interpolation :
           {InterpolationMode::Nearest, InterpolationMode::Linear, InterpolationMode::Cubic}) {
        Image expected(MemoryType::Cpu, ImageFormat::PlanarRgb, type, {7, 7});
        Image actual(MemoryType::Cpu, ImageFormat::PlanarRgb, type, {7, 7});
        ImagePreprocessorParam param;
        param.interpolation_mode = interpolation;
        param.normalize_type = NormalizeType::None;
        ASSERT_TRUE(metal->supports(ImageOperation::Fused, actual, *source));
        ASSERT_TRUE(cpu->process(expected, *source, {1, 1, 6, 6}, param));
        ASSERT_TRUE(metal->process(actual, *source, {1, 1, 6, 6}, param));
        for (int c = 0; c < 3; ++c)
          for (int y = 0; y < 7; ++y)
            for (int x = 0; x < 7; ++x) {
              if (type == DataType::Float32)
                EXPECT_NEAR(planar_at(actual, c, x, y), planar_at(expected, c, x, y), 1.01F);
              else {
                const auto index = static_cast<std::size_t>(c * 49 + y * 7 + x);
                const auto* a = static_cast<const std::uint8_t*>(actual.memory()->cpu());
                const auto* e = static_cast<const std::uint8_t*>(expected.memory()->cpu());
                EXPECT_LE(std::abs(int(a[index]) - int(e[index])), 1);
              }
            }
      }
    }
  }
}

TEST(ImagePreprocessorTest, MetalMatchesCpuAcrossGeometryStridesAndFrameChanges) {
  using namespace hrt::core;
  using namespace hrt::preprocess;
  auto metal = ImagePreprocessor::create(ImagePreprocessorType::Metal);
  if (!metal)
    GTEST_SKIP() << "Metal GPU unavailable";
  auto cpu = ImagePreprocessor::create(ImagePreprocessorType::Cpu);
  auto invalid_source = uniform_bgr(8, 8, {10, 20, 30});
  Image invalid_target(MemoryType::Cpu, ImageFormat::PlanarRgb, DataType::Float32, {8, 8});
  EXPECT_FALSE(metal->process(invalid_target, invalid_source.image, {-1, 0, 8, 8}, ImagePreprocessorParam{}));
  Image padded_pixels(MemoryType::Cpu, ImageFormat::InterRgb, DataType::Float32, {8, 8}, {1024, 128, 16});
  ASSERT_TRUE(padded_pixels.valid());
  EXPECT_FALSE(metal->supports(ImageOperation::Fused, padded_pixels, invalid_source.image));
  for (const auto size : {Size{13, 7}, Size{31, 17}, Size{9, 15}, Size{13, 7}}) {
    const auto pitch = static_cast<std::size_t>(size.width * 3 + 16);
    auto src = uniform_bgr(size.width, size.height, {0, 0, 0}, pitch);
    for (int y = 0; y < size.height; ++y)
      for (int x = 0; x < size.width; ++x)
        for (int c = 0; c < 3; ++c)
          src.pixels[static_cast<std::size_t>(y) * pitch + static_cast<std::size_t>(x * 3 + c)] =
              static_cast<std::uint8_t>((x * 17 + y * 13 + c * 31) % 256);
    const auto source_format = size.height == 15 ? ImageFormat::InterRgb : ImageFormat::InterBgr;
    auto source = Image::wrap(MemoryType::Cpu, src.pixels.data(), source_format, size, DataType::Uint8, pitch);
    ASSERT_TRUE(source);
    const int side = size.width == 31 ? 16 : 8;
    for (const auto format :
         {ImageFormat::PlanarRgb, ImageFormat::PlanarBgr, ImageFormat::InterRgb, ImageFormat::InterBgr}) {
      const auto planar = format == ImageFormat::PlanarRgb || format == ImageFormat::PlanarBgr;
      const auto row = static_cast<std::size_t>(side * (planar ? 1 : 3) + 4) * sizeof(float);
      const auto plane = row * static_cast<std::size_t>(side);
      const Stride stride = planar ? Stride{plane * 3, plane, row} : Stride{plane, row, 3 * sizeof(float)};
      Image expected(MemoryType::Cpu, format, DataType::Float32, {side, side});
      Image actual(MemoryType::Cpu, format, DataType::Float32, {side, side}, stride);
      for (const auto resize : {ResizeType::Normal, ResizeType::LetterBox, ResizeType::KeepRatio,
                                ResizeType::CenterCrop, ResizeType::PadOutside, ResizeType::TextLine}) {
        for (const auto interpolation :
             {InterpolationMode::Linear, InterpolationMode::Nearest, InterpolationMode::Cubic}) {
          for (const auto normalization : {NormalizeType::Full, NormalizeType::Roi, NormalizeType::None}) {
            ImagePreprocessorParam param;
            param.dst_image_format = format;
            param.resize_type = resize;
            param.resize_short_size = side;
            param.interpolation_mode = interpolation;
            param.normalize_type = normalization;
            param.mean = {1, 2, 3};
            param.std = {255, 127, 63};
            param.pad_value = {11, 22, 33};
            ASSERT_TRUE(metal->supports(ImageOperation::Fused, actual, *source));
            const Rect crop{1, 1, size.width - 2, size.height - 2};
            const auto reference = cpu->process(expected, *source, crop, param);
            const auto result = metal->process(actual, *source, crop, param);
            ASSERT_TRUE(reference);
            ASSERT_TRUE(result);
            EXPECT_EQ(result->src_roi, reference->src_roi);
            EXPECT_EQ(result->dst_roi, reference->dst_roi);
            for (int c = 0; c < 3; ++c)
              for (int y = 0; y < side; ++y)
                for (int x = 0; x < side; ++x) {
                  const auto& roi = reference->dst_roi;
                  const bool inside = x >= roi.x && x < roi.x + roi.width && y >= roi.y && y < roi.y + roi.height;
                  const bool normalized =
                      normalization == NormalizeType::Full || (normalization == NormalizeType::Roi && inside);
                  const auto tolerance = interpolation != InterpolationMode::Nearest
                                             ? 1.01F / (normalized ? param.std[static_cast<std::size_t>(c)] : 1.0F)
                                             : 1.0e-6F;
                  EXPECT_NEAR(value_at(actual, c, x, y), value_at(expected, c, x, y), tolerance);
                }
          }
        }
      }
    }
  }
}
#endif

TEST(ImagePreprocessorTest, CreatesByDevice) {
  EXPECT_EQ(hrt::preprocess::ImagePreprocessor::create(hrt::preprocess::ImagePreprocessorType::Cpu)->type(),
            hrt::preprocess::ImagePreprocessorType::Cpu);
  // Host target memory picks the CPU.
  auto preprocessor = hrt::preprocess::ImagePreprocessor::create(hrt::preprocess::ImagePreprocessorType::Auto,
                                                                 hrt::core::MemoryType::Cpu);
  ASSERT_NE(preprocessor, nullptr);
  EXPECT_EQ(preprocessor->type(), hrt::preprocess::ImagePreprocessorType::Cpu);
  // Auto picks the device of the target memory when this build has it.
  const auto dvpp = hrt::preprocess::ImagePreprocessor::create(hrt::preprocess::ImagePreprocessorType::Dvpp);
  const auto for_dvpp = hrt::preprocess::ImagePreprocessor::create(hrt::preprocess::ImagePreprocessorType::Auto,
                                                                   hrt::core::MemoryType::Dvpp);
  ASSERT_NE(for_dvpp, nullptr);
  EXPECT_EQ(for_dvpp->type(), dvpp != nullptr ? hrt::preprocess::ImagePreprocessorType::Dvpp
                                              : hrt::preprocess::ImagePreprocessorType::Cpu);
}

TEST(ImagePreprocessorTest, ParsesDevice) {
  EXPECT_EQ(kitzoo::json::Json::parse(R"({"device":"metal"})").get<hrt::preprocess::ImagePreprocessorParam>().device,
            hrt::preprocess::ImagePreprocessorType::Metal);
  auto param = kitzoo::json::Json::parse(R"({"device": "cuda"})").get<hrt::preprocess::ImagePreprocessorParam>();
  EXPECT_EQ(param.device, hrt::preprocess::ImagePreprocessorType::Cuda);
  EXPECT_EQ(kitzoo::json::Json::parse(R"({"device": "auto"})").get<hrt::preprocess::ImagePreprocessorParam>().device,
            hrt::preprocess::ImagePreprocessorType::Auto);
}

} // namespace
