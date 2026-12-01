// -----------------------------------------------------------------------------
// HybridRT | C++20 Model Inference Framework
// File: tests/core/image_test.cpp
// Description: Tests host and CUDA image layout, wrapping and shared ownership.
// -----------------------------------------------------------------------------

#include <hrt/core/context.hpp>
#include <hrt/core/image.hpp>

#ifdef HRT_USE_CUDA
#include <cuda_runtime_api.h>
#endif
#include <gtest/gtest.h>

namespace {

using hrt::core::DataType;
using hrt::core::Image;
using hrt::core::ImageFormat;
using hrt::core::MemoryType;
using hrt::core::Size;

TEST(ImageTest, AllocatesAndReshapesHostLayouts) {
  Image bgr(MemoryType::Cpu, ImageFormat::InterBgr, DataType::Uint8, Size{16, 8});
  ASSERT_TRUE(bgr.valid());
  EXPECT_EQ(bgr.size(), (Size{16, 8}));
  EXPECT_EQ(bgr.buffer()->shape(), (hrt::core::Shape{8, 16, 3}));
  EXPECT_EQ(bgr.memory()->bytes(), 16U * 8U * 3U);

  ASSERT_TRUE(bgr.reshape(Size{32, 12}));
  EXPECT_EQ(bgr.size(), (Size{32, 12}));
  EXPECT_EQ(bgr.memory()->bytes(), 32U * 12U * 3U);

  Image planar(MemoryType::Cpu, ImageFormat::PlanarRgb, DataType::Float32, Size{10, 6});
  ASSERT_TRUE(planar.valid());
  EXPECT_EQ(planar.buffer()->shape(), (hrt::core::Shape{3, 6, 10}));
  EXPECT_EQ(planar.memory()->bytes(), 3U * 6U * 10U * sizeof(float));

  Image gray(MemoryType::Cpu, ImageFormat::Gray, DataType::Uint8, Size{12, 5});
  ASSERT_TRUE(gray.valid());
  EXPECT_EQ(gray.buffer()->shape(), (hrt::core::Shape{1, 5, 12}));
  EXPECT_EQ(gray.memory()->bytes(), 12U * 5U);

  Image nv12(MemoryType::Cpu, ImageFormat::Nv12, DataType::Uint8, Size{16, 8});
  ASSERT_TRUE(nv12.valid());
  EXPECT_EQ(nv12.size(), (Size{16, 8}));
  EXPECT_EQ(nv12.buffer()->shape(), (hrt::core::Shape{12, 16, 1}));
  EXPECT_EQ(nv12.memory()->bytes(), 16U * 8U * 3U / 2U);
}

TEST(ImageTest, WrapsExternalHostMemoryWithStridesAndRejectsInvalidViews) {
  constexpr int kWidth = 8, kHeight = 4;
  constexpr std::size_t kPitch = 32; // Padded beyond 8 * 3 = 24 bytes.
  hrt::Vector<std::uint8_t> pixels(kHeight * kPitch, 42);
  auto wrapped = Image::wrap(MemoryType::Cpu, pixels.data(), ImageFormat::InterBgr, Size{kWidth, kHeight},
                             DataType::Uint8, kPitch);
  ASSERT_TRUE(wrapped);
  EXPECT_EQ(wrapped->memory()->cpu(), pixels.data());
  EXPECT_EQ(wrapped->stride()[1], kPitch);

  // Shared ownership keeps underlying CPU storage alive when the original is destroyed.
  auto owned = std::make_unique<Image>(MemoryType::Cpu, ImageFormat::Gray, DataType::Uint8, Size{8, 8});
  ASSERT_TRUE(owned->valid());
  const auto* ptr = owned->memory()->cpu();
  Image alias = *owned;
  owned.reset();
  EXPECT_EQ(alias.memory()->cpu(), ptr);

  EXPECT_FALSE(Image::wrap(MemoryType::Cpu, nullptr, ImageFormat::InterBgr, Size{8, 4}));
  EXPECT_FALSE(Image::wrap(MemoryType::Cpu, pixels.data(), ImageFormat::Unknown, Size{8, 4}));
  EXPECT_FALSE(
      Image::wrap(MemoryType::Cpu, pixels.data(), ImageFormat::InterBgr, Size{kWidth, kHeight}, DataType::Uint8, 16));
}

#ifdef HRT_USE_CUDA
TEST(ImageTest, ReleasesCudaImageStorageWithSharedOwnership) {
  auto context = hrt::core::Context::create(hrt::core::DeviceType::Cuda);
  if (context == nullptr)
    GTEST_SKIP() << "CUDA device is unavailable";
  context->set_current();

  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::size_t free_before = 0;
  std::size_t total = 0;
  ASSERT_EQ(cudaMemGetInfo(&free_before, &total), cudaSuccess);
  constexpr std::size_t kImageBytes = 16U * 1024U * 1024U;
  {
    auto image = std::make_unique<hrt::core::Image>(hrt::core::MemoryType::Cuda, hrt::core::ImageFormat::Gray,
                                                    hrt::core::DataType::Uint8, hrt::core::Size{4096, 4096});
    ASSERT_TRUE(image->valid());
    auto alias = std::make_unique<hrt::core::Image>(*image);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::size_t free_with_image = 0;
    ASSERT_EQ(cudaMemGetInfo(&free_with_image, &total), cudaSuccess);
    EXPECT_LE(free_before - free_with_image, kImageBytes + 1024U * 1024U);

    image.reset();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::size_t free_with_alias = 0;
    ASSERT_EQ(cudaMemGetInfo(&free_with_alias, &total), cudaSuccess);
    EXPECT_NEAR(static_cast<double>(free_with_image), static_cast<double>(free_with_alias), 1024.0 * 1024.0);
    alias.reset();
  }
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::size_t free_after = 0;
  ASSERT_EQ(cudaMemGetInfo(&free_after, &total), cudaSuccess);
  EXPECT_NEAR(static_cast<double>(free_before), static_cast<double>(free_after), 1024.0 * 1024.0);

  for (int i = 0; i < 16; ++i) {
    {
      hrt::core::Image image(hrt::core::MemoryType::Cuda, hrt::core::ImageFormat::Gray, hrt::core::DataType::Uint8,
                             {4096, 4096});
      ASSERT_TRUE(image.valid());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::size_t free_now = 0;
    ASSERT_EQ(cudaMemGetInfo(&free_now, &total), cudaSuccess);
    EXPECT_NEAR(static_cast<double>(free_before), static_cast<double>(free_now), 1024.0 * 1024.0) << "iteration " << i;
  }

  void* external_device = nullptr;
  ASSERT_EQ(cudaMalloc(&external_device, 1024U * 1024U), cudaSuccess);
  {
    auto view = hrt::core::Image::wrap(hrt::core::MemoryType::Cuda, external_device, hrt::core::ImageFormat::Gray,
                                       {1024, 1024});
    ASSERT_TRUE(view);
  }
  EXPECT_EQ(cudaMemset(external_device, 0, 1024U * 1024U), cudaSuccess);
  EXPECT_EQ(cudaFree(external_device), cudaSuccess);
}
#endif

} // namespace
