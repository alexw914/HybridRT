// -----------------------------------------------------------------------------
// HybridRT | C++20 Model Inference Framework
// File: tests/postprocess/rotated_test.cpp
// Description: Tests rotated-box decoding, end-to-end OBB rows and rotated
//              NMS.
// -----------------------------------------------------------------------------

#include <hrt/model/image_model.hpp>
#include <hrt/postprocess/postprocessor_factory.hpp>

#include <gtest/gtest.h>
#include <numbers>

#include "fake_engine.hpp"
#include "include/postprocess/nms.hpp"

#ifdef HRT_ORT_MODEL_TEST
#include <opencv2/imgcodecs.hpp>

#include "../engine/template_config.hpp"
#endif

namespace {

using hrt::core::DataType;
using hrt::test::proto;

TEST(RotatedTest, InfersYoloV8StridesAndRegMax) {
  hrt::test::FakeEngine engine({proto(DataType::Float32, {1, 3, 16, 16})}, {proto(DataType::Float32, {1, 10, 2, 2})});
  auto config =
      kitzoo::json::Json::parse(R"({"class_num": 1, "confidence_threshold": [0.5], "iou_threshold": [0.45]})");
  EXPECT_NE(hrt::postprocess::create_postprocessor<hrt::postprocess::RotatedResultMap>("YoloV8Rotated", config, engine),
            nullptr);
  config["reg_max"] = 2;
  EXPECT_NE(hrt::postprocess::create_postprocessor<hrt::postprocess::RotatedResultMap>("YoloV8Rotated", config, engine),
            nullptr);
  config["reg_max"] = 16;
  EXPECT_EQ(hrt::postprocess::create_postprocessor<hrt::postprocess::RotatedResultMap>("YoloV8Rotated", config, engine),
            nullptr);
}

TEST(RotatedTest, NmsMergesOverlappingBoxes) {
  hrt::postprocess::RotatedResult boxes{
      {{{10, 10}, {10, 4}, 30}, 0.8F, 0, -1},
      {{{10, 10}, {10, 4}, 31}, 0.9F, 0, -1},
      {{{40, 40}, {10, 4}, 0}, 0.7F, 0, -1},
  };
  hrt::postprocess::nms_rotated(boxes, 0.5F);
  ASSERT_EQ(boxes.size(), 2U);
  EXPECT_FLOAT_EQ(boxes[0].score, 0.9F);
  EXPECT_FLOAT_EQ(boxes[1].score, 0.7F);
}

TEST(RotatedTest, NmsUsesAreaRatioForContainedBoxes) {
  const hrt::postprocess::RotatedResult original{
      {{{50, 50}, {100, 100}, 30}, 0.9F, 0, -1},
      {{{50, 50}, {10, 10}, 30}, 0.8F, 0, -1},
  };
  auto boxes = original;
  hrt::postprocess::nms_rotated(boxes, 0.5F);
  EXPECT_EQ(boxes.size(), 2U);
  boxes = original;
  hrt::postprocess::nms_rotated(boxes, 0.005F);
  ASSERT_EQ(boxes.size(), 1U);
  EXPECT_FLOAT_EQ(boxes.front().score, 0.9F);
  boxes = {original.front(), original.front()};
  hrt::postprocess::nms_rotated(boxes, 0.5F);
  EXPECT_EQ(boxes.size(), 1U);
}

TEST(RotatedTest, GeneralDecodesObb) {
  const auto output = proto(DataType::Float32, {1, 7, 1});
  hrt::test::FakeEngine engine({proto(DataType::Float32, {1, 3, 64, 64})}, {output});
  auto config =
      kitzoo::json::Json::parse(R"({"class_num": 2, "confidence_threshold": [0.5], "iou_threshold": [0.45]})");
  auto postprocessor =
      hrt::postprocess::create_postprocessor<hrt::postprocess::RotatedResultMap>("GeneralRotated", config, engine);

  // cx, cy, w, h, class 0 and 1 scores, angle pi / 12.
  const hrt::Vector<float> values{20, 15, 20, 10, 0.1F, 0.9F, std::numbers::pi_v<float> / 12.0F};
  hrt::postprocess::RotatedResultMap result;
  ASSERT_TRUE(postprocessor->process(result, {hrt::test::create_buffer(output, values)}, hrt::test::identity(64, 64)));
  EXPECT_FALSE(result.contains(0));
  ASSERT_EQ(result.at(1).size(), 1U);
  const auto& rect = result.at(1)[0].rect;
  EXPECT_FLOAT_EQ(rect.center.x, 20.0F);
  EXPECT_FLOAT_EQ(rect.center.y, 15.0F);
  EXPECT_FLOAT_EQ(rect.size.width, 20.0F);
  EXPECT_FLOAT_EQ(rect.size.height, 10.0F);
  EXPECT_NEAR(rect.angle, 15.0F, 1e-4F);

  EXPECT_EQ(
      hrt::postprocess::check_postprocess_config("GeneralRotated", kitzoo::json::Json::parse(R"({"unknown_key": 1})"))
          .size(),
      1U);
}

TEST(RotatedTest, YoloV5DecodesAnchoredObbAndValidatesConfig) {
  // One 2x2 stride-8 head, 1 anchor, 2 classes -> 8 channels: x, y, w, h, theta, obj, cls0, cls1.
  const auto output = proto(DataType::Float32, {1, 8, 2, 2});
  hrt::test::FakeEngine engine({proto(DataType::Float32, {1, 3, 16, 16})}, {output});
  const auto config = kitzoo::json::Json::parse(
      R"({"class_num": 2, "anchors": [[10, 4]], "confidence_threshold": [0.5], "iou_threshold": [0.45]})");
  auto postprocessor =
      hrt::postprocess::create_postprocessor<hrt::postprocess::RotatedResultMap>("YoloV5Rotated", config, engine);
  ASSERT_NE(postprocessor, nullptr);

  // Put one high-confidence class-1 box at cell (x=1, y=1) with sigmoid(0)=0.5 ->
  // cx = (0.5*2 - 0.5 + 1) * 8 = 12, cy = 12, w = (0.5*2)^2 * 10 = 10, h = 4, angle = 0.
  hrt::Vector<float> values(8 * 4, -10.0F);
  constexpr std::size_t kCell = 3; // y=1, x=1
  values[0 * 4 + kCell] = 0.0F;    // x
  values[1 * 4 + kCell] = 0.0F;    // y
  values[2 * 4 + kCell] = 0.0F;    // w
  values[3 * 4 + kCell] = 0.0F;    // h
  values[4 * 4 + kCell] = 0.0F;    // theta -> 0 deg
  values[5 * 4 + kCell] = 4.0F;    // objectness
  values[6 * 4 + kCell] = -4.0F;   // class 0
  values[7 * 4 + kCell] = 4.0F;    // class 1
  hrt::postprocess::RotatedResultMap result;
  ASSERT_TRUE(postprocessor->process(result, {hrt::test::create_buffer(output, values)}, hrt::test::identity(16, 16)));
  EXPECT_FALSE(result.contains(0));
  ASSERT_EQ(result.at(1).size(), 1U);
  const auto& rect = result.at(1)[0].rect;
  EXPECT_NEAR(rect.center.x, 12.0F, 1e-4F);
  EXPECT_NEAR(rect.center.y, 12.0F, 1e-4F);
  EXPECT_NEAR(rect.size.width, 10.0F, 1e-4F);
  EXPECT_NEAR(rect.size.height, 4.0F, 1e-4F);
  EXPECT_NEAR(rect.angle, 0.0F, 1e-4F);
  EXPECT_GT(result.at(1)[0].score, 0.95F);

  EXPECT_FALSE(
      hrt::postprocess::check_postprocess_config("YoloV5Rotated", kitzoo::json::Json::parse(R"({"unknown": 1})"))
          .empty());
}

TEST(RotatedTest, Yolo26ReadsDistancesAndRadians) {
  // One 2x2 stride-8 head: distances in cells, theta in radians, one class.
  const auto output = proto(DataType::Float32, {1, 6, 2, 2});
  hrt::test::FakeEngine engine({proto(DataType::Float32, {1, 3, 16, 16})}, {output});
  const auto config =
      kitzoo::json::Json::parse(R"({"class_num": 1, "confidence_threshold": [0.5], "iou_threshold": [0.45]})");
  auto postprocessor =
      hrt::postprocess::create_postprocessor<hrt::postprocess::RotatedResultMap>("Yolo26Rotated", config, engine);
  hrt::Vector<float> values(6 * 4, -10.0F);
  const hrt::Vector<float> cell{0.5F, 0.5F, 0.5F, 0.5F, std::numbers::pi_v<float> / 12.0F, 3.0F};
  for (std::size_t c = 0; c < cell.size(); ++c)
    values[c * 4 + 3] = cell[c];
  hrt::postprocess::RotatedResultMap result;
  ASSERT_TRUE(postprocessor->process(result, {hrt::test::create_buffer(output, values)}, hrt::test::identity(16, 16)));
  ASSERT_EQ(result.at(0).size(), 1U);
  const auto& rect = result.at(0)[0].rect;
  EXPECT_NEAR(rect.center.x, 12.0F, 1e-4F);
  EXPECT_NEAR(rect.center.y, 12.0F, 1e-4F);
  EXPECT_NEAR(rect.size.width, 8.0F, 1e-4F);
  EXPECT_NEAR(rect.angle, 15.0F, 1e-3F);
  // Raw distances can be negative; such a box is dropped before NMS.
  values[3] = values[4 + 3] = -1.0F;
  ASSERT_TRUE(postprocessor->process(result, {hrt::test::create_buffer(output, values)}, hrt::test::identity(16, 16)));
  EXPECT_TRUE(result.empty() || result.at(0).empty());
}

TEST(RotatedTest, RejectsNonuniformSourceMapping) {
  const auto output = proto(DataType::Float32, {1, 6, 1});
  hrt::test::FakeEngine engine({proto(DataType::Float32, {1, 3, 64, 64})}, {output});
  const auto config =
      kitzoo::json::Json::parse(R"({"class_num":1,"confidence_threshold":[0.5],"iou_threshold":[0.45]})");
  auto postprocessor =
      hrt::postprocess::create_postprocessor<hrt::postprocess::RotatedResultMap>("GeneralRotated", config, engine);
  const auto buffer = hrt::test::create_buffer<float>(output, {20, 15, 20, 10, 0.9F, std::numbers::pi_v<float> / 4.0F});
  hrt::postprocess::RotatedResultMap result;
  const hrt::preprocess::ImageTransform stretched{{0, 0, 64, 64}, {0, 0, 128, 64}, {64, 64}};
  EXPECT_FALSE(postprocessor->process(result, {buffer}, stretched));
  EXPECT_TRUE(result.empty());
  const auto no_objects = hrt::test::create_buffer<float>(output, {20, 15, 20, 10, 0.0F, 0.0F});
  EXPECT_FALSE(postprocessor->process(result, {no_objects}, stretched));
  EXPECT_TRUE(result.empty());
  const hrt::preprocess::ImageTransform rounded{{0, 50, 640, 379}, {0, 0, 1280, 759}, {640, 480}};
  EXPECT_TRUE(postprocessor->process(result, {buffer}, rounded));
  EXPECT_FALSE(result.empty());
  // A device preprocessor rounds the letterbox again, as DVPP does to even values.
  const hrt::preprocess::ImageTransform evened{{0, 0, 1024, 602}, {0, 0, 896, 528}, {1024, 1024}};
  EXPECT_TRUE(postprocessor->process(result, {buffer}, evened));
  EXPECT_FALSE(result.empty());
  const hrt::preprocess::ImageTransform uniform{{0, 0, 64, 64}, {10, 20, 128, 128}, {64, 64}};
  ASSERT_TRUE(postprocessor->process(result, {buffer}, uniform));
  ASSERT_EQ(result.at(0).size(), 1U);
  const auto& rect = result.at(0)[0].rect;
  EXPECT_FLOAT_EQ(rect.center.x, 50.0F);
  EXPECT_FLOAT_EQ(rect.center.y, 50.0F);
  EXPECT_FLOAT_EQ(rect.size.width, 40.0F);
  EXPECT_FLOAT_EQ(rect.size.height, 20.0F);
  EXPECT_NEAR(rect.angle, 45.0F, 1e-4F);
}

TEST(RotatedTest, E2EDecodesRowsWithoutNms) {
  const auto output = proto(DataType::Float32, {1, 3, 7});
  hrt::test::FakeEngine engine({proto(DataType::Float32, {1, 3, 64, 64})}, {output});
  const auto config = kitzoo::json::Json::parse(R"({"class_num": 2, "confidence_threshold": [0.5]})");
  auto postprocessor =
      hrt::postprocess::create_postprocessor<hrt::postprocess::RotatedResultMap>("E2ERotated", config, engine);
  const auto angle = std::numbers::pi_v<float> / 12.0F;
  // cx, cy, w, h, score, class, angle: two identical boxes both stay (the
  // export already deduplicated them) and a padding row is skipped.
  const hrt::Vector<float> values{
      20, 15, 20, 10, 0.9F, 1, angle, 20, 15, 20, 10, 0.8F, 1, angle, 0, 0, 0, 0, 0, 0, 0,
  };
  // The 64 x 64 input holds a 128 x 128 source at (10, 20).
  const hrt::preprocess::ImageTransform transform{{0, 0, 64, 64}, {10, 20, 128, 128}, {64, 64}};
  hrt::postprocess::RotatedResultMap result;
  ASSERT_TRUE(postprocessor->process(result, {hrt::test::create_buffer(output, values)}, transform));
  ASSERT_EQ(result.size(), 1U);
  ASSERT_EQ(result.at(1).size(), 2U);
  const auto& box = result.at(1)[0];
  EXPECT_FLOAT_EQ(box.rect.center.x, 50.0F);
  EXPECT_FLOAT_EQ(box.rect.center.y, 50.0F);
  EXPECT_FLOAT_EQ(box.rect.size.width, 40.0F);
  EXPECT_FLOAT_EQ(box.rect.size.height, 20.0F);
  EXPECT_NEAR(box.rect.angle, 15.0F, 1e-4F);
  EXPECT_FLOAT_EQ(box.score, 0.9F);
  EXPECT_EQ(hrt::model::task_type("E2ERotated"), hrt::model::Task::Rotated);
  const hrt::preprocess::ImageTransform stretched{{0, 0, 64, 64}, {0, 0, 128, 64}, {64, 64}};
  EXPECT_FALSE(postprocessor->process(result, {hrt::test::create_buffer(output, values)}, stretched));
  EXPECT_TRUE(result.empty());
  const hrt::Vector<float> empty_rows(values.size(), 0.0F);
  EXPECT_FALSE(postprocessor->process(result, {hrt::test::create_buffer(output, empty_rows)}, stretched));
  EXPECT_TRUE(result.empty());
}

TEST(RotatedTest, E2EAbortsOnInvalidConfigOrOutputs) {
  const auto input = proto(DataType::Float32, {1, 3, 8, 8});
  const auto config = kitzoo::json::Json::parse(R"({"class_num": 15, "confidence_threshold": [0.25]})");
  for (const auto& shape : hrt::Vector<hrt::core::Shape>{{1, 20, 21504}, {1, 300, 6}}) {
    hrt::test::FakeEngine engine({input}, {proto(DataType::Float32, shape)});
    EXPECT_EQ(hrt::postprocess::create_postprocessor<hrt::postprocess::RotatedResultMap>("E2ERotated", config, engine),
              nullptr);
  }
  hrt::test::FakeEngine valid({input}, {proto(DataType::Float32, {1, 300, 7})});
  EXPECT_EQ(hrt::postprocess::create_postprocessor<hrt::postprocess::RotatedResultMap>(
                "E2ERotated", kitzoo::json::Json::parse(R"({"class_num": 15, "iou_threshold": [0.45]})"), valid),
            nullptr);
}

#ifdef HRT_ORT_MODEL_TEST
TEST(RotatedTest, RunsUltralyticsEndToEndExportWhenAvailable) {
  const auto algo = hrt::test::template_algo("yolo26n_e2e_obb");
  auto bgr = cv::imread((hrt::test::source_root() / "assets/test/images/airport.jpg").string());
  if (!std::filesystem::is_regular_file(hrt::test::template_model(algo)) || bgr.empty())
    GTEST_SKIP() << "YOLO26n end-to-end OBB ONNX fixture or airport.jpg is unavailable";
  const auto model = hrt::model::ImageModel<hrt::postprocess::RotatedResultMap>::create(algo);
  const auto image = hrt::core::Image::wrap(hrt::core::MemoryType::Cpu, bgr.data, hrt::core::ImageFormat::InterBgr,
                                            {bgr.cols, bgr.rows}, hrt::core::DataType::Uint8, bgr.step);
  ASSERT_TRUE(image);
  const auto result = model->process_sync(*image);
  ASSERT_TRUE(result);
  std::size_t boxes = 0;
  for (const auto& [cls, items] : *result)
    boxes += items.size();
  // airport.jpg: ten boxes, as Ultralytics reports for the same export.
  EXPECT_EQ(boxes, 10U);
}

TEST(RotatedTest, RunsRawObbHeadsWhenAvailable) {
  const auto algo = hrt::test::template_algo("yolov8n_obb_raw");
  auto bgr = cv::imread((hrt::test::source_root() / "assets/test/images/airport.jpg").string());
  if (!std::filesystem::is_regular_file(hrt::test::template_model(algo)) || bgr.empty())
    GTEST_SKIP() << "YOLOv8n-obb raw-head ONNX fixture or airport.jpg is unavailable";
  const auto model = hrt::model::ImageModel<hrt::postprocess::RotatedResultMap>::create(algo);
  const auto image = hrt::core::Image::wrap(hrt::core::MemoryType::Cpu, bgr.data, hrt::core::ImageFormat::InterBgr,
                                            {bgr.cols, bgr.rows}, hrt::core::DataType::Uint8, bgr.step);
  ASSERT_TRUE(image);
  const auto result = model->process_sync(*image);
  ASSERT_TRUE(result);
  // airport.jpg: eleven planes.
  ASSERT_TRUE(result->contains(0));
  EXPECT_EQ(result->at(0).size(), 11U);
}

TEST(RotatedTest, RunsYolo26RawHeadsWhenAvailable) {
  const auto algo = hrt::test::template_algo("yolo26n_obb_raw");
  auto bgr = cv::imread((hrt::test::source_root() / "assets/test/images/airport.jpg").string());
  if (!std::filesystem::is_regular_file(hrt::test::template_model(algo)) || bgr.empty())
    GTEST_SKIP() << "YOLO26n-obb raw-head ONNX fixture or airport.jpg is unavailable";
  const auto model = hrt::model::ImageModel<hrt::postprocess::RotatedResultMap>::create(algo);
  const auto image = hrt::core::Image::wrap(hrt::core::MemoryType::Cpu, bgr.data, hrt::core::ImageFormat::InterBgr,
                                            {bgr.cols, bgr.rows}, hrt::core::DataType::Uint8, bgr.step);
  ASSERT_TRUE(image);
  const auto result = model->process_sync(*image);
  ASSERT_TRUE(result);
  // airport.jpg: ten planes.
  ASSERT_TRUE(result->contains(0));
  EXPECT_EQ(result->at(0).size(), 10U);
}
#endif

} // namespace
