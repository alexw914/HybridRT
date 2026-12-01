// -----------------------------------------------------------------------------
// HybridRT | C++20 Model Inference Framework
// File: tests/engine/rknn_engine_test.cpp
// Description: Tests RKNN engine creation, device type and invalid-input guards.
// -----------------------------------------------------------------------------

#include <hrt/engine/engine.hpp>

#include <gtest/gtest.h>

namespace {

TEST(RknnEngineTest, RejectsEmptyModelAndInvalidConfig) {
  auto engine = hrt::engine::Engine::create(hrt::engine::EngineType::Rknn);
  ASSERT_NE(engine, nullptr);
  EXPECT_EQ(hrt::engine::device_type_of(hrt::engine::EngineType::Rknn), hrt::core::DeviceType::Cpu);

  hrt::hrtc::EngineParam param;
  param.engine_type = "rknn";
  EXPECT_FALSE(engine->initialize(param));

  param.config = R"({"unknown_option": true})";
  EXPECT_FALSE(engine->initialize(param));

  param.config = R"({"core_mask": "invalid_core"})";
  EXPECT_FALSE(engine->initialize(param));
}

} // namespace
