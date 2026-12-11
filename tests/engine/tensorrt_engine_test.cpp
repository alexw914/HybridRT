// -----------------------------------------------------------------------------
// HybridRT | C++20 Model Inference Framework
// File: tests/engine/tensorrt_engine_test.cpp
// Description: Tests TensorRT configuration, pinned host memory and engine cloning.
// -----------------------------------------------------------------------------

#include <hrt/core/context.hpp>
#include <hrt/core/memory.hpp>
#include <hrt/engine/engine.hpp>

#include <kitzoo/log/logger.hpp>

#include <NvInfer.h>
#include <algorithm>
#include <barrier>
#include <cuda_runtime_api.h>
#include <gtest/gtest.h>
#include <thread>

namespace {

class TestLogger : public nvinfer1::ILogger {
public:
  void log(Severity severity, const char* message) noexcept override {
    if (severity <= Severity::kERROR)
      KZ_LOG_ERROR("tensorrt test: {}", message);
  }
};

auto is_pinned(const void* host) -> bool {
  cudaPointerAttributes attributes{};
  return cudaPointerGetAttributes(&attributes, host) == cudaSuccess && attributes.type == cudaMemoryTypeHost;
}

TEST(TensorrtEngineTest, CreatesPinnedHostMemory) {
  auto context = hrt::core::Context::create(hrt::core::DeviceType::Cuda);
  if (context == nullptr)
    GTEST_SKIP() << "CUDA device is unavailable";
  context->set_current();
  auto engine = hrt::engine::Engine::create(hrt::engine::EngineType::TensorRt);
  ASSERT_NE(engine, nullptr);

  auto memory = engine->create_host_memory();
  ASSERT_NE(memory, nullptr);
  EXPECT_EQ(memory->memory_type(), hrt::core::MemoryType::Cpu);
  ASSERT_TRUE(memory->resize({4, 1024}));
  auto* host = static_cast<std::uint8_t*>(memory->mutable_cpu());
  ASSERT_NE(host, nullptr);
  EXPECT_TRUE(is_pinned(host));
  EXPECT_EQ(memory->ref()->cpu(), host);

  // Shrinking the shape keeps the allocation until shrink_to_fit.
  ASSERT_TRUE(memory->resize({2, 1024}));
  EXPECT_EQ(memory->cpu(), host);
  ASSERT_TRUE(memory->shrink_to_fit());
  EXPECT_TRUE(is_pinned(memory->cpu()));

  std::fill_n(static_cast<std::uint8_t*>(memory->mutable_cpu()), memory->bytes(), std::uint8_t{7});
  auto device = hrt::core::Memory::create(hrt::core::MemoryType::Cuda, memory->shape());
  auto back = engine->create_host_memory();
  ASSERT_NE(device, nullptr);
  ASSERT_TRUE(back->resize(memory->shape()));
  ASSERT_TRUE(hrt::core::Memory::copy(*device, *memory, hrt::core::CopyPolicy::DirectCopy));
  ASSERT_TRUE(hrt::core::Memory::copy(*back, *device, hrt::core::CopyPolicy::DirectCopy));
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  const auto* copied = static_cast<const std::uint8_t*>(back->cpu());
  EXPECT_TRUE(std::all_of(copied, copied + back->bytes(), [](std::uint8_t value) -> bool { return value == 7; }));
}

TEST(TensorrtEngineTest, RejectsInvalidConfigAndEmptyPlan) {
  auto engine = hrt::engine::Engine::create(hrt::engine::EngineType::TensorRt);
  ASSERT_NE(engine, nullptr);
  EXPECT_EQ(hrt::engine::device_type_of(hrt::engine::EngineType::TensorRt), hrt::core::DeviceType::Cuda);

  hrt::hrtc::EngineParam param;
  param.engine_type = "trt";
  EXPECT_FALSE(engine->initialize(param));

  param.config = R"({"unknown_option": true})";
  EXPECT_FALSE(engine->initialize(param));
}

TEST(TensorrtEngineTest, ClonesShareWeightsWithIndependentBindings) {
  using namespace hrt::core;
  auto context = Context::create(DeviceType::Cuda);
  if (context == nullptr)
    GTEST_SKIP() << "CUDA device is unavailable";
  context->set_current();

  TestLogger logger;
  hrt::UniquePtr<nvinfer1::IBuilder> builder(nvinfer1::createInferBuilder(logger));
  ASSERT_NE(builder, nullptr);
#if NV_TENSORRT_MAJOR < 10
  constexpr auto kNetworkFlags =
      1U << static_cast<unsigned int>(nvinfer1::NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
#else
  constexpr auto kNetworkFlags = 0U;
#endif
  hrt::UniquePtr<nvinfer1::INetworkDefinition> network(builder->createNetworkV2(kNetworkFlags));
  hrt::UniquePtr<nvinfer1::IBuilderConfig> config(builder->createBuilderConfig());
  ASSERT_NE(network, nullptr);
  ASSERT_NE(config, nullptr);
  auto* input = network->addInput("input", nvinfer1::DataType::kFLOAT, nvinfer1::Dims4{1, 1, 2, 2});
  ASSERT_NE(input, nullptr);
  constexpr float kScale = 2.0F, kShift = 3.0F;
  auto* scale = network->addScale(*input, nvinfer1::ScaleMode::kUNIFORM, {nvinfer1::DataType::kFLOAT, &kShift, 1},
                                  {nvinfer1::DataType::kFLOAT, &kScale, 1}, {});
  ASSERT_NE(scale, nullptr);
  auto* output = scale->getOutput(0);
  output->setName("output");
  network->markOutput(*output);
  hrt::UniquePtr<nvinfer1::IHostMemory> plan(builder->buildSerializedNetwork(*network, *config));
  ASSERT_NE(plan, nullptr);

  auto original = hrt::engine::Engine::create(hrt::engine::EngineType::TensorRt);
  ASSERT_NE(original, nullptr);
  EXPECT_EQ(original->clone(), nullptr);
  const auto* bytes = static_cast<const std::uint8_t*>(plan->data());
  ASSERT_TRUE(original->initialize({.engine_type = "trt",
                                    .config = {},
                                    .proto = {},
                                    .data = std::make_shared<const hrt::hrtc::Bytes>(bytes, bytes + plan->size())}));
  auto first = original->clone(), second = original->clone();
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);
  original.reset();

  const auto first_stream = context->create_stream(), second_stream = context->create_stream();
  ASSERT_NE(first_stream, nullptr);
  ASSERT_NE(second_stream, nullptr);
  auto first_input = std::make_shared<Buffer>(first->create_host_memory(), first->input_protos().front());
  auto first_output = std::make_shared<Buffer>(first->create_host_memory(), first->output_protos().front());
  auto second_input = std::make_shared<Buffer>(second->create_host_memory(), second->input_protos().front());
  auto second_output = std::make_shared<Buffer>(second->create_host_memory(), second->output_protos().front());
  ASSERT_TRUE(first->set_inputs({first_input}));
  ASSERT_TRUE(first->set_outputs({first_output}));
  ASSERT_TRUE(second->set_inputs({second_input}));
  ASSERT_TRUE(second->set_outputs({second_output}));

  std::barrier start(2);
  bool first_ok = true, second_ok = true;
  auto run = [&](hrt::engine::Engine& engine, Stream& stream, Buffer& in, Buffer& out, float offset, bool& ok) {
    context->set_current();
    for (int i = 0; i < 100; ++i) {
      const float value = offset + static_cast<float>(i);
      std::fill_n(static_cast<float*>(in.memory()->mutable_cpu()), 4, value);
      start.arrive_and_wait();
      if (!engine.inference(&stream)) {
        ok = false;
      } else {
        const auto* values = static_cast<const float*>(out.memory()->cpu());
        if (!std::all_of(values, values + 4, [value](float result) { return result == value * 2.0F + 3.0F; }))
          ok = false;
      }
    }
  };
  std::thread first_thread(run, std::ref(*first), std::ref(*first_stream), std::ref(*first_input),
                           std::ref(*first_output), 1.0F, std::ref(first_ok));
  std::thread second_thread(run, std::ref(*second), std::ref(*second_stream), std::ref(*second_input),
                            std::ref(*second_output), 1000.0F, std::ref(second_ok));
  first_thread.join();
  second_thread.join();
  EXPECT_TRUE(first_ok);
  EXPECT_TRUE(second_ok);
  first.reset();
  std::fill_n(static_cast<float*>(second_input->memory()->mutable_cpu()), 4, 4.0F);
  ASSERT_TRUE(second->inference(second_stream.get()));
  const auto* second_values = static_cast<const float*>(second_output->memory()->cpu());
  EXPECT_TRUE(std::all_of(second_values, second_values + 4, [](float value) { return value == 11.0F; }));
}

} // namespace
