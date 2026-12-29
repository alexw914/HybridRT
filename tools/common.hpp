// -----------------------------------------------------------------------------
// HybridRT | C++20 Model Inference Framework
// File: tools/common.hpp
// Description: Shared CLI helpers for command-line tools.
// -----------------------------------------------------------------------------

#ifndef HRT_TOOLS_COMMON_HPP
#define HRT_TOOLS_COMMON_HPP

#include <hrt/engine/engine.hpp>
#include <hrt/hrtc/hrtc.hpp>

#include <kitzoo/json/reader.hpp>
#include <kitzoo/log/logger.hpp>
#include <kitzoo/os/filesys.hpp>
#include <kitzoo/time/time.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <optional>
#include <string_view>

namespace hrt::tools {

using OrderedJson = nlohmann::ordered_json;

inline auto elapsed_ms(const kitzoo::time::Stopwatch& watch) -> double {
  return watch.elapsed_as<std::chrono::duration<double, std::milli>>().count();
}

// 4 decimals keep JSON outputs diffable; floats would otherwise print as 0.9100000262.
inline auto round4(float value) -> double {
  return std::round(static_cast<double>(value) * 1e4) / 1e4;
}

inline auto load_package(const std::filesystem::path& path) -> std::optional<hrtc::Package> {
  return path.extension() == ".json" ? hrtc::load_json(path) : hrtc::load(path);
}

inline auto matches_engine(const hrtc::AlgoParam& algo, std::string_view expected) -> bool {
  return expected.empty() || engine::engine_type_from(algo.engine.engine_type) == engine::engine_type_from(expected);
}

inline auto find_algo(const hrtc::Package& package, const std::filesystem::path& model, std::string_view name,
                      std::string_view expected_engine = {}) -> const hrtc::AlgoParam* {
  const auto* algo = package.find(name);
  if (algo == nullptr) {
    KZ_LOG_ERROR("no algo {} in {}", name, model.string());
    return nullptr;
  }
  if (!matches_engine(*algo, expected_engine)) {
    KZ_LOG_ERROR("algo {} has no {} engine", algo->name, expected_engine);
    return nullptr;
  }
  return algo;
}

inline auto make_image_entry(const std::filesystem::path& path) -> OrderedJson {
  return {{"file", path.filename().string()},
          {"width", 0},
          {"height", 0},
          {"error", nullptr},
          {"results", OrderedJson::array()}};
}

template <typename Predicate>
auto list_sorted_files(const std::filesystem::path& dir, Predicate&& keep)
    -> std::optional<Vector<std::filesystem::path>> {
  std::error_code ec;
  auto paths = kitzoo::os::list_directory(dir, ec);
  if (ec || !kitzoo::os::is_dir(dir)) {
    KZ_LOG_ERROR("{} is not a directory", dir.string());
    return std::nullopt;
  }
  std::erase_if(paths, [&](const auto& path) -> bool { return !kitzoo::os::is_regular(path) || !keep(path); });
  std::ranges::sort(paths);
  return paths;
}

inline auto default_output_path(const std::filesystem::path& input, std::string_view suffix) -> std::filesystem::path {
  std::error_code ec;
  auto dir = std::filesystem::absolute(input, ec).lexically_normal();
  if (!dir.has_filename())
    dir = dir.parent_path();
  return dir.parent_path() / (dir.filename().string() + String(suffix));
}

inline auto write_json(const std::filesystem::path& path, const OrderedJson& output) -> bool {
  std::error_code ec;
  kitzoo::os::write_file(path, output.dump(2, ' ', false, OrderedJson::error_handler_t::replace) + "\n", ec);
  if (ec) {
    KZ_LOG_ERROR("cannot write {}: {}", path.string(), ec.message());
    return false;
  }
  return true;
}

} // namespace hrt::tools

#endif // HRT_TOOLS_COMMON_HPP
