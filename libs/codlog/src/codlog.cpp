#include "spdlog/spdlog.h"

namespace airplan::codlog{

  void info(std::string_view message) {
      spdlog::info("{}", message);   // "{}" 占位，避免 message 被当成 format string
  }

  void warn(std::string_view message) {
      spdlog::warn("{}", message);
  }

  void error(std::string_view message) {
      spdlog::error("{}", message);
  }



}