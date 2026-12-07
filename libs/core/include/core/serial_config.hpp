#pragma once
#include <string>

namespace airplan::core::config {

  struct SerialConfig {
      std::string device;
      int baud_rate;
  };

}  // namespace airplan::core::config
