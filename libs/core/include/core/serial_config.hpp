#pragma once
#include <string>

namespace airplan::core{

  struct SerialConfig {
      std::string device;
      int baud_rate;
  };

}  // namespace airplan::core
