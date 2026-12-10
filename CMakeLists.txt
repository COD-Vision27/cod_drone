cmake_minimum_required(VERSION 3.16)

project(airplan LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Third-party dependency (vendored) — added exactly once, shared by all modules
add_subdirectory(third_party/spdlog)

# Project libs
add_subdirectory(libs/codlog)
add_subdirectory(libs/core)
add_subdirectory(libs/yaml_convert)


# Project modules
add_subdirectory(modules/state_estimator)
add_subdirectory(modules/perception)
add_subdirectory(modules/planning/test)
add_subdirectory(modules/runtime)
add_subdirectory(modules/replay)
add_subdirectory(modules/serial)

option(AIRPLAN_ENABLE_TIDESENSE "Build the TideSense ROS 2 receiver" OFF)
if(AIRPLAN_ENABLE_TIDESENSE)
    add_subdirectory(modules/vio)
endif()
