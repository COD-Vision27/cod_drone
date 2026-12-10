find_package(Eigen3 3.3 REQUIRED NO_MODULE)

add_library(core INTERFACE)
add_library(core::core ALIAS core)

target_include_directories(core INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(core INTERFACE Eigen3::Eigen)

add_executable(drone_status_test EXCLUDE_FROM_ALL test/drone_status_test.cpp)
target_link_libraries(drone_status_test PRIVATE core::core)

find_package(Threads REQUIRED)
add_executable(perception_samples_test EXCLUDE_FROM_ALL test/perception_samples_test.cpp)
target_link_libraries(perception_samples_test PRIVATE core::core Threads::Threads)

add_executable(data_source_test EXCLUDE_FROM_ALL test/data_source_test.cpp)
target_link_libraries(data_source_test PRIVATE core::core)
