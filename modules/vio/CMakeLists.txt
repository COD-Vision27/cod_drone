find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)

add_library(tidesense_receiver STATIC src/tidesense_receiver.cpp)
target_include_directories(tidesense_receiver PUBLIC include)
target_link_libraries(tidesense_receiver PUBLIC core::core)
ament_target_dependencies(tidesense_receiver PUBLIC rclcpp geometry_msgs std_msgs)

add_executable(read_tidesense test/read_tidesense.cpp)
target_link_libraries(read_tidesense PRIVATE tidesense_receiver)
