find_package(yaml-cpp REQUIRED)

add_library(yaml_convert INTERFACE)
add_library(yaml_convert::yaml_convert ALIAS yaml_convert)

target_include_directories(yaml_convert INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(yaml_convert INTERFACE core::core)

if(TARGET yaml-cpp::yaml-cpp)
    target_link_libraries(yaml_convert INTERFACE yaml-cpp::yaml-cpp)
else()
    target_link_libraries(yaml_convert INTERFACE yaml-cpp)
endif()

add_executable(frame_test EXCLUDE_FROM_ALL test/frame_test.cpp)
target_link_libraries(frame_test PRIVATE yaml_convert::yaml_convert)
