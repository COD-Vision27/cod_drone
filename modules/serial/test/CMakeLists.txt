
add_executable(serial_test serial_test.cpp)

target_link_libraries(serial_test PRIVATE serial yaml_convert::yaml_convert)
