
add_executable(serial_test serial_test.cpp)

target_link_libraries(serial_test PRIVATE serial yaml_convert::yaml_convert)

add_executable(mavlink_fc_source_unit_test mavlink_fc_source_unit_test.cpp)

target_link_libraries(mavlink_fc_source_unit_test PRIVATE serial::serial)
