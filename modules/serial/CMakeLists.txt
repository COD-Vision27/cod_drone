
# ---------------------------------------------------------------------------
# MAVLink
#
# Generate the header-only MAVLink library at build time from the XML
# definitions in ../../third_party/mavlink (MAVLink 2.0). The C++11 generator ...
# plain C headers, so both <mavlink/common/mavlink.h> and
# <mavlink/common/common.hpp> are available.
#
# Override the dialect on the command line, e.g. for ArduPilot:
#   cmake -Bbuild -DMAVLINK_DIALECT=ardupilotmega
# ---------------------------------------------------------------------------
set(MAVLINK_REPO "${CMAKE_SOURCE_DIR}/third_party/mavlink"
    CACHE PATH "Path to the mavlink repository")
set(MAVLINK_DIALECT "ardupilotmega"
    CACHE STRING "MAVLink dialect to generate (ardupilotmega, common, ...)")
set(MAVLINK_WIRE_PROTOCOL "2.0"
    CACHE STRING "MAVLink wire protocol version")

set(MAVLINK_GEN_ROOT "${CMAKE_CURRENT_BINARY_DIR}/mavlink_generated")
set(MAVLINK_GEN_HEADER
    "${MAVLINK_GEN_ROOT}/mavlink/${MAVLINK_DIALECT}/mavlink.h")

find_package(Python3 COMPONENTS Interpreter REQUIRED)

# The dialect XML includes other XMLs (minimal -> standard -> common), so
# regenerate whenever any definition changes.
file(GLOB MAVLINK_XML_DEPS CONFIGURE_DEPENDS
     "${MAVLINK_REPO}/message_definitions/v1.0/*.xml")

add_custom_command(
    OUTPUT "${MAVLINK_GEN_HEADER}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${MAVLINK_GEN_ROOT}"
    COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${MAVLINK_REPO}"
            "${Python3_EXECUTABLE}" -m pymavlink.tools.mavgen
            --lang=C++11
            --wire-protocol=${MAVLINK_WIRE_PROTOCOL}
            --output=${MAVLINK_GEN_ROOT}/mavlink
            "${MAVLINK_REPO}/message_definitions/v1.0/${MAVLINK_DIALECT}.xml"
    WORKING_DIRECTORY "${MAVLINK_REPO}"
    DEPENDS ${MAVLINK_XML_DEPS}
    COMMENT "Generating MAVLink ${MAVLINK_WIRE_PROTOCOL} headers (${MAVLINK_DIALECT})"
    VERBATIM
)

add_custom_target(generate_mavlink_headers DEPENDS "${MAVLINK_GEN_HEADER}")

add_library(mavlink INTERFACE)
add_dependencies(mavlink generate_mavlink_headers)
target_include_directories(mavlink SYSTEM INTERFACE "${MAVLINK_GEN_ROOT}")
add_library(MAVLink::mavlink ALIAS mavlink)




# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------
find_package(Threads REQUIRED)

add_library(serial STATIC src/serial.cpp src/mavlink_parser.cpp src/mavlink_fc_source.cpp)
add_library(serial::serial ALIAS serial)
target_include_directories(serial PUBLIC include)
target_link_libraries(serial PUBLIC MAVLink::mavlink
                             core::core
                             PRIVATE codlog::codlog Threads::Threads)

# ---------------------------------------------------------------------------
# TEST
# ---------------------------------------------------------------------------
add_subdirectory(test ${CMAKE_CURRENT_SOURCE_DIR}/test/build)

add_executable(mavlink_fc_source_test EXCLUDE_FROM_ALL test/mavlink_fc_source_test.cpp)
target_link_libraries(mavlink_fc_source_test PRIVATE serial::serial
                                                     yaml_convert::yaml_convert
                                                     state_estimator::state_estimator)

