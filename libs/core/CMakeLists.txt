add_library(core INTERFACE)
add_library(core::core ALIAS core)

target_include_directories(core INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/include)
