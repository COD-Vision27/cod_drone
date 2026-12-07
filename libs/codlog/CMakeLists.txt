add_library(codlog STATIC src/codlog.cpp)
add_library(codlog::codlog ALIAS codlog)
target_include_directories(codlog PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(codlog PRIVATE spdlog::spdlog)