add_library(runtime_config STATIC src/runtime_config.cpp)
add_library(runtime::config ALIAS runtime_config)
target_include_directories(runtime_config PUBLIC include)
target_link_libraries(runtime_config PUBLIC core::core PRIVATE yaml_convert::yaml_convert)

find_package(Threads REQUIRED)

add_library(sample_router STATIC src/sample_router.cpp src/sample_ingress.cpp)
add_library(runtime::sample_router ALIAS sample_router)
target_link_libraries(sample_router PUBLIC runtime::config PRIVATE Threads::Threads)

add_executable(sample_routing_test EXCLUDE_FROM_ALL test/runtime_flow_test.cpp)
target_link_libraries(sample_routing_test PRIVATE sample_router state_estimator::state_estimator codlog::codlog)

# The existing YAML checker runs only the startup portion of the same test.
add_executable(runtime_config_check EXCLUDE_FROM_ALL test/runtime_flow_test.cpp)
target_compile_definitions(runtime_config_check PRIVATE AIRPLAN_RUNTIME_CHECK_ONLY=1)
target_link_libraries(runtime_config_check PRIVATE sample_router state_estimator::state_estimator codlog::codlog)
