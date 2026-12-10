add_library(replay_source STATIC src/replay_source.cpp src/replay_diagnostics.cpp)
add_library(replay::replay_source ALIAS replay_source)
target_include_directories(replay_source PUBLIC include)
target_link_libraries(replay_source PUBLIC core::core PRIVATE yaml_convert::yaml_convert)

add_executable(multi_stream_replay_test EXCLUDE_FROM_ALL test/multi_stream_replay_test.cpp)
target_link_libraries(multi_stream_replay_test PRIVATE replay::replay_source runtime::sample_router state_estimator::state_estimator perception::perception)
