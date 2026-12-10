find_package(Threads REQUIRED)

add_library(state_estimator STATIC src/state_estimator.cpp)
add_library(state_estimator::state_estimator ALIAS state_estimator)
target_include_directories(state_estimator PUBLIC include)
target_link_libraries(state_estimator PUBLIC core::core PRIVATE Threads::Threads)

add_executable(state_estimator_test EXCLUDE_FROM_ALL test/state_estimator_test.cpp)
target_link_libraries(state_estimator_test PRIVATE state_estimator::state_estimator)
