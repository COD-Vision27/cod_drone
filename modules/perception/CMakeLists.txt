find_package(Threads REQUIRED)

add_library(perception STATIC src/environment_observer.cpp)
add_library(perception::perception ALIAS perception)
target_include_directories(perception PUBLIC include)
target_link_libraries(perception PUBLIC core::core PRIVATE Threads::Threads)

add_executable(environment_observer_test EXCLUDE_FROM_ALL test/environment_observer_test.cpp)
target_link_libraries(environment_observer_test PRIVATE perception::perception)
