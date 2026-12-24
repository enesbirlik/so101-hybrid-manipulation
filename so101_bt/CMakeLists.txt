cmake_minimum_required(VERSION 3.8)
project(so101_bt)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(behaviortree_cpp REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(so101_manipulation_interfaces REQUIRED)

add_library(so101_bt_nodes src/ros_nodes.cpp src/sort_nodes.cpp)
target_include_directories(so101_bt_nodes PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_compile_features(so101_bt_nodes PUBLIC cxx_std_17)
target_link_libraries(so101_bt_nodes PUBLIC
  rclcpp::rclcpp
  rclcpp_action::rclcpp_action
  ${std_msgs_TARGETS}
  ${std_srvs_TARGETS}
  ${so101_manipulation_interfaces_TARGETS}
  behaviortree_cpp::behaviortree_cpp)

add_executable(so101_bt_run src/run.cpp)
target_link_libraries(so101_bt_run so101_bt_nodes ament_index_cpp::ament_index_cpp)

install(TARGETS so101_bt_nodes so101_bt_run
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY include/ DESTINATION include)
install(DIRECTORY trees launch DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_trees test/test_trees.cpp)
  target_compile_definitions(test_trees PRIVATE TREES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/trees")
  target_link_libraries(test_trees so101_bt_nodes)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_launch test/test_launch.py)
  ament_add_pytest_test(test_interrupt test/test_interrupt.py ENV RUNNER=$<TARGET_FILE:so101_bt_run> TIMEOUT 60)
endif()

ament_package()
