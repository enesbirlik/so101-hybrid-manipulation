cmake_minimum_required(VERSION 3.8)
project(so101_hardware)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(hardware_interface REQUIRED)
find_package(pluginlib REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_lifecycle REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(yaml-cpp REQUIRED)

add_library(so101_hardware SHARED
  src/feetech_bus.cpp
  src/so101_hardware.cpp
  src/so101_sim_servo.cpp
)
target_compile_features(so101_hardware PUBLIC cxx_std_17)
target_include_directories(so101_hardware PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include/${PROJECT_NAME}>
)
target_link_libraries(so101_hardware PUBLIC
  ament_index_cpp::ament_index_cpp
  hardware_interface::hardware_interface
  pluginlib::pluginlib
  rclcpp::rclcpp
  rclcpp_lifecycle::rclcpp_lifecycle
  ${sensor_msgs_TARGETS}
  yaml-cpp::yaml-cpp
)

pluginlib_export_plugin_description_file(hardware_interface so101_hardware.xml)

install(DIRECTORY include/ DESTINATION include/${PROJECT_NAME})
install(DIRECTORY config DESTINATION share/${PROJECT_NAME})
install(TARGETS so101_hardware
  EXPORT export_${PROJECT_NAME}
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_servo_gains test/test_servo_gains.cpp)
  target_link_libraries(test_servo_gains so101_hardware)
  ament_add_gtest(test_torque_limit test/test_torque_limit.cpp)
  target_link_libraries(test_torque_limit so101_hardware)
  ament_add_gtest(test_runtime_gains test/test_runtime_gains.cpp)
  target_link_libraries(test_runtime_gains so101_hardware)
  ament_add_gtest(test_friction_offset test/test_friction_offset.cpp)
  target_link_libraries(test_friction_offset so101_hardware)
  ament_add_gtest(test_servo_model test/test_servo_model.cpp)
  target_link_libraries(test_servo_model so101_hardware)
endif()

ament_export_targets(export_${PROJECT_NAME} HAS_LIBRARY_TARGET)
ament_export_dependencies(hardware_interface pluginlib rclcpp rclcpp_lifecycle)
ament_package()
