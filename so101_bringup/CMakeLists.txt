cmake_minimum_required(VERSION 3.8)
project(so101_bringup)

find_package(ament_cmake REQUIRED)

install(DIRECTORY config launch
  DESTINATION share/${PROJECT_NAME}
)
install(PROGRAMS scripts/so101_ready.py scripts/so101_lift.py scripts/so101_teach_check.py
  scripts/so101_gripper_squeeze.py scripts/so101_gain_bench.py scripts/so101_showcase.py scripts/so101_teach.py
  DESTINATION lib/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_calibration_consistency test/test_calibration_consistency.py)
  ament_add_pytest_test(test_teach test/test_teach.py)
endif()

ament_package()
