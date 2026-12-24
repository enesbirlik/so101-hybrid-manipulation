cmake_minimum_required(VERSION 3.8)
project(so101_manipulation_interfaces)

find_package(ament_cmake REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "action/PickCube.action"
  "action/PlaceCube.action"
  "action/LookTable.action"
  "action/PickObject.action"
  "action/PlaceObject.action"
  DEPENDENCIES geometry_msgs
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
