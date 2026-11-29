cmake_minimum_required(VERSION 3.8)
project(go1_t5 LANGUAGES CXX)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(behaviortree_cpp_v3 REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav2_behavior_tree REQUIRED)
find_package(nav2_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)

add_library(t5_mission_bt SHARED src/mission_bt.cpp)
target_compile_features(t5_mission_bt PRIVATE cxx_std_17)
target_compile_definitions(t5_mission_bt PRIVATE BT_PLUGIN_EXPORT)
ament_target_dependencies(t5_mission_bt
  behaviortree_cpp_v3 geometry_msgs nav2_behavior_tree nav2_msgs nav_msgs rclcpp std_msgs tf2 tf2_ros)

ament_python_install_package(${PROJECT_NAME})
install(TARGETS t5_mission_bt LIBRARY DESTINATION lib)
install(DIRECTORY config launch DESTINATION share/${PROJECT_NAME})

ament_package()
