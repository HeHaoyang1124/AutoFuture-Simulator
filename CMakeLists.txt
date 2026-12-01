cmake_minimum_required(VERSION 3.5)
project(autofuture_sim)

if (CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    add_compile_options(-Wall -Wextra -Wpedantic)
endif ()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_POLICY_VERSION_MINIMUM 3.5)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(gz-common5 REQUIRED COMPONENTS graphics)
find_package(nlohmann_json REQUIRED)
find_package(rosidl_default_generators REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
    "msg/SimMap.msg"
    DEPENDENCIES std_msgs geometry_msgs
)
rosidl_get_typesupport_target(cpp_typesupport_target ${PROJECT_NAME} rosidl_typesupport_cpp)

# ── vehicle_dynamics: vehicle dynamics model (kept as a library, exported to aracing_controller) ──
add_library(vehicle_model
    src/vehicle_dynamics/vehicle_model.cpp
)
target_include_directories(vehicle_model PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src/vehicle_dynamics>
    $<INSTALL_INTERFACE:include>
)

# ── vehicle_dynamics 通信层：动力学积分 + 位姿/速度发布 ──
add_executable(vehicle_dynamics_node
    src/vehicle_dynamics/vehicle_dynamics_node.cpp
)
target_include_directories(vehicle_dynamics_node PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vehicle_dynamics
)
target_link_libraries(vehicle_dynamics_node
    vehicle_model
    "${cpp_typesupport_target}"
)
ament_target_dependencies(vehicle_dynamics_node
    rclcpp
    geometry_msgs
    nav_msgs
    std_msgs
    tf2_ros
)

# ── map 通信层：读取锥桶地图并按颜色发布位姿数组 ──
add_executable(map_node
    src/map/map_node.cpp
)
target_link_libraries(map_node
    "${cpp_typesupport_target}"
)
ament_target_dependencies(map_node
    rclcpp
    geometry_msgs
    std_msgs
)

# ── 雷达：离屏 GL 渲染库 + 传感器封装 ──
add_subdirectory(src/lidar)

install(TARGETS vehicle_dynamics_node map_node
    DESTINATION lib/${PROJECT_NAME}
)

install(TARGETS vehicle_model
    EXPORT export_vehicle_model
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
)
install(FILES src/vehicle_dynamics/vehicle_model.hpp DESTINATION include)

ament_export_targets(export_vehicle_model HAS_LIBRARY_TARGET)
ament_export_include_directories(include)

install(DIRECTORY config models maps launch
    DESTINATION share/${PROJECT_NAME}
)
install(DIRECTORY src/lidar/shader
    DESTINATION share/${PROJECT_NAME}
)
install(FILES src/lidar/AT128_channel.lut.exr
    DESTINATION share/${PROJECT_NAME}/lidar
)

# ── 相机：进程内 bgfx Vulkan 渲染器 + 相机传感器封装 ──
add_subdirectory(src/camera)

# ── 超级节点：相机 + 雷达 + 手动控制 + 可选原生窗口 ──
add_subdirectory(src/simulator)

ament_package()