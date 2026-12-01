# autofuture_sim camera subsystem (in-process bgfx renderer):
#   - bgfx_camera_renderer: procedural PBR scene renderer (GCC/libstdc++, bgfx Vulkan offscreen)
#   - camera_sensor: ROS2 sensor wrapper publishing /sensor/camera/image and camera_info,
#     consumed by simulator_node
#
# No separate render service process and no TCP bridge: camera_sensor links bgfx directly.

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(nlohmann_json REQUIRED)

# ── vendored bgfx 构建编排（genie 从源码生成 → 生成工程 → 编译静态库）──────
set(AUTOFUTURE_SIM_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../..")
set(BGFX_DEPS_DIR "${AUTOFUTURE_SIM_DIR}/deps")
set(BGFX_DIR "${BGFX_DEPS_DIR}/bgfx")
set(GENIE_DIR "${BGFX_DEPS_DIR}/genie")
set(GENIE_BIN "${GENIE_DIR}/bin/linux/genie")
set(BGFX_LIB_DIR "${BGFX_DIR}/.build/linux64_gcc/bin")
set(SHADERC_BIN "${BGFX_LIB_DIR}/shadercRelease")

set(BGFX_STATIC_LIBS
    "${BGFX_LIB_DIR}/libbgfxRelease.a"
    "${BGFX_LIB_DIR}/libbxRelease.a"
    "${BGFX_LIB_DIR}/libbimgRelease.a"
    "${BGFX_LIB_DIR}/libbimg_decodeRelease.a"
)

# 步骤 1：从源码编译 genie（genie 自带 build/gmake.linux 自举构建文件）
add_custom_command(
    OUTPUT "${GENIE_BIN}"
    COMMAND $(MAKE) -C "${GENIE_DIR}"
    COMMENT "Building genie from source"
    VERBATIM
)

# 步骤 2：用 genie 生成工程并编译 bgfx/bx/bimg + shaderc 工具
add_custom_command(
    OUTPUT ${BGFX_STATIC_LIBS} "${SHADERC_BIN}"
    COMMAND "${GENIE_BIN}" --with-tools --gcc=linux-gcc gmake
    COMMAND $(MAKE) -R -C "${BGFX_DIR}/.build/projects/gmake-linux-gcc" config=release64
    DEPENDS "${GENIE_BIN}"
    WORKING_DIRECTORY "${BGFX_DIR}"
    COMMENT "Building vendored bgfx + shaderc (release64)"
    VERBATIM
)

add_custom_target(bgfx_vendor DEPENDS ${BGFX_STATIC_LIBS} "${SHADERC_BIN}")

# 步骤 3：着色器运行时编译（仿真启动时由 shaderc 现场编译 .sc → SPIR-V）。
#   构建期不再产生任何着色器产物，.sc 源码、varying.def.sc、pbr_common.sh
#   与 bgfx_shader.sh 随包安装到 share/，shaderc 作为独立可执行文件安装到 share/bin，
#   运行时通过 ament_index 定位这些资源并在每次启动时直接编译。
set(SHADERS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/shaders")

# 着色器源码 + 依赖头文件 → share/autofuture_sim/shaders/
install(DIRECTORY "${SHADERS_DIR}/"
    DESTINATION share/${PROJECT_NAME}/shaders
    FILES_MATCHING PATTERN "*.sc" PATTERN "*.sh"
)
# bgfx 内置着色器头文件（#include <bgfx_shader.sh> 的搜索路径）
install(FILES "${BGFX_DIR}/src/bgfx_shader.sh"
    DESTINATION share/${PROJECT_NAME}/shaders/bgfx
)
# shaderc 工具 → share/autofuture_sim/bin/（运行时编译着色器）
install(PROGRAMS "${SHADERC_BIN}"
    DESTINATION share/${PROJECT_NAME}/bin
)

add_library(bgfx_camera_renderer STATIC
    bgfx_renderer.cpp
    car_glb_loader.cpp
    cone_glb_loader.cpp
)
target_include_directories(bgfx_camera_renderer PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
    PRIVATE
    "${BGFX_DEPS_DIR}/bgfx/include"
    "${BGFX_DEPS_DIR}/bx/include"
    "${BGFX_DEPS_DIR}/bimg/include"
)
target_compile_definitions(bgfx_camera_renderer PRIVATE
    BX_CONFIG_DEBUG=0
    __STDC_LIMIT_MACROS
    __STDC_FORMAT_MACROS
    __STDC_CONSTANT_MACROS
)
target_link_libraries(bgfx_camera_renderer PUBLIC
    nlohmann_json::nlohmann_json
    -Wl,--start-group ${BGFX_STATIC_LIBS} -Wl,--end-group
    rt dl pthread X11 z
)
add_dependencies(bgfx_camera_renderer bgfx_vendor)

add_library(camera_sensor STATIC
    camera_sensor.cpp
)
target_include_directories(camera_sensor PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
)
ament_target_dependencies(camera_sensor
    rclcpp
    geometry_msgs
    nav_msgs
    sensor_msgs
    ament_index_cpp
)
target_link_libraries(camera_sensor
    bgfx_camera_renderer
)

install(FILES
    bgfx_renderer.h
    DESTINATION include/${PROJECT_NAME}
)