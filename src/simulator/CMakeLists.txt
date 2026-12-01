# ── vendored SDL3：仅保留 Video/Vulkan 窗口与键盘输入 ────────────────
set(AUTOFUTURE_SIM_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../..")
set(SDL3_DIR "${AUTOFUTURE_SIM_DIR}/deps/SDL3")

set(SDL_SHARED OFF CACHE BOOL "" FORCE)
set(SDL_STATIC ON CACHE BOOL "" FORCE)
set(SDL_INSTALL OFF CACHE BOOL "" FORCE)
set(SDL_TEST_LIBRARY OFF CACHE BOOL "" FORCE)
set(SDL_TESTS OFF CACHE BOOL "" FORCE)
set(SDL_EXAMPLES OFF CACHE BOOL "" FORCE)
set(SDL_AUDIO OFF CACHE BOOL "" FORCE)
set(SDL_JOYSTICK OFF CACHE BOOL "" FORCE)
set(SDL_HAPTIC OFF CACHE BOOL "" FORCE)
set(SDL_HIDAPI OFF CACHE BOOL "" FORCE)
set(SDL_POWER OFF CACHE BOOL "" FORCE)
set(SDL_SENSOR OFF CACHE BOOL "" FORCE)
set(SDL_DIALOG OFF CACHE BOOL "" FORCE)
set(SDL_CAMERA OFF CACHE BOOL "" FORCE)
set(SDL_TRAY OFF CACHE BOOL "" FORCE)
set(SDL_RENDER OFF CACHE BOOL "" FORCE)
set(SDL_GPU OFF CACHE BOOL "" FORCE)
set(SDL_OPENGL OFF CACHE BOOL "" FORCE)
set(SDL_OPENGLES OFF CACHE BOOL "" FORCE)
set(SDL_VULKAN ON CACHE BOOL "" FORCE)
set(SDL_X11 ON CACHE BOOL "" FORCE)
set(SDL_X11_XTEST OFF CACHE BOOL "" FORCE)
set(SDL_X11_XSCRNSAVER OFF CACHE BOOL "" FORCE)
set(SDL_WAYLAND ON CACHE BOOL "" FORCE)

# 避免父目录的 -Wall -Wextra -Wpedantic 淹没 SDL3 源码
get_directory_property(_autofuture_sim_compile_options COMPILE_OPTIONS)
set_directory_properties(PROPERTIES COMPILE_OPTIONS "")
add_subdirectory("${SDL3_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/SDL3" EXCLUDE_FROM_ALL)
set_directory_properties(PROPERTIES COMPILE_OPTIONS "${_autofuture_sim_compile_options}")

add_executable(simulator_node
    simulator_node.cpp
)
ament_target_dependencies(simulator_node
    rclcpp
    geometry_msgs
)
target_link_libraries(simulator_node
    camera_sensor
    lidar_sensor
    SDL3::SDL3
)
set_target_properties(simulator_node PROPERTIES LINK_FLAGS "-Wl,--no-as-needed")
install(TARGETS simulator_node
    DESTINATION lib/${PROJECT_NAME}
)