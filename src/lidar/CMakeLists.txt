set(AUTOFUTURE_SIM_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../..")

add_library(lidar_renderer STATIC
    PointCloudRenderer.cpp
    mesh_generator.cpp
    glb_parser.cpp
    gl/EglResource.cpp
    gl/Buffer.cpp
    gl/VertexArray.cpp
    gl/VertexLayout.cpp
    gl/Program.cpp
    ${AUTOFUTURE_SIM_DIR}/deps/glad/src/gl.c
    ${AUTOFUTURE_SIM_DIR}/deps/glad/src/egl.c
)
target_include_directories(lidar_renderer PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${AUTOFUTURE_SIM_DIR}/deps/glad/include"
    "${AUTOFUTURE_SIM_DIR}/deps/vendor"
)
target_link_libraries(lidar_renderer PUBLIC
    gz-common5::gz-common5-graphics
    nlohmann_json::nlohmann_json
    EGL
    dl
    z
)
add_custom_command(TARGET lidar_renderer POST_BUILD
    COMMAND ${CMAKE_OBJCOPY} --localize-symbols "${CMAKE_CURRENT_SOURCE_DIR}/tinyexr_localize.txt" $<TARGET_FILE:lidar_renderer> $<TARGET_FILE:lidar_renderer>.localized
    COMMAND ${CMAKE_COMMAND} -E rename $<TARGET_FILE:lidar_renderer>.localized $<TARGET_FILE:lidar_renderer>
    COMMENT "Localizing tinyexr symbols in liblidar_renderer.a"
    VERBATIM
)

add_library(lidar_sensor STATIC
    lidar_sensor.cpp
)
target_include_directories(lidar_sensor PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
)
ament_target_dependencies(lidar_sensor
    rclcpp
    geometry_msgs
    nav_msgs
    sensor_msgs
    tf2_ros
    ament_index_cpp
)
target_link_libraries(lidar_sensor
    lidar_renderer
)