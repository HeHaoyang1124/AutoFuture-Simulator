/*
 * Copyright (c) 2026 何昊阳(He Haoyang) <hehaoyang1124@outlook.com>
 * Licensed under MIT License
 *
 * mesh_generator — GLB mesh loading for the lidar scene.
 *
 * Ported from BetterLidar.Gazebo (src/plugin/mesh_generator.*); this copy only
 * keeps the mesh/GLB path used by the standalone map-driven lidar node.
 */

#pragma once

#include <array>
#include <string>
#include <vector>

#include "glb_parser.hpp"

namespace blgz {

struct Vertex {
    std::array<float, 3> pos;
    std::array<float, 3> norm;
    float reflectance;
};

// Load a GLB mesh and return triangle vertices (position + normal +
// reflectance). Reflectance is read from each material's
// extras.lidar_lambert.reflectance, falling back to default_reflectance.
std::vector<Vertex> LoadMeshVertices(
    const std::string &uri,
    float default_reflectance = kDefaultReflectance);

} // namespace blgz
