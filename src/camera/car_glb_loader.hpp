// Runtime GLB loader for the racecar vehicle mesh (engine independent).
//
// racecar.glb is authored in Blender's right-handed, Y-up, millimeter
// convention with vertex data already baked into world space: there are no
// node transforms, no UVs, and the geometry is split across many meshes. This
// loader normalizes it into the ROS world frame (right-handed, meters, Z up,
// +X forward, +Y left) with the ground at Z=0 and the mid-axle point at the
// origin, and reports the four wheel meshes for steering.
//
// Vertex layout (8 floats per vertex):
//   position xyz, normal xyz, texcoord uv.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace car_glb {

struct Primitive {
    std::vector<uint32_t> indices;
    float baseColor[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float metallic = 0.0f;
    float roughness = 0.5f;
    // Material class from extras.autofuture.material_class:
    //   0 generic, 1 paint, 2 composite(carbon), 3 rubber, 4 metal, 5 matte
    int materialClass = 0;
    float clearcoat = 0.0f;           // clearcoat layer strength [0..1]
    float clearcoatRoughness = 0.15f; // clearcoat lobe roughness
    std::string name; // material name (e.g. "M_TireRubber" for wheels)
    int wheel = -1;   // index into Asset::wheels, or -1 for non-wheel geometry
};

// A detected wheel: its center in the normalized world frame and whether it is a
// front (steerable) wheel. Steering pivots around the vertical axis at this center.
struct Wheel {
    float cx = 0.0f, cy = 0.0f, cz = 0.0f;
    bool steerable = false;
};

struct Asset {
    static constexpr int kFloatsPerVertex = 8;

    std::vector<float> vertices; // position xyz + normal xyz + uv (8 floats)
    std::vector<Primitive> primitives;
    std::vector<Wheel> wheels; // detected wheels (empty when the asset has none)
    float boundsMin[3] = {0, 0, 0};
    float boundsMax[3] = {0, 0, 0};

    uint32_t vertexCount() const {
        return static_cast<uint32_t>(vertices.size() / kFloatsPerVertex);
    }
};

// Loads a car GLB and normalizes it into the world frame (right-handed, meters,
// Z up, +X forward, +Y left) with the ground at Z=0 and the mid-axle point at the
// origin. Handles the Blender-style Y-up/millimeters convention with baked world
// vertices, multiple meshes, and meshes without UVs, and detects the four wheel
// meshes. Returns false and fills *err (when non-null) on failure.
bool load(const std::string& path, Asset& out, std::string* err);

} // namespace car_glb