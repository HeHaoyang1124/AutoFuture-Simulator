// Runtime GLB loader for FSDS traffic-cone assets (engine independent).
//
// The GLB files under models/ are the single source of truth for cone geometry
// and material parameters, shared by both the camera and lidar pipelines. They
// are authored directly in the world frame (right-handed, meters, Z up), so no
// coordinate conversion is applied on load.
//
// Vertex layout (8 floats per vertex):
//   position xyz, normal xyz, texcoord uv.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace cone_glb {

struct Asset {
    static constexpr int kFloatsPerVertex = 8;

    std::vector<float> vertices;       // position xyz + normal xyz + uv (8 floats)
    std::vector<uint32_t> coneIndices; // cone_body + base (cone_plastic material)
    std::vector<uint32_t> bandIndices; // reflective band (cone_band material)
    float coneColor[3] = {0, 0, 0};    // cone_plastic baseColorFactor (linear)
    float bandColor[3] = {0, 0, 0};    // band baseColorFactor (linear)
    float coneRoughness = 0.0f;        // cone_plastic roughnessFactor
    float bandRoughness = 0.0f;        // band roughnessFactor
    float coneReflectance = 0.0f;      // cone_plastic reflectance (extras)
    float bandReflectance = 0.0f;      // band reflectance (extras)
    float bandEmissive[3] = {0, 0, 0}; // band emissiveFactor (retroreflective approx)
    float boundsMin[3] = {0, 0, 0};
    float boundsMax[3] = {0, 0, 0};

    uint32_t vertexCount() const {
        return static_cast<uint32_t>(vertices.size() / kFloatsPerVertex);
    }
};

// Loads a self-contained pure-color cone GLB (already in the world frame, Z up).
// Returns false and fills *err (when non-null) on failure.
bool load(const std::string& path, Asset& out, std::string* err);

} // namespace cone_glb
