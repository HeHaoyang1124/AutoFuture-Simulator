#include "car_glb_loader.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>

namespace car_glb {
namespace {

constexpr uint32_t kChunkJson = 0x4E4F534Au; // "JSON"
constexpr uint32_t kChunkBin  = 0x004E4942u; // "BIN\0"

struct Vec3 {
    float x = 0.0f, y = 0.0f, z = 0.0f;
};

struct Vec2 {
    float x = 0.0f, y = 0.0f;
};

inline uint32_t le32(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) |
           (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

inline float readFloat(const uint8_t* p) {
    float v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint32_t readU32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint16_t readU16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

bool readFile(const std::string& path, std::string& out, std::string* err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return fail(err, "cannot open GLB: " + path);
    out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    if (out.empty()) return fail(err, "empty GLB: " + path);
    return true;
}

bool parseGlb(const std::string& data, nlohmann::json& gltf,
              const uint8_t*& bin, size_t& binLen, std::string* err) {
    const size_t n = data.size();
    if (n < 12 || std::memcmp(data.data(), "glTF", 4) != 0)
        return fail(err, "not a GLB file (bad magic)");
    const uint8_t* p = reinterpret_cast<const uint8_t*>(data.data());
    size_t off = 12;
    bool haveJson = false;
    bool haveBin = false;
    while (off + 8 <= n) {
        const uint32_t chunkLen = le32(p + off);
        const uint32_t chunkType = le32(p + off + 4);
        off += 8;
        if (off + chunkLen > n) return fail(err, "truncated GLB chunk");
        if (chunkType == kChunkJson) {
            try {
                gltf = nlohmann::json::parse(reinterpret_cast<const char*>(p + off),
                                             reinterpret_cast<const char*>(p + off + chunkLen));
            } catch (const std::exception& e) {
                return fail(err, std::string("GLB JSON parse failed: ") + e.what());
            }
            haveJson = true;
        } else if (chunkType == kChunkBin) {
            bin = p + off;
            binLen = chunkLen;
            haveBin = true;
        }
        off += chunkLen;
    }
    if (!haveJson || !haveBin) return fail(err, "GLB missing JSON or BIN chunk");
    return true;
}

bool readVec3(const nlohmann::json& gltf, const uint8_t* bin, size_t binLen,
              int accessorIdx, std::vector<Vec3>& out, std::string* err) {
    if (accessorIdx < 0 || accessorIdx >= static_cast<int>(gltf["accessors"].size()))
        return fail(err, "VEC3 accessor index out of range");
    const auto& acc = gltf["accessors"][accessorIdx];
    if (acc.value("componentType", -1) != 5126 || acc.value("type", "") != "VEC3")
        return fail(err, "unexpected VEC3 accessor layout");
    const int bv = acc.value("bufferView", -1);
    if (bv < 0 || bv >= static_cast<int>(gltf["bufferViews"].size()))
        return fail(err, "bufferView index out of range");
    const auto& view = gltf["bufferViews"][bv];
    const size_t base = view.value<size_t>("byteOffset", 0) + acc.value<size_t>("byteOffset", 0);
    const size_t stride = view.value<size_t>("byteStride", 12);
    const size_t count = acc.value<size_t>("count", 0);
    if (stride < 12) return fail(err, "bad VEC3 byteStride");
    if (count > 0 && base + (count - 1) * stride + 12 > binLen)
        return fail(err, "VEC3 data out of BIN range");
    out.resize(count);
    for (size_t i = 0; i < count; ++i) {
        const uint8_t* q = bin + base + i * stride;
        out[i] = Vec3{readFloat(q), readFloat(q + 4), readFloat(q + 8)};
    }
    return true;
}

bool readVec2(const nlohmann::json& gltf, const uint8_t* bin, size_t binLen,
              int accessorIdx, std::vector<Vec2>& out, std::string* err) {
    if (accessorIdx < 0 || accessorIdx >= static_cast<int>(gltf["accessors"].size()))
        return fail(err, "VEC2 accessor index out of range");
    const auto& acc = gltf["accessors"][accessorIdx];
    if (acc.value("componentType", -1) != 5126 || acc.value("type", "") != "VEC2")
        return fail(err, "unexpected VEC2 accessor layout");
    const int bv = acc.value("bufferView", -1);
    if (bv < 0 || bv >= static_cast<int>(gltf["bufferViews"].size()))
        return fail(err, "bufferView index out of range");
    const auto& view = gltf["bufferViews"][bv];
    const size_t base = view.value<size_t>("byteOffset", 0) + acc.value<size_t>("byteOffset", 0);
    const size_t stride = view.value<size_t>("byteStride", 8);
    const size_t count = acc.value<size_t>("count", 0);
    if (stride < 8) return fail(err, "bad VEC2 byteStride");
    if (count > 0 && base + (count - 1) * stride + 8 > binLen)
        return fail(err, "VEC2 data out of BIN range");
    out.resize(count);
    for (size_t i = 0; i < count; ++i) {
        const uint8_t* q = bin + base + i * stride;
        out[i] = Vec2{readFloat(q), readFloat(q + 4)};
    }
    return true;
}

bool readIndices(const nlohmann::json& gltf, const uint8_t* bin, size_t binLen,
                 int accessorIdx, std::vector<uint32_t>& out, std::string* err) {
    if (accessorIdx < 0 || accessorIdx >= static_cast<int>(gltf["accessors"].size()))
        return fail(err, "index accessor index out of range");
    const auto& acc = gltf["accessors"][accessorIdx];
    if (acc.value("type", "") != "SCALAR")
        return fail(err, "unexpected index accessor layout");
    const int componentType = acc.value("componentType", -1);
    const bool isU16 = componentType == 5123; // UNSIGNED_SHORT
    const bool isU32 = componentType == 5125; // UNSIGNED_INT
    if (!isU16 && !isU32)
        return fail(err, "unsupported index component type");
    const int bv = acc.value("bufferView", -1);
    if (bv < 0 || bv >= static_cast<int>(gltf["bufferViews"].size()))
        return fail(err, "bufferView index out of range");
    const auto& view = gltf["bufferViews"][bv];
    const size_t base = view.value<size_t>("byteOffset", 0) + acc.value<size_t>("byteOffset", 0);
    const size_t elemSize = isU16 ? 2 : 4;
    const size_t stride = view.value<size_t>("byteStride", elemSize);
    const size_t count = acc.value<size_t>("count", 0);
    if (stride < elemSize) return fail(err, "bad index byteStride");
    if (count > 0 && base + (count - 1) * stride + elemSize > binLen)
        return fail(err, "index data out of BIN range");
    out.resize(count);
    for (size_t i = 0; i < count; ++i) {
        const uint8_t* q = bin + base + i * stride;
        out[i] = isU16 ? readU16(q) : readU32(q);
    }
    return true;
}

void readMaterial(const nlohmann::json& gltf, int matIdx, Primitive& out) {
    if (matIdx < 0 || !gltf.contains("materials") || !gltf["materials"].is_array() ||
        matIdx >= static_cast<int>(gltf["materials"].size())) {
        return;
    }
    const auto& mat = gltf["materials"][matIdx];
    out.name = mat.value("name", "");
    if (!mat.contains("pbrMetallicRoughness")) return;
    const auto& pbr = mat["pbrMetallicRoughness"];
    if (pbr.contains("baseColorFactor") && pbr["baseColorFactor"].is_array()) {
        const auto& bc = pbr["baseColorFactor"];
        for (size_t i = 0; i < 4 && i < bc.size(); ++i) {
            out.baseColor[i] = bc[i].get<float>();
        }
    }
    out.metallic = pbr.value("metallicFactor", 1.0f);
    out.roughness = pbr.value("roughnessFactor", 1.0f);
    // Optional renderer hints stored in extras.autofuture (glTF material extras).
    if (mat.contains("extras") && mat["extras"].is_object()) {
        const auto& extras = mat["extras"];
        if (extras.contains("autofuture") && extras["autofuture"].is_object()) {
            const auto& af = extras["autofuture"];
            if (af.contains("material_class") && af["material_class"].is_string()) {
                const std::string cls = af["material_class"].get<std::string>();
                if (cls == "paint") out.materialClass = 1;
                else if (cls == "composite") out.materialClass = 2;
                else if (cls == "rubber") out.materialClass = 3;
                else if (cls == "metal") out.materialClass = 4;
                else if (cls == "matte") out.materialClass = 5;
                else out.materialClass = 0;
            }
            if (af.contains("clearcoat") && af["clearcoat"].is_number())
                out.clearcoat = af["clearcoat"].get<float>();
            if (af.contains("clearcoat_roughness") && af["clearcoat_roughness"].is_number())
                out.clearcoatRoughness = af["clearcoat_roughness"].get<float>();
        }
    }
}

// Normalization for the racecar asset (Blender Y-up, millimeters). The vertex
// data is already baked into world space, so a fixed scale + rotation +
// translation lands it in the ROS world frame: +X forward, +Y left, Z up,
// ground at Z=0, mid-axle point at the origin.
constexpr float kRosScale = 0.001f;
constexpr float kRosOriginX = 613.45f;    // mid-axle X in source mm
constexpr float kRosOriginY = 597.6f;     // ground Y in source mm
constexpr float kRosOriginZ = 1841.675f;  // left-right center Z in source mm

inline void sourceToRos(float sx, float sy, float sz, float out[3]) {
    out[0] = (sx - kRosOriginX) * kRosScale;   // source +X -> ROS +X
    out[1] = -(sz - kRosOriginZ) * kRosScale;  // source -Z -> ROS +Y (left)
    out[2] = (sy - kRosOriginY) * kRosScale;   // source +Y -> ROS +Z (up)
}

inline void sourceNormalToRos(const Vec3& n, float out[3]) {
    out[0] = n.x;
    out[1] = -n.z;
    out[2] = n.y;
}

// Per-primitive raw vertex data read in the first pass, used to detect the
// wheel meshes before the final normalized buffer is assembled.
struct PrimInfo {
    std::vector<Vec3> pos;
    std::vector<Vec3> nrm;
    std::vector<Vec2> uv;
    std::vector<uint32_t> indices;
    float bboxMin[3] = {0.0f, 0.0f, 0.0f};
    float bboxMax[3] = {0.0f, 0.0f, 0.0f};
    Primitive meta;
};

// Disc-shaped test shared by the wheel detectors: the two largest extents are
// nearly equal (round in the face plane) while the third is thinner.
bool isDiscShaped(const float bmin[3], const float bmax[3]) {
    float e[3] = {bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2]};
    std::sort(e, e + 3);
    return (e[2] - e[1]) / e[2] < 0.25f;
}

// Tire detector. Tires are the largest discs: ~500 mm across and ~250 mm wide.
bool looksLikeWheel(const float bmin[3], const float bmax[3]) {
    float e[3] = {bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2]};
    std::sort(e, e + 3);
    const float thickness = e[0];
    const float d1 = e[1];
    const float d2 = e[2];
    return thickness >= 180.0f && thickness <= 320.0f &&
           d1 >= 400.0f && d1 <= 560.0f &&
           d2 >= 400.0f && d2 <= 560.0f &&
           isDiscShaped(bmin, bmax);
}

// Wheel accessory detector: the rim/hub disc is smaller than the tire
// (~100-400 mm) and sits coaxial with it, so it steers together with the tire.
bool looksLikeWheelAccessory(const float bmin[3], const float bmax[3]) {
    float e[3] = {bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2]};
    std::sort(e, e + 3);
    const float d1 = e[1];
    const float d2 = e[2];
    return d1 >= 100.0f && d1 <= 400.0f &&
           d2 >= 100.0f && d2 <= 400.0f &&
           isDiscShaped(bmin, bmax);
}

} // namespace

bool load(const std::string& path, Asset& out, std::string* err) {
    std::string data;
    if (!readFile(path, data, err)) return false;

    nlohmann::json gltf;
    const uint8_t* bin = nullptr;
    size_t binLen = 0;
    if (!parseGlb(data, gltf, bin, binLen, err)) return false;

    if (!gltf.contains("meshes") || !gltf["meshes"].is_array() || gltf["meshes"].empty())
        return fail(err, "GLB has no meshes");

    out.vertices.clear();
    out.primitives.clear();
    out.wheels.clear();

    // First pass: read every primitive's raw (source-space) vertex data and
    // bounding box. racecar.glb has no meaningful node/material naming, so the
    // wheel meshes are detected geometrically from their size and shape.
    std::vector<PrimInfo> infos;
    for (const auto& mesh : gltf["meshes"]) {
        if (!mesh.contains("primitives") || !mesh["primitives"].is_array())
            continue;
        for (const auto& prim : mesh["primitives"]) {
            const auto& attrs = prim["attributes"];
            const int posAcc = attrs.value("POSITION", -1);
            const int nrmAcc = attrs.value("NORMAL", -1);
            const int uvAcc = attrs.value("TEXCOORD_0", -1);
            if (posAcc < 0)
                return fail(err, "primitive missing POSITION");

            PrimInfo info;
            if (!readVec3(gltf, bin, binLen, posAcc, info.pos, err)) return false;
            if (nrmAcc >= 0) {
                if (!readVec3(gltf, bin, binLen, nrmAcc, info.nrm, err)) return false;
            }
            if (uvAcc >= 0) {
                if (!readVec2(gltf, bin, binLen, uvAcc, info.uv, err)) return false;
            }
            if (prim.contains("indices") && prim["indices"].is_number()) {
                if (!readIndices(gltf, bin, binLen, prim.value("indices", -1), info.indices, err))
                    return false;
            } else {
                info.indices.resize(info.pos.size());
                for (size_t i = 0; i < info.pos.size(); ++i)
                    info.indices[i] = static_cast<uint32_t>(i);
            }

            // Bounding box over referenced vertices only (in source space).
            float bmin[3] = {1e30f, 1e30f, 1e30f};
            float bmax[3] = {-1e30f, -1e30f, -1e30f};
            for (uint32_t idx : info.indices) {
                if (idx >= info.pos.size()) continue;
                const float v[3] = {info.pos[idx].x, info.pos[idx].y, info.pos[idx].z};
                for (int k = 0; k < 3; ++k) {
                    if (v[k] < bmin[k]) bmin[k] = v[k];
                    if (v[k] > bmax[k]) bmax[k] = v[k];
                }
            }
            for (int k = 0; k < 3; ++k) {
                info.bboxMin[k] = bmin[k];
                info.bboxMax[k] = bmax[k];
            }
            readMaterial(gltf, prim.value("material", -1), info.meta);
            infos.push_back(std::move(info));
        }
    }
    if (infos.empty())
        return fail(err, "car GLB contains no geometry");

    // Detect the four wheel (tire) meshes and mark the front pair as steerable.
    std::vector<int> wheelPrims;
    for (size_t i = 0; i < infos.size(); ++i) {
        if (looksLikeWheel(infos[i].bboxMin, infos[i].bboxMax))
            wheelPrims.push_back(static_cast<int>(i));
    }
    if (wheelPrims.size() == 4) {
        // Deterministic order: front wheels (+X source = forward) first, then
        // rear wheels; left/right sorted by source Z.
        std::sort(wheelPrims.begin(), wheelPrims.end(), [&](int a, int b) {
            const float ca = 0.5f * (infos[a].bboxMin[0] + infos[a].bboxMax[0]);
            const float cb = 0.5f * (infos[b].bboxMin[0] + infos[b].bboxMax[0]);
            if (ca != cb) return ca > cb;
            const float za = 0.5f * (infos[a].bboxMin[2] + infos[a].bboxMax[2]);
            const float zb = 0.5f * (infos[b].bboxMin[2] + infos[b].bboxMax[2]);
            return za < zb;
        });
        float wheelSrc[4][3]; // source-space tire centers, used for accessory matching
        out.wheels.resize(4);
        for (int w = 0; w < 4; ++w) {
            const PrimInfo& pi = infos[wheelPrims[w]];
            const float cx = 0.5f * (pi.bboxMin[0] + pi.bboxMax[0]);
            const float cy = 0.5f * (pi.bboxMin[1] + pi.bboxMax[1]);
            const float cz = 0.5f * (pi.bboxMin[2] + pi.bboxMax[2]);
            wheelSrc[w][0] = cx;
            wheelSrc[w][1] = cy;
            wheelSrc[w][2] = cz;
            float ros[3];
            sourceToRos(cx, cy, cz, ros);
            Wheel& wh = out.wheels[w];
            wh.cx = ros[0];
            wh.cy = ros[1];
            wh.cz = ros[2];
            wh.steerable = cx > 0.0f; // +X source = forward = front axle
            infos[wheelPrims[w]].meta.wheel = w;
        }

        // Attach coaxial rim/hub discs to their tire so the whole wheel
        // assembly steers rigidly. The spoke face of a rim sits ~8 cm outboard
        // of the tire's bounding-box center, so the coaxial radius must cover
        // that offset; suspension arms/plates sit well outside this radius and
        // stay static.
        constexpr float kCoaxialRadius = 120.0f;
        for (PrimInfo& info : infos) {
            if (info.meta.wheel >= 0) continue; // already a tire
            if (!looksLikeWheelAccessory(info.bboxMin, info.bboxMax)) continue;
            const float cx = 0.5f * (info.bboxMin[0] + info.bboxMax[0]);
            const float cy = 0.5f * (info.bboxMin[1] + info.bboxMax[1]);
            const float cz = 0.5f * (info.bboxMin[2] + info.bboxMax[2]);
            int best = -1;
            float bestD = kCoaxialRadius;
            for (int w = 0; w < 4; ++w) {
                const float dx = cx - wheelSrc[w][0];
                const float dy = cy - wheelSrc[w][1];
                const float dz = cz - wheelSrc[w][2];
                const float d = std::sqrt(dx * dx + dy * dy + dz * dz);
                if (d < bestD) {
                    bestD = d;
                    best = w;
                }
            }
            if (best >= 0) info.meta.wheel = best;
        }
    }

    // Second pass: normalize every vertex into the ROS world frame and assemble
    // the flat vertex buffer (8 floats per vertex) plus per-primitive indices.
    float bmin[3] = {1e30f, 1e30f, 1e30f};
    float bmax[3] = {-1e30f, -1e30f, -1e30f};
    for (const PrimInfo& info : infos) {
        const uint32_t baseIndex = out.vertexCount();
        const size_t n = info.pos.size();
        out.vertices.reserve(out.vertices.size() + n * Asset::kFloatsPerVertex);
        for (size_t i = 0; i < n; ++i) {
            float p[3], nrm[3];
            sourceToRos(info.pos[i].x, info.pos[i].y, info.pos[i].z, p);
            if (info.nrm.size() == n) {
                sourceNormalToRos(info.nrm[i], nrm);
            } else {
                nrm[0] = 0.0f;
                nrm[1] = 0.0f;
                nrm[2] = 1.0f;
            }
            const float u = (info.uv.size() == n) ? info.uv[i].x : 0.0f;
            const float v = (info.uv.size() == n) ? info.uv[i].y : 0.0f;
            out.vertices.push_back(p[0]);
            out.vertices.push_back(p[1]);
            out.vertices.push_back(p[2]);
            out.vertices.push_back(nrm[0]);
            out.vertices.push_back(nrm[1]);
            out.vertices.push_back(nrm[2]);
            out.vertices.push_back(u);
            out.vertices.push_back(v);
            for (int k = 0; k < 3; ++k) {
                if (p[k] < bmin[k]) bmin[k] = p[k];
                if (p[k] > bmax[k]) bmax[k] = p[k];
            }
        }

        Primitive outPrim = info.meta;
        outPrim.indices = info.indices;
        if (baseIndex != 0) {
            for (uint32_t& idx : outPrim.indices) idx += baseIndex;
        }
        out.primitives.push_back(std::move(outPrim));
    }

    for (int k = 0; k < 3; ++k) {
        out.boundsMin[k] = bmin[k];
        out.boundsMax[k] = bmax[k];
    }
    if (out.vertices.empty() || out.primitives.empty())
        return fail(err, "car GLB contains no geometry");
    return true;
}

} // namespace car_glb