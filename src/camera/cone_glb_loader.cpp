#include "cone_glb_loader.hpp"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>

namespace cone_glb {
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

// Splits a GLB container into its JSON chunk and BIN chunk.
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
    const bool isU16 = componentType == 5123;  // UNSIGNED_SHORT
    const bool isU32 = componentType == 5125;  // UNSIGNED_INT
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

void readColor3(const nlohmann::json& j, const char* key, float out[3]) {
    if (j.contains(key) && j[key].is_array()) {
        for (size_t i = 0; i < 3 && i < j[key].size(); ++i) {
            out[i] = j[key][i].get<float>();
        }
    }
}

// The shared cone assets carry surface reflectance in a GLB `extras` block.
// Both keys are accepted so the loader is agnostic to the exact exporter used.
float readReflectance(const nlohmann::json& mat) {
    const auto extrasIt = mat.find("extras");
    if (extrasIt == mat.end() || !extrasIt->is_object())
        return 0.0f;
    const auto& extras = *extrasIt;
    for (const char* key : {"lidar_lambert", "autofuture"}) {
        const auto extIt = extras.find(key);
        if (extIt == extras.end() || !extIt->is_object())
            continue;
        const auto& ext = *extIt;
        const auto rIt = ext.find("reflectance");
        if (rIt != ext.end() && rIt->is_number())
            return rIt->get<float>();
    }
    return 0.0f;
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
    const auto& prims = gltf["meshes"][0]["primitives"];
    if (!prims.is_array() || prims.empty())
        return fail(err, "mesh has no primitives");

    // Each primitive (cone_plastic + cone_band) owns its own vertex buffer in the
    // shared assets. Combine them into one vertex stream and remap the indices.
    out.vertices.clear();
    out.coneIndices.clear();
    out.bandIndices.clear();
    float bmin[3] = {1e30f, 1e30f, 1e30f};
    float bmax[3] = {-1e30f, -1e30f, -1e30f};

    for (const auto& prim : prims) {
        const auto& attrs = prim["attributes"];
        std::vector<Vec3> pos, nrm;
        std::vector<Vec2> uv;
        if (!readVec3(gltf, bin, binLen, attrs.value("POSITION", -1), pos, err)) return false;
        if (!readVec3(gltf, bin, binLen, attrs.value("NORMAL", -1), nrm, err)) return false;
        if (!readVec2(gltf, bin, binLen, attrs.value("TEXCOORD_0", -1), uv, err)) return false;
        if (pos.size() != nrm.size() || pos.size() != uv.size())
            return fail(err, "vertex attribute count mismatch");

        const uint32_t baseIndex = out.vertexCount();
        out.vertices.reserve(out.vertices.size() + pos.size() * Asset::kFloatsPerVertex);

        // The shared assets are already authored in the world frame (Z up, meters),
        // matching the renderer and lidar, so vertices are used as-is.
        for (size_t i = 0; i < pos.size(); ++i) {
            const float p[3] = {pos[i].x, pos[i].y, pos[i].z};
            const float n[3] = {nrm[i].x, nrm[i].y, nrm[i].z};

            out.vertices.push_back(p[0]);
            out.vertices.push_back(p[1]);
            out.vertices.push_back(p[2]);
            out.vertices.push_back(n[0]);
            out.vertices.push_back(n[1]);
            out.vertices.push_back(n[2]);
            out.vertices.push_back(uv[i].x);
            out.vertices.push_back(uv[i].y);

            for (int k = 0; k < 3; ++k) {
                if (p[k] < bmin[k]) bmin[k] = p[k];
                if (p[k] > bmax[k]) bmax[k] = p[k];
            }
        }

        std::vector<uint32_t> idx;
        if (!readIndices(gltf, bin, binLen, prim.value("indices", -1), idx, err)) return false;
        const int mat = prim.value("material", -1);
        std::vector<uint32_t>* dst = nullptr;
        if (mat == 0) dst = &out.coneIndices;
        else if (mat == 1) dst = &out.bandIndices;
        else return fail(err, "unexpected primitive material index");
        dst->reserve(dst->size() + idx.size());
        for (uint32_t v : idx) dst->push_back(baseIndex + v);
    }
    for (int k = 0; k < 3; ++k) {
        out.boundsMin[k] = bmin[k];
        out.boundsMax[k] = bmax[k];
    }
    if (out.coneIndices.empty() || out.bandIndices.empty())
        return fail(err, "missing cone/band index group");

    // Material parameters: single source of truth is the GLB material table.
    const auto& mats = gltf["materials"];
    if (!mats.is_array() || mats.size() < 2)
        return fail(err, "GLB needs cone_plastic + cone_band materials");
    const auto& coneMat = mats[0];
    const auto& bandMat = mats[1];

    // glTF defaults for any factor the exporter omitted (e.g. baseColorFactor).
    out.coneColor[0] = out.coneColor[1] = out.coneColor[2] = 1.0f;
    out.bandColor[0] = out.bandColor[1] = out.bandColor[2] = 1.0f;
    out.bandEmissive[0] = out.bandEmissive[1] = out.bandEmissive[2] = 0.0f;

    const auto conePbr = coneMat.value("pbrMetallicRoughness", nlohmann::json::object());
    readColor3(conePbr, "baseColorFactor", out.coneColor);
    out.coneRoughness = conePbr.value("roughnessFactor", 0.5f);
    out.coneReflectance = readReflectance(coneMat);

    const auto bandPbr = bandMat.value("pbrMetallicRoughness", nlohmann::json::object());
    readColor3(bandPbr, "baseColorFactor", out.bandColor);
    out.bandRoughness = bandPbr.value("roughnessFactor", 0.5f);
    out.bandReflectance = readReflectance(bandMat);
    readColor3(bandMat, "emissiveFactor", out.bandEmissive);

    return true;
}

} // namespace cone_glb