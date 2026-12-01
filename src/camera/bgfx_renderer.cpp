// In-process bgfx camera renderer implementation.
//
// Rendering pipeline (all offscreen, Vulkan via bgfx):
//   1. 4 cascaded sun shadow maps (R32F depth + D32F)
//   2. G-buffer prepass (view-space normal + linear depth) for SSAO
//   3. SSAO + bilateral blur
//   4. Forward HDR PBR pass (MSAA 4x): skybox, POM multi-scale asphalt ground, traffic cones
//   5. Bloom (threshold + separable blur at half resolution)
//   6. ACES tone mapping + color grading, FXAA, RGBA8 readback

#include "bgfx_renderer.h"

#include "car_glb_loader.hpp"
#include "cone_glb_loader.hpp"

#include <bgfx/bgfx.h>
#include <bimg/bimg.h>
#include <bimg/decode.h>
#include <bx/allocator.h>
#include <bx/error.h>
#include <bx/math.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace autofuture_sim {
namespace {

constexpr float kPi = 3.14159265358979323846f;

void convertRgbaToRgbScalar(const uint8_t* src, uint8_t* dst, size_t pixels) {
    for (size_t i = 0; i < pixels; ++i) {
        dst[0] = src[0];
        dst[1] = src[1];
        dst[2] = src[2];
        src += 4;
        dst += 3;
    }
}

#if defined(__x86_64__) || defined(__i386__)
__attribute__((target("avx2")))
void convertRgbaToRgbAvx2(const uint8_t* src, uint8_t* dst, size_t pixels) {
    const __m256i shuffle = _mm256_setr_epi8(
        0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1,
        0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1);
    size_t i = 0;
    for (; i + 8 <= pixels; i += 8) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src));
        const __m256i s = _mm256_shuffle_epi8(v, shuffle);
        const __m128i lo = _mm256_castsi256_si128(s);
        const __m128i hi = _mm256_extracti128_si256(s, 1);
        const uint64_t lo64 = static_cast<uint64_t>(_mm_cvtsi128_si64(lo));
        const uint32_t lo32 = static_cast<uint32_t>(_mm_extract_epi32(lo, 2));
        const uint64_t hi64 = static_cast<uint64_t>(_mm_cvtsi128_si64(hi));
        const uint32_t hi32 = static_cast<uint32_t>(_mm_extract_epi32(hi, 2));
        std::memcpy(dst, &lo64, 8);
        std::memcpy(dst + 8, &lo32, 4);
        std::memcpy(dst + 12, &hi64, 8);
        std::memcpy(dst + 20, &hi32, 4);
        src += 32;
        dst += 24;
    }
    convertRgbaToRgbScalar(src, dst, pixels - i);
}
#endif

void convertRgbaToRgb(const uint8_t* src, uint8_t* dst, size_t pixels) {
#if defined(__x86_64__) || defined(__i386__)
    if (__builtin_cpu_supports("avx2")) {
        convertRgbaToRgbAvx2(src, dst, pixels);
        return;
    }
#endif
    convertRgbaToRgbScalar(src, dst, pixels);
}

struct BgfxLogCallback final : bgfx::CallbackI {
    void fatal(const char* filePath, uint16_t line, bgfx::Fatal::Enum code,
               const char* str) override {
        std::fprintf(stderr, "[bgfx] FATAL %s:%u code=%d: %s\n", filePath ? filePath : "",
                     static_cast<unsigned>(line), static_cast<int>(code), str ? str : "");
        std::fflush(stderr);
        std::abort();
    }
    void traceVargs(const char*, uint16_t, const char*, va_list) override {}
    void screenShot(const char*, uint32_t, uint32_t, uint32_t, bgfx::TextureFormat::Enum,
                    const void*, uint32_t, bool) override {}
};

// ---------------------------------------------------------------------------
// Small math helpers (column-major 4x4, matching bgfx / bx conventions)
// ---------------------------------------------------------------------------

struct Mat4 {
    float m[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
};

inline Mat4 matIdentity() { return Mat4{}; }

Mat4 matMul(const Mat4& a, const Mat4& b) {
    Mat4 r;
    for (int c = 0; c < 4; ++c) {
        for (int row = 0; row < 4; ++row) {
            float s = 0.0f;
            for (int k = 0; k < 4; ++k) {
                s += a.m[k * 4 + row] * b.m[c * 4 + k];
            }
            r.m[c * 4 + row] = s;
        }
    }
    return r;
}

inline void matTransformPoint(const Mat4& m, float x, float y, float z, float out[4]) {
    out[0] = m.m[0] * x + m.m[4] * y + m.m[8] * z + m.m[12];
    out[1] = m.m[1] * x + m.m[5] * y + m.m[9] * z + m.m[13];
    out[2] = m.m[2] * x + m.m[6] * y + m.m[10] * z + m.m[14];
    out[3] = m.m[3] * x + m.m[7] * y + m.m[11] * z + m.m[15];
}

Mat4 matTranslationYaw(float x, float y, float yaw) {
    const float c = std::cos(yaw);
    const float s = std::sin(yaw);
    Mat4 m = matIdentity();
    m.m[0] = c;   m.m[4] = -s;  m.m[8] = 0.0f;  m.m[12] = x;
    m.m[1] = s;   m.m[5] = c;   m.m[9] = 0.0f;  m.m[13] = y;
    m.m[2] = 0.0f; m.m[6] = 0.0f; m.m[10] = 1.0f; m.m[14] = 0.0f;
    return m;
}

Mat4 matTranslation(float x, float y, float z) {
    Mat4 m = matIdentity();
    m.m[12] = x;
    m.m[13] = y;
    m.m[14] = z;
    return m;
}

Mat4 matRotationZ(float a) {
    const float c = std::cos(a);
    const float s = std::sin(a);
    Mat4 m = matIdentity();
    m.m[0] = c;  m.m[4] = -s;
    m.m[1] = s;  m.m[5] = c;
    return m;
}

Mat4 matLookAtRH(const float eye[3], const float at[3], const float upHint[3]) {
    float f[3] = {at[0] - eye[0], at[1] - eye[1], at[2] - eye[2]};
    float fl = std::sqrt(f[0]*f[0] + f[1]*f[1] + f[2]*f[2]);
    f[0] /= fl; f[1] /= fl; f[2] /= fl;
    float r[3] = {
        f[1] * upHint[2] - f[2] * upHint[1],
        f[2] * upHint[0] - f[0] * upHint[2],
        f[0] * upHint[1] - f[1] * upHint[0],
    };
    float rl = std::sqrt(r[0]*r[0] + r[1]*r[1] + r[2]*r[2]);
    if (rl < 1e-6f) { r[0] = 1.0f; r[1] = 0.0f; r[2] = 0.0f; rl = 1.0f; }
    r[0] /= rl; r[1] /= rl; r[2] /= rl;
    float u[3] = {
        r[1] * f[2] - r[2] * f[1],
        r[2] * f[0] - r[0] * f[2],
        r[0] * f[1] - r[1] * f[0],
    };
    const float b[3] = {-f[0], -f[1], -f[2]};
    Mat4 m = matIdentity();
    m.m[0] = r[0];  m.m[4] = r[1];  m.m[8]  = r[2];  m.m[12] = -(r[0]*eye[0] + r[1]*eye[1] + r[2]*eye[2]);
    m.m[1] = u[0];  m.m[5] = u[1];  m.m[9]  = u[2];  m.m[13] = -(u[0]*eye[0] + u[1]*eye[1] + u[2]*eye[2]);
    m.m[2] = b[0];  m.m[6] = b[1];  m.m[10] = b[2];  m.m[14] = -(b[0]*eye[0] + b[1]*eye[1] + b[2]*eye[2]);
    m.m[3] = 0.0f;  m.m[7] = 0.0f;  m.m[11] = 0.0f;  m.m[15] = 1.0f;
    return m;
}

Mat4 matPerspectiveRH(float fovXRad, float aspect, float nearZ, float farZ,
                      bool homogeneousDepth) {
    Mat4 p;
    std::memset(p.m, 0, sizeof(p.m));
    const float f = 1.0f / std::tan(fovXRad * 0.5f);
    p.m[0] = f;
    p.m[5] = f * aspect;
    p.m[11] = -1.0f;
    if (homogeneousDepth) {
        p.m[10] = -(farZ + nearZ) / (farZ - nearZ);
        p.m[14] = -(2.0f * farZ * nearZ) / (farZ - nearZ);
    } else {
        p.m[10] = -farZ / (farZ - nearZ);
        p.m[14] = -(nearZ * farZ) / (farZ - nearZ);
    }
    return p;
}

Mat4 matOrthoRH(float left, float right, float bottom, float top,
                float nearZ, float farZ, bool homogeneousDepth) {
    Mat4 m = matIdentity();
    std::memset(m.m, 0, sizeof(m.m));
    const float aa = 2.0f / (right - left);
    const float bb = 2.0f / (top - bottom);
    const float cc = (homogeneousDepth ? 2.0f : 1.0f) / (farZ - nearZ);
    const float dd = (left + right) / (left - right);
    const float ee = (top + bottom) / (bottom - top);
    const float ff = homogeneousDepth ? (nearZ + farZ) / (nearZ - farZ)
                                      : nearZ / (nearZ - farZ);
    m.m[0] = aa;
    m.m[5] = bb;
    m.m[10] = -cc;
    m.m[12] = dd;
    m.m[13] = ee;
    m.m[14] = ff;
    m.m[15] = 1.0f;
    return m;
}

inline void normalize3(float& x, float& y, float& z) {
    const float len = std::sqrt(x*x + y*y + z*z);
    if (len > 1e-12f) { x /= len; y /= len; z /= len; }
}

// ---------------------------------------------------------------------------
// Deterministic procedural noise (tileable value noise / fbm)
// ---------------------------------------------------------------------------

inline uint32_t hashU32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352dU;
    x ^= x >> 15; x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

inline float hash2(int x, int y, uint32_t seed) {
    uint32_t h = static_cast<uint32_t>(x) * 0x9e3779b1U ^
                 static_cast<uint32_t>(y) * 0x85ebca6bU ^ seed;
    return static_cast<float>(hashU32(h) & 0x00ffffffU) / 16777215.0f;
}

inline float smooth01(float t) { return t * t * (3.0f - 2.0f * t); }

float valueNoise(float x, float y, int period, uint32_t seed) {
    const int xi = static_cast<int>(std::floor(x));
    const int yi = static_cast<int>(std::floor(y));
    const float fx = x - static_cast<float>(xi);
    const float fy = y - static_cast<float>(yi);
    auto wrap = [period](int v) {
        v %= period;
        return v < 0 ? v + period : v;
    };
    const float a = hash2(wrap(xi),     wrap(yi),     seed);
    const float b = hash2(wrap(xi + 1), wrap(yi),     seed);
    const float c = hash2(wrap(xi),     wrap(yi + 1), seed);
    const float d = hash2(wrap(xi + 1), wrap(yi + 1), seed);
    const float u = smooth01(fx);
    const float v = smooth01(fy);
    return (a + (b - a) * u) * (1.0f - v) + (c + (d - c) * u) * v;
}

float fbm(float u, float v, int basePeriod, int octaves, uint32_t seed) {
    float sum = 0.0f;
    float amp = 0.5f;
    float norm = 0.0f;
    int period = basePeriod;
    for (int i = 0; i < octaves; ++i) {
        sum += amp * valueNoise(u * static_cast<float>(period),
                                v * static_cast<float>(period), period, seed + 101U * i);
        norm += amp;
        amp *= 0.5f;
        period *= 2;
    }
    return sum / norm;
}

inline float clampf(float v, float lo, float hi) {
    return std::max(lo, std::min(hi, v));
}

inline float smoothstepf(float edge0, float edge1, float x) {
    const float t = clampf((x - edge0) / (edge1 - edge0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// Polynomial smooth maximum (Inigo Quilez). Gives a meniscus-like fillet where
// angular aggregate meets softer bitumen mastic instead of hard CSG creases.
inline float smaxf(float a, float b, float k) {
    const float h = clampf(0.5f + 0.5f * (a - b) / k, 0.0f, 1.0f);
    return a * h + b * (1.0f - h) + k * h * (1.0f - h);
}

template <typename Fn>
void parallelFor(int count, Fn&& fn) {
    const unsigned hw = std::thread::hardware_concurrency();
    const int threads = std::max(1, std::min(count, static_cast<int>(hw == 0 ? 4 : hw)));
    if (threads <= 1) {
        for (int i = 0; i < count; ++i) fn(i);
        return;
    }
    std::atomic<int> next{0};
    std::vector<std::thread> pool;
    pool.reserve(threads);
    for (int t = 0; t < threads; ++t) {
        pool.emplace_back([&]() {
            for (;;) {
                const int i = next.fetch_add(1);
                if (i >= count) break;
                fn(i);
            }
        });
    }
    for (auto& th : pool) th.join();
}

// ---------------------------------------------------------------------------
// Physically scaled procedural asphalt synthesis
//
// Asphalt concrete (AC / SMA) is a dense packing of angular crushed mineral
// aggregate (2-13 mm) partially coated by bitumen binder and mastic, with
// interstitial air voids. Unlike smooth Voronoi domes or meandering fbm ridges,
// crushed aggregate has straight fracture edges, flat tilted cleavage faces and
// narrow mortar joints. We model that explicitly:
//   - precomputed periodic Voronoi site grids with exact half-plane bisector
//     distance -> polygonal stones with crisp straight fracture edges;
//   - per-stone cleavage plane tilt + beveled top -> faceted rock normals;
//   - two aggregate gradation classes (AC-13 ~11 mm chips over ~5.6 mm medium
//     matrix at the default 1.6 m tile) packed with smooth maximum + mastic;
//   - per-stone basalt/granite/quartz mineral palette with partial bitumen
//     coating, cleavage-face roughness contrast and interstitial air voids;
//   - albedo calibrated to measured asphalt reflectance (~0.06-0.09 linear
//     albedo mean; bitumen ~0.03-0.04, mineral faces ~0.05-0.38).
// ---------------------------------------------------------------------------

struct VoronoiSites {
    int period = 1;
    std::vector<float> jx, jy;
    std::vector<float> r0, r1, r2;
    std::vector<float> tiltX, tiltY;

    void init(int p, uint32_t seed) {
        period = p;
        const size_t n = static_cast<size_t>(p) * p;
        jx.resize(n); jy.resize(n);
        r0.resize(n); r1.resize(n); r2.resize(n);
        tiltX.resize(n); tiltY.resize(n);
        parallelFor(p, [&](int y) {
            for (int x = 0; x < p; ++x) {
                const size_t i = static_cast<size_t>(y) * p + x;
                // Keep sites inside [0.08, 0.92] of their cell for strong irregularity.
                jx[i] = 0.08f + 0.84f * hash2(x, y, seed + 1U);
                jy[i] = 0.08f + 0.84f * hash2(x, y, seed + 2U);
                r0[i] = hash2(x, y, seed + 3U);
                r1[i] = hash2(x, y, seed + 4U);
                r2[i] = hash2(x, y, seed + 5U);
                tiltX[i] = (hash2(x, y, seed + 6U) * 2.0f - 1.0f) * 0.55f;
                tiltY[i] = (hash2(x, y, seed + 7U) * 2.0f - 1.0f) * 0.55f;
            }
        });
    }
};

struct StoneSample {
    float height;   // profile height in [0, 1]
    float edge;     // distance to polygon edge (cell units)
    float r0, r1, r2;
    float vx, vy;   // position relative to site center (cell units)
    float top;      // plateau coverage mask (1 on cleavage face, 0 in mortar joint)
};

// Evaluates one stone layer at periodic UV (u, v) in [0, 1).
StoneSample sampleStoneLayer(const VoronoiSites& g, float u, float v) {
    const float pf = static_cast<float>(g.period);
    const float gx = u * pf, gy = v * pf;
    const int ix = static_cast<int>(std::floor(gx));
    const int iy = static_cast<int>(std::floor(gy));

    float bestD2 = 1e9f, bestSx = 0.0f, bestSy = 0.0f, bestVx = 0.0f, bestVy = 0.0f;
    int bestWx = 0, bestWy = 0, bestCx = 0, bestCy = 0;
    const int P = g.period;
    auto wrap = [P](int a) { return ((a % P) + P) % P; };

    for (int oy = -1; oy <= 1; ++oy) {
        for (int ox = -1; ox <= 1; ++ox) {
            const int cx = ix + ox, cy = iy + oy;
            const int wx = wrap(cx), wy = wrap(cy);
            const size_t idx = static_cast<size_t>(wy) * P + wx;
            const float sx = static_cast<float>(cx) + g.jx[idx];
            const float sy = static_cast<float>(cy) + g.jy[idx];
            const float vx = gx - sx, vy = gy - sy;
            const float d2 = vx * vx + vy * vy;
            if (d2 < bestD2) {
                bestD2 = d2;
                bestSx = sx; bestSy = sy;
                bestVx = vx; bestVy = vy;
                bestWx = wx; bestWy = wy;
                bestCx = cx; bestCy = cy;
            }
        }
    }

    // Exact distance to the nearest perpendicular-bisector half-plane (Quilez 2013).
    float edge = 1e9f;
    for (int oy = -1; oy <= 1; ++oy) {
        for (int ox = -1; ox <= 1; ++ox) {
            const int cx = bestCx + ox, cy = bestCy + oy;
            if (cx == bestCx && cy == bestCy) continue;
            const size_t idx = static_cast<size_t>(wrap(cy)) * P + wrap(cx);
            const float sx2 = static_cast<float>(cx) + g.jx[idx];
            const float sy2 = static_cast<float>(cy) + g.jy[idx];
            const float rx = sx2 - bestSx, ry = sy2 - bestSy;
            const float len = std::sqrt(rx * rx + ry * ry);
            if (len > 1e-5f) {
                const float d = 0.5f * len - (bestVx * rx + bestVy * ry) / len;
                edge = std::min(edge, d);
            }
        }
    }

    const size_t bi = static_cast<size_t>(bestWy) * P + bestWx;
    const float r0 = g.r0[bi], r1 = g.r1[bi], r2 = g.r2[bi];

    // Mortar joint gap + beveled fracture rim + tilted cleavage plateau.
    const float margin = 0.055f + 0.085f * r2;
    const float bw = 0.09f + 0.08f * r1;
    const float lin = clampf((edge - margin) / bw, 0.0f, 1.0f);
    const float smooth = lin * lin * (3.0f - 2.0f * lin);
    const float profile = 0.4f * lin + 0.6f * smooth;

    const float peak = 0.70f + 0.30f * r0;
    const float tilt = bestVx * g.tiltX[bi] + bestVy * g.tiltY[bi];
    const float hStone = clampf(profile * (peak + tilt * profile), 0.0f, 1.0f);

    StoneSample s;
    s.height = hStone;
    s.edge = edge;
    s.r0 = r0; s.r1 = r1; s.r2 = r2;
    s.vx = bestVx; s.vy = bestVy;
    s.top = lin;
    return s;
}

inline float linearToSrgb(float c) {
    c = clampf(c, 0.0f, 1.0f);
    return c <= 0.0031308f ? 12.92f * c : 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f;
}

inline float srgbToLinear(float c) {
    c = clampf(c, 0.0f, 1.0f);
    return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
}

float sampleTileBilinear(const std::vector<float>& arr, int S, float u, float v) {
    const float x = u * S - 0.5f, y = v * S - 0.5f;
    const int x0 = static_cast<int>(std::floor(x)), y0 = static_cast<int>(std::floor(y));
    const float fx = x - x0, fy = y - y0;
    auto wrap = [S](int a) { return ((a % S) + S) % S; };
    const int xa = wrap(x0), xb = wrap(x0 + 1);
    const int ya = wrap(y0), yb = wrap(y0 + 1);
    const float v00 = arr[static_cast<size_t>(ya) * S + xa];
    const float v10 = arr[static_cast<size_t>(ya) * S + xb];
    const float v01 = arr[static_cast<size_t>(yb) * S + xa];
    const float v11 = arr[static_cast<size_t>(yb) * S + xb];
    return (v00 + (v10 - v00) * fx) * (1.0f - fy) + (v01 + (v11 - v01) * fx) * fy;
}

// Separable wrapped box blur (used for multi-scale cavity AO).
void boxBlurWrapped(const std::vector<float>& src, std::vector<float>& dst,
                    int N, int radius, std::vector<float>& tmp) {
    tmp.resize(static_cast<size_t>(N) * N);
    dst.resize(static_cast<size_t>(N) * N);
    const float inv = 1.0f / static_cast<float>(2 * radius + 1);

    parallelFor(N, [&](int y) {
        const size_t row = static_cast<size_t>(y) * N;
        float sum = 0.0f;
        for (int k = -radius; k <= radius; ++k) {
            int xx = ((k % N) + N) % N;
            sum += src[row + xx];
        }
        for (int x = 0; x < N; ++x) {
            tmp[row + x] = sum * inv;
            const int xAdd = ((x + radius + 1) % N);
            const int xSub = (((x - radius) % N) + N) % N;
            sum += src[row + xAdd] - src[row + xSub];
        }
    });
    parallelFor(N, [&](int x) {
        float sum = 0.0f;
        for (int k = -radius; k <= radius; ++k) {
            const int yy = ((k % N) + N) % N;
            sum += tmp[static_cast<size_t>(yy) * N + x];
        }
        for (int y = 0; y < N; ++y) {
            dst[static_cast<size_t>(y) * N + x] = sum * inv;
            const int yAdd = ((y + radius + 1) % N);
            const int ySub = (((y - radius) % N) + N) % N;
            sum += tmp[static_cast<size_t>(yAdd) * N + x] - tmp[static_cast<size_t>(ySub) * N + x];
        }
    });
}

// Mineral linear albedo palette: cool dark basalt, warm iron-stained granite,
// neutral gray granodiorite and sparse bright quartz/feldspar cleavage faces
// (the latter are what flash as micro-facet glints under direct sun).
inline void mineralColor(float r0, float r1, float r2, float& outR, float& outG, float& outB) {
    float lum = 0.078f + 0.17f * std::pow(r0, 1.55f);
    if (r0 > 0.92f) lum += 0.14f * r1;
    if (r0 < 0.16f) lum *= 0.72f;
    const float warm = (r1 - 0.5f) * 2.0f;                 // + = iron-stained, - = basaltic
    const float quartz = smoothstepf(0.90f, 0.97f, r2);
    const float cool = 1.0f - smoothstepf(0.10f, 0.32f, r0);
    outR = lum * (1.0f + 0.11f * warm + 0.03f * quartz - 0.03f * cool);
    outG = lum * (1.0f + 0.01f * warm + 0.005f * quartz);
    outB = lum * (1.0f - 0.10f * warm - 0.02f * quartz + 0.055f * cool);
}

void makeAsphaltMaps(uint32_t N, float tileMeters, float parallaxDepthM, uint32_t seed,
                     std::vector<uint8_t>& albedoRGBA,
                     std::vector<uint8_t>& normalRGBA,
                     std::vector<uint8_t>& surfaceRGBA) {
    const size_t count = static_cast<size_t>(N) * N;
    std::vector<float> height(count), stoneMaskArr(count), minRArr(count), minGArr(count),
        minBArr(count), stoneRoughArr(count), exposureArr(count), voidArr(count);

    // AC-13 class aggregate (~11 mm nominal pitch at 1.6 m tile) over a medium
    // aggregate / sand matrix (~5.6 mm pitch), embedded in bitumen mastic.
    VoronoiSites coarseSites, mediumSites;
    coarseSites.init(144, seed + 100U);
    mediumSites.init(288, seed + 200U);

    // Precompute low/mid frequency fields at Nyquist-safe grids to keep 2048^2 fast.
    constexpr int kLowS = 512, kMidS = 1024;
    std::vector<float> lowFbm(kLowS * kLowS), midFbm(kMidS * kMidS);
    parallelFor(kLowS, [&](int y) {
        const float v = (static_cast<float>(y) + 0.5f) / kLowS;
        for (int x = 0; x < kLowS; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / kLowS;
            lowFbm[static_cast<size_t>(y) * kLowS + x] = fbm(u, v, 6, 4, seed + 11U);
        }
    });
    parallelFor(kMidS, [&](int y) {
        const float v = (static_cast<float>(y) + 0.5f) / kMidS;
        for (int x = 0; x < kMidS; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / kMidS;
            midFbm[static_cast<size_t>(y) * kMidS + x] = fbm(u, v, 24, 3, seed + 29U);
        }
    });

    parallelFor(static_cast<int>(N), [&](int yi) {
        const uint32_t y = static_cast<uint32_t>(yi);
        for (uint32_t x = 0; x < N; ++x) {
            const size_t idx = static_cast<size_t>(y) * N + x;
            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(N);
            const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(N);

            const float low = sampleTileBilinear(lowFbm, kLowS, u, v);
            const float mid = sampleTileBilinear(midFbm, kMidS, u, v);

            StoneSample c = sampleStoneLayer(coarseSites, u, v);
            StoneSample m = sampleStoneLayer(mediumSites, u, v);

            // Sub-pixel chipping on fracture edges breaks ruler-straight polygon sides.
            const float chip = valueNoise(u * 640.0f, v * 640.0f, 640, seed + 401U);
            const float grit = valueNoise(u * 1280.0f, v * 1280.0f, 1280, seed + 402U);
            const float sand = 0.6f * valueNoise(u * 384.0f, v * 384.0f, 384, seed + 403U)
                             + 0.4f * valueNoise(u * 768.0f, v * 768.0f, 768, seed + 404U);

            // Slightly perturb edge with chip noise for natural fracture micro-jaggedness.
            const float chipOffset = 0.018f * (chip - 0.5f);
            float h1 = clampf(c.height + chipOffset * c.top, 0.0f, 1.0f) * 0.95f;
            float h2 = clampf(m.height + chipOffset * m.top, 0.0f, 1.0f) * 0.70f;
            if (c.r2 > 0.90f) h1 *= 0.25f; // sparse mastic pockets in coarse field
            if (m.r2 > 0.86f) h2 *= 0.35f;

            const float mastic = 0.19f + 0.10f * low + 0.06f * (mid - 0.5f);
            const float stoneField = smaxf(h2, h1, 0.07f);
            const float packedH = smaxf(mastic, stoneField + 0.04f, 0.06f);

            // Air voids (pinhole pores in bitumen mortar, ~1-3 mm).
            const float voidNoise = valueNoise(u * 320.0f, v * 320.0f, 320, seed + 405U);
            const float voidMask = smoothstepf(0.70f, 0.86f, voidNoise) * (1.0f - 0.5f * stoneField);

            const float h = clampf(packedH + 0.04f * (sand - 0.5f) + 0.025f * (grit - 0.5f)
                                   - 0.11f * voidMask, 0.0f, 1.0f);
            height[idx] = h;
            voidArr[idx] = voidMask;

            const float sm = clampf((stoneField + 0.04f - mastic) * 6.5f, 0.0f, 1.0f);
            stoneMaskArr[idx] = sm;

            // Mottled bitumen coating: clean exposed cleavage faces next to
            // smothered stones and binder-rich joints avoid a uniform look.
            const float coatNoise = valueNoise(u * 256.0f, v * 256.0f, 256, seed + 406U);
            const float coat = clampf(0.58f * chip + 0.42f * coatNoise, 0.0f, 1.0f);
            const float exposure = clampf(sm * (0.42f + 0.72f * smoothstepf(0.20f, 0.80f, coat)),
                                          0.0f, 1.0f);
            exposureArr[idx] = exposure;

            const float domCoarse = clampf((h1 - h2) * 8.0f + 0.5f, 0.0f, 1.0f);
            float cr = 0.0f, cg = 0.0f, cb = 0.0f;
            float mr = 0.0f, mg = 0.0f, mb = 0.0f;
            mineralColor(c.r0, c.r1, c.r2, cr, cg, cb);
            mineralColor(m.r0, m.r1, m.r2, mr, mg, mb);
            // The medium matrix is dustier and slightly lighter than coarse chips.
            mr *= 1.04f; mg *= 1.04f; mb *= 1.04f;
            minRArr[idx] = cr * domCoarse + mr * (1.0f - domCoarse);
            minGArr[idx] = cg * domCoarse + mg * (1.0f - domCoarse);
            minBArr[idx] = cb * domCoarse + mb * (1.0f - domCoarse);

            // Bitumen film over stone is glossy; exposed mineral faces are matte
            // except quartz cleavage, which is smoother and catches glints.
            const float quartzC = smoothstepf(0.90f, 0.97f, c.r2);
            const float quartzM = smoothstepf(0.90f, 0.97f, m.r2);
            const float stoneR1 = 0.66f + 0.22f * c.r1 - 0.10f * quartzC;
            const float stoneRm = 0.67f + 0.22f * m.r1 - 0.10f * quartzM;
            const float stoneR = stoneRm * (1.0f - domCoarse) + stoneR1 * domCoarse;
            const float bitR = 0.64f + 0.09f * (mid - 0.5f);
            stoneRoughArr[idx] = bitR * (1.0f - exposure) + clampf(stoneR, 0.55f, 0.93f) * exposure
                               + 0.05f * (grit - 0.5f) + 0.07f * voidMask;
        }
    });

    // Multi-radius cavity ambient occlusion from local height deficits (sky-view solid angle).
    std::vector<float> b1, b2, b3, tmp;
    boxBlurWrapped(height, b1, static_cast<int>(N), std::max(1, static_cast<int>(N) / 1024), tmp);
    boxBlurWrapped(height, b2, static_cast<int>(N), std::max(2, static_cast<int>(N) / 256), tmp);
    boxBlurWrapped(height, b3, static_cast<int>(N), std::max(4, static_cast<int>(N) / 64), tmp);

    albedoRGBA.resize(count * 4);
    normalRGBA.resize(count * 4);
    surfaceRGBA.resize(count * 4);

    const float texelM = tileMeters / static_cast<float>(N);
    const auto wrapN = [N](int a) { return static_cast<uint32_t>(((a % static_cast<int>(N)) + static_cast<int>(N)) % static_cast<int>(N)); };

    parallelFor(static_cast<int>(N), [&](int yi) {
        const uint32_t y = static_cast<uint32_t>(yi);
        for (uint32_t x = 0; x < N; ++x) {
            const size_t idx = static_cast<size_t>(y) * N + x;
            const float h = height[idx];
            const float sm = stoneMaskArr[idx];
            const float exposure = exposureArr[idx];
            const float voidMask = voidArr[idx];

            // Bitumen binder is blackish warm-neutral; mineral chips carry their
            // own basalt/granite/quartz color. Weathered asphalt target mean solar
            // albedo ~0.08 linear (RoadSurf default 0.10, FSDS ~0.065).
            const float bitLum = 0.030f + 0.014f * exposure; // thin binder film is slightly lighter
            const float poreDarken = 1.0f - 0.56f * voidMask;
            const float rLin = (bitLum * 1.04f * (1.0f - exposure) + minRArr[idx] * exposure) * poreDarken;
            const float gLin = (bitLum * (1.0f - exposure) + minGArr[idx] * exposure) * poreDarken;
            const float bLin = (bitLum * 0.97f * (1.0f - exposure) + minBArr[idx] * exposure) * poreDarken;

            albedoRGBA[idx * 4 + 0] = static_cast<uint8_t>(linearToSrgb(rLin) * 255.0f + 0.5f);
            albedoRGBA[idx * 4 + 1] = static_cast<uint8_t>(linearToSrgb(gLin) * 255.0f + 0.5f);
            albedoRGBA[idx * 4 + 2] = static_cast<uint8_t>(linearToSrgb(bLin) * 255.0f + 0.5f);
            albedoRGBA[idx * 4 + 3] = static_cast<uint8_t>(clampf(h, 0.0f, 1.0f) * 255.0f + 0.5f);

            // Physically scaled height gradient: dz/dx_world from physical height depth.
            const float hxp = height[static_cast<size_t>(y) * N + wrapN(static_cast<int>(x) + 1)];
            const float hxn = height[static_cast<size_t>(y) * N + wrapN(static_cast<int>(x) - 1)];
            const float hyp = height[static_cast<size_t>(wrapN(static_cast<int>(y) + 1)) * N + x];
            const float hyn = height[static_cast<size_t>(wrapN(static_cast<int>(y) - 1)) * N + x];
            const float dhdx = (hxp - hxn) * parallaxDepthM / (2.0f * texelM);
            const float dhdy = (hyp - hyn) * parallaxDepthM / (2.0f * texelM);
            float nx = -dhdx, ny = -dhdy, nz = 1.0f;
            normalize3(nx, ny, nz);

            const float deficit = std::max(0.0f, b1[idx] - h) * 1.5f
                                + std::max(0.0f, b2[idx] - h) * 1.1f
                                + std::max(0.0f, b3[idx] - h) * 0.7f;
            const float ao = clampf(1.0f - deficit, 0.28f, 1.0f);

            normalRGBA[idx * 4 + 0] = static_cast<uint8_t>(clampf(nx * 0.5f + 0.5f, 0.0f, 1.0f) * 255.0f + 0.5f);
            normalRGBA[idx * 4 + 1] = static_cast<uint8_t>(clampf(ny * 0.5f + 0.5f, 0.0f, 1.0f) * 255.0f + 0.5f);
            normalRGBA[idx * 4 + 2] = static_cast<uint8_t>(clampf(nz * 0.5f + 0.5f, 0.0f, 1.0f) * 255.0f + 0.5f);
            normalRGBA[idx * 4 + 3] = static_cast<uint8_t>(ao * 255.0f + 0.5f);

            const float rough = clampf(stoneRoughArr[idx], 0.42f, 0.97f);
            // Dielectric F0: bitumen (~1.53 IOR -> F0~0.044) vs dusty stone (~0.040-0.044).
            // Encoded as (F0 - 0.03) / 0.04 so shader reconstructs F0 = 0.03 + 0.04*G.
            const float f0 = 0.041f + 0.005f * (1.0f - exposure);
            const float porosity = clampf(0.22f + 0.65f * voidMask + 0.30f * (1.0f - sm), 0.0f, 1.0f);
            surfaceRGBA[idx * 4 + 0] = static_cast<uint8_t>(rough * 255.0f + 0.5f);
            surfaceRGBA[idx * 4 + 1] = static_cast<uint8_t>(clampf((f0 - 0.03f) / 0.04f, 0.0f, 1.0f) * 255.0f + 0.5f);
            surfaceRGBA[idx * 4 + 2] = static_cast<uint8_t>(sm * 255.0f + 0.5f);
            surfaceRGBA[idx * 4 + 3] = static_cast<uint8_t>(porosity * 255.0f + 0.5f);
        }
    });
}

// ---------------------------------------------------------------------------
// Mip chain generation with Toksvig normal-variance roughness & linear-space albedo
// ---------------------------------------------------------------------------

void buildGroundMipChains(uint32_t N,
                          const std::vector<uint8_t>& albedoBase,
                          const std::vector<uint8_t>& normalBase,
                          const std::vector<uint8_t>& surfaceBase,
                          std::vector<uint8_t>& albedoPacked,
                          std::vector<uint8_t>& normalPacked,
                          std::vector<uint8_t>& surfacePacked,
                          int& levelsOut) {
    albedoPacked.clear();
    normalPacked.clear();
    surfacePacked.clear();

    std::vector<uint8_t> albedo = albedoBase;
    std::vector<uint8_t> normal = normalBase;
    std::vector<uint8_t> surface = surfaceBase;
    uint32_t w = N, h = N;
    levelsOut = 0;
    for (uint32_t s = N; s > 0; s >>= 1) ++levelsOut;

    for (int level = 0; level < levelsOut; ++level) {
        albedoPacked.insert(albedoPacked.end(), albedo.begin(), albedo.end());
        normalPacked.insert(normalPacked.end(), normal.begin(), normal.end());
        surfacePacked.insert(surfacePacked.end(), surface.begin(), surface.end());

        if (w <= 1 || h <= 1) break;
        const uint32_t nw = w / 2, nh = h / 2;
        std::vector<uint8_t> na(static_cast<size_t>(nw) * nh * 4);
        std::vector<uint8_t> nn(static_cast<size_t>(nw) * nh * 4);
        std::vector<uint8_t> ns(static_cast<size_t>(nw) * nh * 4);

        for (uint32_t y = 0; y < nh; ++y) {
            for (uint32_t x = 0; x < nw; ++x) {
                float linR = 0.0f, linG = 0.0f, linB = 0.0f;
                float nxSum = 0.0f, nySum = 0.0f, nzSum = 0.0f;
                float sAcc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float r2Sum = 0.0f;
                uint32_t aAcc = 0;
                for (uint32_t oy = 0; oy < 2; ++oy) {
                    for (uint32_t ox = 0; ox < 2; ++ox) {
                        const uint32_t sx = std::min(w - 1, x * 2 + ox);
                        const uint32_t sy = std::min(h - 1, y * 2 + oy);
                        const size_t si = (static_cast<size_t>(sy) * w + sx) * 4;

                        // sRGB albedo filtered in linear light; alpha is linear height.
                        linR += srgbToLinear(albedo[si + 0] / 255.0f);
                        linG += srgbToLinear(albedo[si + 1] / 255.0f);
                        linB += srgbToLinear(albedo[si + 2] / 255.0f);
                        aAcc += albedo[si + 3];

                        // Unit-length tangent normals before averaging (Toksvig 2004).
                        float nx = normal[si + 0] / 255.0f * 2.0f - 1.0f;
                        float ny = normal[si + 1] / 255.0f * 2.0f - 1.0f;
                        float nz = normal[si + 2] / 255.0f * 2.0f - 1.0f;
                        const float invL = 1.0f / std::sqrt(nx * nx + ny * ny + nz * nz + 1e-12f);
                        nxSum += nx * invL; nySum += ny * invL; nzSum += nz * invL;

                        const float r = surface[si + 0] / 255.0f;
                        r2Sum += r * r;
                        for (int c = 0; c < 4; ++c) sAcc[c] += surface[si + c];
                    }
                }

                const size_t di = (static_cast<size_t>(y) * nw + x) * 4;
                na[di + 0] = static_cast<uint8_t>(linearToSrgb(linR * 0.25f) * 255.0f + 0.5f);
                na[di + 1] = static_cast<uint8_t>(linearToSrgb(linG * 0.25f) * 255.0f + 0.5f);
                na[di + 2] = static_cast<uint8_t>(linearToSrgb(linB * 0.25f) * 255.0f + 0.5f);
                na[di + 3] = static_cast<uint8_t>(aAcc / 4);

                // Mean vector length measures normal variance over the footprint.
                const float avgLen = std::sqrt(nxSum * nxSum + nySum * nySum + nzSum * nzSum) * 0.25f;
                const float inv = 1.0f / std::max(avgLen * 4.0f, 1e-6f);
                const float mnx = nxSum * inv, mny = nySum * inv, mnz = nzSum * inv;
                nn[di + 0] = static_cast<uint8_t>(clampf(mnx * 0.5f + 0.5f, 0.0f, 1.0f) * 255.0f + 0.5f);
                nn[di + 1] = static_cast<uint8_t>(clampf(mny * 0.5f + 0.5f, 0.0f, 1.0f) * 255.0f + 0.5f);
                nn[di + 2] = static_cast<uint8_t>(clampf(mnz * 0.5f + 0.5f, 0.0f, 1.0f) * 255.0f + 0.5f);
                uint32_t aoSum = 0;
                for (uint32_t oy = 0; oy < 2; ++oy)
                    for (uint32_t ox = 0; ox < 2; ++ox)
                        aoSum += normal[(static_cast<size_t>(std::min(h - 1, y * 2 + oy)) * w +
                                         std::min(w - 1, x * 2 + ox)) * 4 + 3];
                nn[di + 3] = static_cast<uint8_t>(aoSum / 4);

                // Fold unresolved normal spread into roughness variance (Toksvig -> GGX).
                // A restrained fold avoids over-roughening distant mips into flat matte.
                const float sigma2 = std::min(0.45f, std::max(0.0f, 1.0f - avgLen) / std::max(avgLen, 1e-3f));
                const float r2 = clampf(r2Sum * 0.25f + 0.28f * sigma2, 0.0f, 1.0f);
                ns[di + 0] = static_cast<uint8_t>(std::sqrt(r2) * 255.0f + 0.5f);
                for (int c = 1; c < 4; ++c) ns[di + c] = static_cast<uint8_t>(sAcc[c] * 0.25f + 0.5f);
            }
        }
        albedo.swap(na);
        normal.swap(nn);
        surface.swap(ns);
        w = nw; h = nh;
    }
}

// ---------------------------------------------------------------------------
// Optional external PBR texture loading (decoded with bimg, resized to N x N)
// ---------------------------------------------------------------------------

bool loadExternalImage(const std::string& path, uint32_t& w, uint32_t& h, std::vector<uint8_t>& rgba) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (bytes.empty()) return false;

    bx::DefaultAllocator alloc;
    bx::Error err;
    bimg::ImageContainer* img = bimg::imageParse(
        &alloc, bytes.data(), static_cast<uint32_t>(bytes.size()),
        bimg::TextureFormat::RGBA8, &err);
    if (img == nullptr) return false;

    const bool ok = !img->m_cubeMap && img->m_numLayers <= 1 &&
                    img->m_width > 0 && img->m_height > 0 &&
                    img->m_format == bimg::TextureFormat::RGBA8 && img->m_data != nullptr;
    if (ok) {
        w = img->m_width;
        h = img->m_height;
        const uint8_t* srcPtr = static_cast<const uint8_t*>(img->m_data);
        rgba.assign(srcPtr, srcPtr + static_cast<size_t>(w) * h * 4);
    }
    bimg::imageFree(img);
    return ok;
}

void resampleRGBA8Wrap(const std::vector<uint8_t>& src, uint32_t sw, uint32_t sh,
                       uint32_t N, std::vector<uint8_t>& dst) {
    dst.assign(static_cast<size_t>(N) * N * 4, 0);
    parallelFor(static_cast<int>(N), [&](int yi) {
        const float v = ((static_cast<float>(yi) + 0.5f) * static_cast<float>(sh)) / static_cast<float>(N) - 0.5f;
        const int y0 = static_cast<int>(std::floor(v));
        const float fy = v - y0;
        const uint32_t ya = static_cast<uint32_t>(((y0 % static_cast<int>(sh)) + static_cast<int>(sh)) % static_cast<int>(sh));
        const uint32_t yb = static_cast<uint32_t>(((y0 + 1) % static_cast<int>(sh) + static_cast<int>(sh)) % static_cast<int>(sh));
        for (uint32_t x = 0; x < N; ++x) {
            const float u = ((static_cast<float>(x) + 0.5f) * static_cast<float>(sw)) / static_cast<float>(N) - 0.5f;
            const int x0 = static_cast<int>(std::floor(u));
            const float fx = u - x0;
            const uint32_t xa = static_cast<uint32_t>(((x0 % static_cast<int>(sw)) + static_cast<int>(sw)) % static_cast<int>(sw));
            const uint32_t xb = static_cast<uint32_t>(((x0 + 1) % static_cast<int>(sw) + static_cast<int>(sw)) % static_cast<int>(sw));
            const size_t i00 = (static_cast<size_t>(ya) * sw + xa) * 4;
            const size_t i10 = (static_cast<size_t>(ya) * sw + xb) * 4;
            const size_t i01 = (static_cast<size_t>(yb) * sw + xa) * 4;
            const size_t i11 = (static_cast<size_t>(yb) * sw + xb) * 4;
            const size_t di = (static_cast<size_t>(yi) * N + x) * 4;
            for (int c = 0; c < 4; ++c) {
                const float top = src[i00 + c] * (1.0f - fx) + src[i10 + c] * fx;
                const float bot = src[i01 + c] * (1.0f - fx) + src[i11 + c] * fx;
                dst[di + c] = static_cast<uint8_t>(top * (1.0f - fy) + bot * fy + 0.5f);
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Procedural sky cubemap (Hillaire 2020) — identical to the Filament version
// ---------------------------------------------------------------------------

float kSunDirArr[3] = {0.62f, 0.38f, 0.58f}; // normalized below
const float kRayleighScaleH = 8000.0f;
const float kMieScaleH = 1200.0f;
const float kBetaR[3] = {5.8e-6f, 13.5e-6f, 33.1e-6f};
const float kBetaM[3] = {2.0e-6f, 2.0e-6f, 2.0e-6f};
const float kMieSSA = 0.9f;
const float kSunE[3] = {250.0f, 250.0f, 250.0f};

inline float rayleighPhase(float cosT) {
    return 0.05968f * (1.0f + cosT * cosT);
}

inline float miePhase(float cosT) {
    const float g = 0.76f;
    const float gg = g * g;
    const float t = 1.0f / std::sqrt(1.0f + gg - 2.0f * g * cosT);
    return 0.07958f * (1.0f - gg) * t * t * t;
}

inline float airMass(float cosZenith) {
    return cosZenith > 0.02f ? 1.0f / cosZenith : 30.0f;
}

struct Vec3f { float x, y, z; };

inline Vec3f operator+(Vec3f a, Vec3f b) { return {a.x+b.x, a.y+b.y, a.z+b.z}; }
inline Vec3f operator-(Vec3f a, Vec3f b) { return {a.x-b.x, a.y-b.y, a.z-b.z}; }
inline Vec3f operator*(Vec3f a, float s) { return {a.x*s, a.y*s, a.z*s}; }
inline Vec3f operator*(float s, Vec3f a) { return {a.x*s, a.y*s, a.z*s}; }
inline Vec3f operator*(Vec3f a, Vec3f b) { return {a.x*b.x, a.y*b.y, a.z*b.z}; }

inline Vec3f vexp(Vec3f v) { return {std::exp(v.x), std::exp(v.y), std::exp(v.z)}; }
inline float vdot(Vec3f a, Vec3f b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
inline Vec3f vnorm(Vec3f v) {
    const float l = std::sqrt(vdot(v, v));
    return l > 1e-12f ? Vec3f{v.x/l, v.y/l, v.z/l} : Vec3f{0, 0, 1};
}

Vec3f skyRadiance(Vec3f d) {
    d = vnorm(d);
    const float z = d.z;
    const float cosSun = clampf(vdot(d, {kSunDirArr[0], kSunDirArr[1], kSunDirArr[2]}), -1.0f, 1.0f);

    if (z < -0.05f) {
        return {0.10f, 0.10f, 0.09f};
    }

    const float cosZenith = clampf(z, 0.0f, 1.0f);
    const float air = airMass(cosZenith);
    Vec3f tauR = {kBetaR[0] * kRayleighScaleH * air,
                  kBetaR[1] * kRayleighScaleH * air,
                  kBetaR[2] * kRayleighScaleH * air};
    Vec3f tauM = {kBetaM[0] * kMieScaleH * air,
                  kBetaM[1] * kMieScaleH * air,
                  kBetaM[2] * kMieScaleH * air};

    Vec3f transR = vexp({-tauR.x, -tauR.y, -tauR.z});
    Vec3f transM = vexp({-tauM.x / kMieSSA, -tauM.y / kMieSSA, -tauM.z / kMieSSA});

    const float rPhase = rayleighPhase(cosSun);
    const float mPhase = miePhase(cosSun);
    const Vec3f one{1.0f, 1.0f, 1.0f};

    Vec3f skyCol = Vec3f{kSunE[0], kSunE[1], kSunE[2]} * Vec3f{one.x - transR.x, one.y - transR.y, one.z - transR.z} * rPhase;
    skyCol = skyCol + Vec3f{kSunE[0], kSunE[1], kSunE[2]} *
        Vec3f{one.x - transM.x, one.y - transM.y, one.z - transM.z} * (mPhase * 5.0f);
    skyCol = skyCol + Vec3f{kSunE[0], kSunE[1], kSunE[2]} *
        Vec3f{one.x - transR.x, one.y - transR.y, one.z - transR.z} * 0.045f;

    const float sunElev = clampf(kSunDirArr[2], 0.0f, 1.0f);
    if (sunElev < 0.3f) {
        const float sf = smoothstepf(0.3f, 0.0f, sunElev);
        const Vec3f warm{1.0f, 0.55f - 0.15f * sf, 0.24f - 0.14f * sf};
        skyCol = skyCol * warm + Vec3f{1.0f, 0.45f, 0.18f} * (sf * 0.8f);
    }

    const float sunAngRadius = 0.00465f;
    const float cosSunRadius = std::cos(sunAngRadius);
    if (cosSun >= cosSunRadius) {
        const float edge01 = std::sqrt(clampf((1.0f - cosSun) / (1.0f - cosSunRadius), 0.0f, 1.0f));
        const float limb = std::pow(1.0f - edge01 * edge01, 0.6f);
        const float sunBright = 0.5f * limb;
        skyCol = skyCol * 0.15f + Vec3f{kSunE[0], kSunE[1], kSunE[2]} * sunBright;
    }

    {
        const float inv = 1.0f / (z + 0.22f);
        const float px = d.x * inv * 1.7f + 3.1f;
        const float py = d.y * inv * 1.7f + 1.7f;
        const float cloudField = fbm(px * 0.42f, py * 0.42f, 5, 4, 1201U);
        const float cloud = smoothstepf(0.57f, 0.76f, cloudField) *
                            smoothstepf(0.01f, 0.16f, z);
        const float cloudDetail = fbm(px * 1.1f, py * 1.1f, 4, 3, 1303U);
        const float cloudShade = 0.74f + 0.26f * cloudDetail;
        skyCol = skyCol * (1.0f - 0.65f * cloud) +
                 Vec3f{0.93f, 0.95f, 0.98f} * (cloud * cloudShade * 1.12f);
    }

    return skyCol;
}

Vec3f cubeDirection(int face, float u, float v) {
    switch (face) {
        case 0: return { 1.0f, -v, -u};
        case 1: return {-1.0f, -v,  u};
        case 2: return { u,  1.0f,  v};
        case 3: return { u, -1.0f, -v};
        case 4: return { u, -v,  1.0f};
        default:return {-u, -v, -1.0f};
    }
}

// CPU cubemap with base level RGBA floats per face.
struct CubeMap {
    int size = 0;
    std::array<std::vector<float>, 6> faces;

    void init(int s) {
        size = s;
        for (auto& f : faces) f.assign(static_cast<size_t>(s) * s * 4, 0.0f);
    }

    // Bilinear sample by direction.
    Vec3f sample(Vec3f d) const {
        d = vnorm(d);
        const float ax = std::fabs(d.x), ay = std::fabs(d.y), az = std::fabs(d.z);
        int face;
        float u, v;
        if (ax >= ay && ax >= az) {
            if (d.x > 0.0f) { face = 0; u = -d.z / ax; v = -d.y / ax; }
            else            { face = 1; u =  d.z / ax; v = -d.y / ax; }
        } else if (ay >= az) {
            if (d.y > 0.0f) { face = 2; u = d.x / ay; v =  d.z / ay; }
            else            { face = 3; u = d.x / ay; v = -d.z / ay; }
        } else {
            if (d.z > 0.0f) { face = 4; u =  d.x / az; v = -d.y / az; }
            else            { face = 5; u = -d.x / az; v = -d.y / az; }
        }
        const float S = static_cast<float>(size);
        float fx = clampf((u + 1.0f) * 0.5f * S - 0.5f, 0.0f, S - 1.0f);
        float fy = clampf((v + 1.0f) * 0.5f * S - 0.5f, 0.0f, S - 1.0f);
        const int x0 = static_cast<int>(std::floor(fx));
        const int y0 = static_cast<int>(std::floor(fy));
        const int x1 = std::min(size - 1, x0 + 1);
        const int y1 = std::min(size - 1, y0 + 1);
        const float wx = fx - static_cast<float>(x0);
        const float wy = fy - static_cast<float>(y0);
        const auto& data = faces[face];
        auto fetch = [&](int x, int y) {
            const float* p = &data[(static_cast<size_t>(y) * size + x) * 4];
            return Vec3f{p[0], p[1], p[2]};
        };
        const Vec3f c00 = fetch(x0, y0);
        const Vec3f c10 = fetch(x1, y0);
        const Vec3f c01 = fetch(x0, y1);
        const Vec3f c11 = fetch(x1, y1);
        const Vec3f c0 = c00 * (1.0f - wx) + c10 * wx;
        const Vec3f c1 = c01 * (1.0f - wx) + c11 * wx;
        return c0 * (1.0f - wy) + c1 * wy;
    }
};

void buildSkyCube(CubeMap& cube, int baseSize) {
    cube.init(baseSize);
    parallelFor(6, [&](int face) {
        auto& data = cube.faces[face];
        for (int y = 0; y < baseSize; ++y) {
            const float v = 2.0f * (static_cast<float>(y) + 0.5f) / static_cast<float>(baseSize) - 1.0f;
            for (int x = 0; x < baseSize; ++x) {
                const float u = 2.0f * (static_cast<float>(x) + 0.5f) / static_cast<float>(baseSize) - 1.0f;
                const Vec3f c = skyRadiance(cubeDirection(face, u, v));
                float* p = &data[(static_cast<size_t>(y) * baseSize + x) * 4];
                p[0] = c.x; p[1] = c.y; p[2] = c.z; p[3] = 1.0f;
            }
        }
    });
}

// Tangent basis around a normal (returns T, B).
void makeBasis(Vec3f n, Vec3f& t, Vec3f& b) {
    const Vec3f up = std::fabs(n.z) < 0.99f ? Vec3f{0, 0, 1} : Vec3f{1, 0, 0};
    t = vnorm({up.y * n.z - up.z * n.y,
               up.z * n.x - up.x * n.z,
               up.x * n.y - up.y * n.x});
    b = {n.y * t.z - n.z * t.y,
         n.z * t.x - n.x * t.z,
         n.x * t.y - n.y * t.x};
}

void buildIrradianceCube(const CubeMap& sky, CubeMap& out, int size) {
    out.init(size);
    constexpr int kSamples = 256;
    std::array<Vec3f, kSamples> local;
    for (int i = 0; i < kSamples; ++i) {
        const float u1 = (static_cast<float>(i) + 0.5f) / static_cast<float>(kSamples);
        // Radical inverse base 2 (bit reversal).
        uint32_t bits = static_cast<uint32_t>(i);
        bits = (bits << 16) | (bits >> 16);
        bits = ((bits & 0x00ff00ffU) << 8) | ((bits & 0xff00ff00U) >> 8);
        bits = ((bits & 0x0f0f0f0fU) << 4) | ((bits & 0xf0f0f0f0U) >> 4);
        bits = ((bits & 0x33333333U) << 2) | ((bits & 0xccccccccU) >> 2);
        bits = ((bits & 0x55555555U) << 1) | ((bits & 0xaaaaaaaaU) >> 1);
        const float phi = 2.0f * kPi * static_cast<float>(bits) * 2.3283064365386963e-10f;
        const float r = std::sqrt(u1);
        local[i] = {r * std::cos(phi), r * std::sin(phi), std::sqrt(std::max(0.0f, 1.0f - r * r))};
    }

    parallelFor(6, [&](int face) {
        auto& data = out.faces[face];
        for (int y = 0; y < size; ++y) {
            const float v = 2.0f * (static_cast<float>(y) + 0.5f) / static_cast<float>(size) - 1.0f;
            for (int x = 0; x < size; ++x) {
                const float u = 2.0f * (static_cast<float>(x) + 0.5f) / static_cast<float>(size) - 1.0f;
                const Vec3f n = vnorm(cubeDirection(face, u, v));
                Vec3f t, b;
                makeBasis(n, t, b);
                Vec3f acc{0, 0, 0};
                for (int i = 0; i < kSamples; ++i) {
                    const Vec3f dir = t * local[i].x + b * local[i].y + n * local[i].z;
                    acc = acc + sky.sample(dir);
                }
                const Vec3f e = acc * (kPi / static_cast<float>(kSamples));
                float* p = &data[(static_cast<size_t>(y) * size + x) * 4];
                p[0] = e.x; p[1] = e.y; p[2] = e.z; p[3] = 1.0f;
            }
        }
    });
}

void buildBRDFLUT(int size, std::vector<float>& outRGBA) {
    outRGBA.assign(static_cast<size_t>(size) * size * 4, 0.0f);
    constexpr int kSamples = 256;
    parallelFor(size, [&](int yi) {
        const float roughness = (static_cast<float>(yi) + 0.5f) / static_cast<float>(size);
        const float a = roughness * roughness;
        const float a2 = a * a;
        for (int xi = 0; xi < size; ++xi) {
            const float NoV = (static_cast<float>(xi) + 0.5f) / static_cast<float>(size);
            const float vx = std::sqrt(std::max(0.0f, 1.0f - NoV * NoV));
            const Vec3f V{vx, 0.0f, NoV};
            float A = 0.0f, B = 0.0f;
            for (int i = 0; i < kSamples; ++i) {
                uint32_t bits = static_cast<uint32_t>(i);
                bits = (bits << 16) | (bits >> 16);
                bits = ((bits & 0x00ff00ffU) << 8) | ((bits & 0xff00ff00U) >> 8);
                bits = ((bits & 0x0f0f0f0fU) << 4) | ((bits & 0xf0f0f0f0U) >> 4);
                bits = ((bits & 0x33333333U) << 2) | ((bits & 0xccccccccU) >> 2);
                bits = ((bits & 0x55555555U) << 1) | ((bits & 0xaaaaaaaaU) >> 1);
                const float xi0 = static_cast<float>(bits) * 2.3283064365386963e-10f;
                const float xi1 = (static_cast<float>(i) + 0.5f) / static_cast<float>(kSamples);
                const float phi = 2.0f * kPi * xi0;
                const float cosTheta = std::sqrt((1.0f - xi1) / (1.0f + (a2 - 1.0f) * xi1));
                const float sinTheta = std::sqrt(std::max(0.0f, 1.0f - cosTheta * cosTheta));
                const Vec3f H{sinTheta * std::cos(phi), sinTheta * std::sin(phi), cosTheta};
                const float VdotH = V.x * H.x + V.y * H.y + V.z * H.z;
                const Vec3f L{2.0f * VdotH * H.x - V.x,
                              2.0f * VdotH * H.y - V.y,
                              2.0f * VdotH * H.z - V.z};
                if (L.z > 0.0f) {
                    const float NoL = L.z;
                    const float NoH = H.z;
                    const float k = a * 0.5f;
                    const float G1V = NoV / (NoV * (1.0f - k) + k);
                    const float G1L = NoL / (NoL * (1.0f - k) + k);
                    const float GVis = G1V * G1L * VdotH / std::max(NoH * NoV, 1e-5f);
                    const float Fc = std::pow(1.0f - VdotH, 5.0f);
                    A += (1.0f - Fc) * GVis;
                    B += Fc * GVis;
                }
            }
            float* p = &outRGBA[(static_cast<size_t>(yi) * size + xi) * 4];
            p[0] = A / static_cast<float>(kSamples);
            p[1] = B / static_cast<float>(kSamples);
            p[2] = 0.0f;
            p[3] = 1.0f;
        }
    });
}

// ---------------------------------------------------------------------------
// Texture upload helpers
// ---------------------------------------------------------------------------

inline void appendHalfRGBA(std::vector<uint16_t>& dst, const std::vector<float>& rgba) {
    const size_t n = rgba.size() / 4;
    const size_t base = dst.size();
    dst.resize(base + n * 4);
    for (size_t i = 0; i < n; ++i) {
        dst[base + i * 4 + 0] = bx::halfFromFloat(rgba[i * 4 + 0]);
        dst[base + i * 4 + 1] = bx::halfFromFloat(rgba[i * 4 + 1]);
        dst[base + i * 4 + 2] = bx::halfFromFloat(rgba[i * 4 + 2]);
        dst[base + i * 4 + 3] = bx::halfFromFloat(rgba[i * 4 + 3]);
    }
}

bgfx::TextureHandle createCubeTextureFromMips(
    int baseSize, int numLevels,
    const std::array<std::vector<std::vector<float>>, 6>& faceMips,
    uint64_t flags, bool hasMips) {
    std::vector<uint16_t> mem;
    const int levels = hasMips ? numLevels : 1;
    // Raw cube texture memory layout: for each face, all mip levels contiguous.
    for (int face = 0; face < 6; ++face) {
        for (int level = 0; level < levels; ++level) {
            appendHalfRGBA(mem, faceMips[face][level]);
        }
    }
    if (hasMips) {
        flags |= BGFX_TEXTURE_MIP_COUNT(static_cast<uint64_t>(levels));
    }
    return bgfx::createTextureCube(
        static_cast<uint16_t>(baseSize), hasMips, 1, bgfx::TextureFormat::RGBA16F,
        flags, bgfx::copy(mem.data(), static_cast<uint32_t>(mem.size() * sizeof(uint16_t))));
}

void downsampleCubeFace(const std::vector<float>& src, int w, std::vector<float>& dst) {
    const int nw = std::max(1, w / 2);
    dst.assign(static_cast<size_t>(nw) * nw * 4, 0.0f);
    for (int y = 0; y < nw; ++y) {
        for (int x = 0; x < nw; ++x) {
            float acc[4] = {0, 0, 0, 0};
            for (int oy = 0; oy < 2; ++oy) {
                for (int ox = 0; ox < 2; ++ox) {
                    const size_t si = (static_cast<size_t>(y * 2 + oy) * w + (x * 2 + ox)) * 4;
                    for (int c = 0; c < 4; ++c) acc[c] += src[si + c];
                }
            }
            float* d = &dst[(static_cast<size_t>(y) * nw + x) * 4];
            for (int c = 0; c < 4; ++c) d[c] = acc[c] * 0.25f;
        }
    }
}

// ---------------------------------------------------------------------------
// Renderer implementation
// ---------------------------------------------------------------------------

enum ViewId : bgfx::ViewId {
    kViewShadow0 = 10,
    kViewShadow1 = 11,
    kViewShadow2 = 12,
    kViewShadow3 = 13,
    kViewGbuffer = 20,
    kViewSsao = 21,
    kViewSsaoBlurH = 22,
    kViewSsaoBlurV = 23,
    kViewReflection = 24,
    kViewMain = 30,
    kViewBloomPrefilter = 40,
    kViewBloomBlurH = 41,
    kViewBloomBlurV = 42,
    kViewTonemap = 43,
    kViewFxaa = 44,
    kViewBlit = 45,
    kViewPresent = 46,
};

struct VertexPNUV {
    float x, y, z;
    float nx, ny, nz;
    float u, v;
};
static_assert(sizeof(VertexPNUV) == 32, "unexpected vertex stride");

const uint64_t kStateGeometry =
    BGFX_STATE_WRITE_RGB | BGFX_STATE_WRITE_A | BGFX_STATE_WRITE_Z |
    BGFX_STATE_DEPTH_TEST_LESS | BGFX_STATE_CULL_CW;
const uint64_t kStateGeometryMsaa = kStateGeometry | BGFX_STATE_MSAA;
const uint64_t kStateFullscreen = BGFX_STATE_WRITE_RGB | BGFX_STATE_WRITE_A;
const uint64_t kStateSky = BGFX_STATE_WRITE_RGB | BGFX_STATE_WRITE_A | BGFX_STATE_MSAA;
// Planar reflection uses view * mirrorZ: determinant is negative, so triangle
// winding flips and the cull mode must be reversed relative to the main pass.
// MSAA matches the reflection RT (see createRenderTargets): half-res point
// sampling made mirrored cone silhouettes and specular bands shimmer while the
// camera moved, even though the image is identical when the camera is still.
const uint64_t kStateReflectionGeometry =
    BGFX_STATE_WRITE_RGB | BGFX_STATE_WRITE_A | BGFX_STATE_WRITE_Z |
    BGFX_STATE_DEPTH_TEST_LESS | BGFX_STATE_CULL_CCW | BGFX_STATE_MSAA;
const uint64_t kStateReflectionSky =
    BGFX_STATE_WRITE_RGB | BGFX_STATE_WRITE_A | BGFX_STATE_MSAA;

constexpr int kShadowCascades = 4;
constexpr uint32_t kShadowSize = 2048;
constexpr float kShadowFar = 90.0f;
constexpr float kShadowSplitPositions[3] = {0.07f, 0.18f, 0.42f};
constexpr float kSunIntensity = 100000.0f;
constexpr float kIblIntensity = 800.0f;
constexpr float kIblShadingIntensity = 700.0f;
constexpr float kExposure = 1.0f / (1.2f * 25000.0f); // f/10, 1/125 s, ISO 50
constexpr float kSkyBaseSize = 512.0f;
constexpr int kPrefilteredBaseSize = 256;
constexpr int kPrefilteredLevels = 7;
constexpr int kIrradianceSize = 32;
constexpr int kBrdfLutSize = 256;

} // namespace

struct BgfxRenderer::Impl {
    int width = 0;
    int height = 0;
    float fovDeg = 90.0f;
    float aspect = 1.0f;
    float tanHalfFovX = 1.0f;
    float tanHalfFovY = 1.0f;
    std::string assetsDir;
    bool initialized = false;
    bool homogeneousDepth = false;
    bool windowed = false;

    // Cone assets.
    cone_glb::Asset coneAssets[3];
    struct ConeGpu {
        bgfx::VertexBufferHandle vb = BGFX_INVALID_HANDLE;
        bgfx::IndexBufferHandle coneIB = BGFX_INVALID_HANDLE;
        bgfx::IndexBufferHandle bandIB = BGFX_INVALID_HANDLE;
        uint16_t coneIndexCount = 0;
        uint16_t bandIndexCount = 0;
    } coneGpu[3];

    // Vehicle asset (FSDS TechnionCar GLB, optional).
    // Chunked into <=64k-vertex sub-meshes with 16-bit indices for broad GPU compatibility.
    car_glb::Asset carAsset;
    struct CarChunkGpu {
        bgfx::VertexBufferHandle vb = BGFX_INVALID_HANDLE;
        bgfx::IndexBufferHandle ib = BGFX_INVALID_HANDLE;
        uint32_t indexCount = 0;
        float baseColor[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        float reflectance = 0.5f;
        float metallic = 0.0f;
        int materialClass = 0;
        float clearcoat = 0.0f;
        float clearcoatRoughness = 0.15f;
        bool steerable = false; // front wheel: rotates around its pivot Z axis
        float pivotX = 0.0f;    // wheel steering pivot (model-local, XY plane)
        float pivotY = 0.0f;
    };
    std::vector<CarChunkGpu> carChunks;
    bool hasCar = false;
    float vehicleX = 0.0f;
    float vehicleY = 0.0f;
    float vehicleZ = 0.0f;
    float vehicleYaw = 0.0f;
    float steering = 0.0f;

    bgfx::VertexLayout meshLayout;
    bgfx::VertexLayout fsLayout;
    bgfx::VertexBufferHandle groundVB = BGFX_INVALID_HANDLE;
    bgfx::IndexBufferHandle groundIB = BGFX_INVALID_HANDLE;
    uint32_t groundIndexCount = 0;
    bgfx::VertexBufferHandle fullscreenVB = BGFX_INVALID_HANDLE;
    bgfx::IndexBufferHandle fullscreenIB = BGFX_INVALID_HANDLE;

    // Materials / environment.
    AsphaltParams asphaltParams;
    bgfx::TextureHandle groundAlbedoTex = BGFX_INVALID_HANDLE;
    bgfx::TextureHandle groundNormalTex = BGFX_INVALID_HANDLE;
    bgfx::TextureHandle groundSurfaceTex = BGFX_INVALID_HANDLE;
    bgfx::TextureHandle skyCube = BGFX_INVALID_HANDLE;
    bgfx::TextureHandle irradianceCube = BGFX_INVALID_HANDLE;
    bgfx::TextureHandle prefilteredCube = BGFX_INVALID_HANDLE;
    bgfx::TextureHandle brdfLut = BGFX_INVALID_HANDLE;

    // Render targets.
    bgfx::TextureHandle shadowColor[kShadowCascades];
    bgfx::TextureHandle shadowDepth[kShadowCascades];
    bgfx::FrameBufferHandle shadowFB[kShadowCascades];

    bgfx::TextureHandle gbufTex = BGFX_INVALID_HANDLE;
    bgfx::TextureHandle gbufDepth = BGFX_INVALID_HANDLE;
    bgfx::FrameBufferHandle gbufFB = BGFX_INVALID_HANDLE;

    bgfx::TextureHandle aoRawTex = BGFX_INVALID_HANDLE;
    bgfx::FrameBufferHandle aoRawFB = BGFX_INVALID_HANDLE;
    bgfx::TextureHandle aoTempTex = BGFX_INVALID_HANDLE;
    bgfx::FrameBufferHandle aoTempFB = BGFX_INVALID_HANDLE;
    bgfx::TextureHandle aoBlurTex = BGFX_INVALID_HANDLE;
    bgfx::FrameBufferHandle aoBlurFB = BGFX_INVALID_HANDLE;

    int reflW = 0, reflH = 0;
    bgfx::TextureHandle reflTex = BGFX_INVALID_HANDLE;
    bgfx::TextureHandle reflDepth = BGFX_INVALID_HANDLE;
    bgfx::FrameBufferHandle reflFB = BGFX_INVALID_HANDLE;
    bgfx::TextureHandle whiteTex = BGFX_INVALID_HANDLE;

    bgfx::TextureHandle hdrTex = BGFX_INVALID_HANDLE;
    bgfx::TextureHandle hdrDepth = BGFX_INVALID_HANDLE;
    bgfx::FrameBufferHandle hdrFB = BGFX_INVALID_HANDLE;

    int bloomW = 0, bloomH = 0;
    bgfx::TextureHandle bloomATex = BGFX_INVALID_HANDLE;
    bgfx::FrameBufferHandle bloomAFB = BGFX_INVALID_HANDLE;
    bgfx::TextureHandle bloomBTex = BGFX_INVALID_HANDLE;
    bgfx::FrameBufferHandle bloomBFB = BGFX_INVALID_HANDLE;

    bgfx::TextureHandle ldrTex = BGFX_INVALID_HANDLE;
    bgfx::FrameBufferHandle ldrFB = BGFX_INVALID_HANDLE;
    bgfx::TextureHandle fxaaTex = BGFX_INVALID_HANDLE;
    bgfx::FrameBufferHandle fxaaFB = BGFX_INVALID_HANDLE;
    bgfx::TextureHandle readbackTex = BGFX_INVALID_HANDLE;

    // Programs.
    bgfx::ProgramHandle progShadow = BGFX_INVALID_HANDLE;
    bgfx::ProgramHandle progGbuffer = BGFX_INVALID_HANDLE;
    bgfx::ProgramHandle progSsao = BGFX_INVALID_HANDLE;
    bgfx::ProgramHandle progSsaoBlur = BGFX_INVALID_HANDLE;
    bgfx::ProgramHandle progSky = BGFX_INVALID_HANDLE;
    bgfx::ProgramHandle progPbrGround = BGFX_INVALID_HANDLE;
    bgfx::ProgramHandle progPbrSolid = BGFX_INVALID_HANDLE;
    bgfx::ProgramHandle progBloomPrefilter = BGFX_INVALID_HANDLE;
    bgfx::ProgramHandle progBloomBlur = BGFX_INVALID_HANDLE;
    bgfx::ProgramHandle progTonemap = BGFX_INVALID_HANDLE;
    bgfx::ProgramHandle progFxaa = BGFX_INVALID_HANDLE;
    bgfx::ProgramHandle progPresent = BGFX_INVALID_HANDLE;

    // Uniform handles.
    bgfx::UniformHandle u_shadowDepth = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle u_shadowMtx[kShadowCascades] = {};
    bgfx::UniformHandle u_shadowParams = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle u_shadowTexel = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle u_cascadeSplits = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle u_sunDir = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle u_sunColor = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle u_iblParams = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle u_camPos = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle u_fogParams = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle u_fogParams2 = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle u_fogColor = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle u_baseColor = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle u_solidParams = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle u_surfaceParams = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle u_emissive = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle u_camFwd = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle u_camRight = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle u_camUp = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle u_skyParams = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle u_aoParams = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle u_aoProj = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle u_aoKernel = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle u_blurParams = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle u_bloomParams = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle u_bloomDir = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle u_tonemap = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle u_fxaaParams = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle u_asphaltTileParams = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle u_asphaltMatParams = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle u_atmoParams = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle u_reflParams = BGFX_INVALID_HANDLE;

    bgfx::UniformHandle s_albedo = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle s_normal = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle s_surface = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle s_skyCubeGround = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle s_irradiance = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle s_prefiltered = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle s_brdfLut = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle s_ao = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle s_shadow[kShadowCascades] = {};
    bgfx::UniformHandle s_skyCube = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle s_gbuf = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle s_aoInput = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle s_hdr = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle s_bloom = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle s_ldr = BGFX_INVALID_HANDLE;
    bgfx::UniformHandle s_reflection = BGFX_INVALID_HANDLE;

    std::vector<TrafficCone> cones;
    float aoKernel[16][4] = {};
    std::array<std::vector<uint8_t>, 2> readbackRGBA;
    int readbackSubmitSlot = 0;
    bool hasCompletedReadback = false;

    // ---- helpers ----

    static void setError(std::string* error, const std::string& msg) {
        if (error) *error = msg;
    }

    bool createPrograms(std::string* error);
    bool createUniforms(std::string* error);
    bool createGeometry(std::string* error);
    bool createEnvironment(std::string* error);
    bool createRenderTargets(std::string* error);
    void setupStaticViews();
    void submitScene(const CameraPose& pose, const Mat4& view, const Mat4& proj,
                     const Mat4 cascadeViewProj[kShadowCascades],
                     const float camRight[3], const float camUp[3],
                     bool writeReadback);
    void submitConeGeometry(bgfx::ViewId view, bgfx::ProgramHandle prog,
                            bool withMaterials);
    void submitCarGeometry(bgfx::ViewId view, bgfx::ProgramHandle prog,
                           bool withMaterials);
    void destroy();
};

bool BgfxRenderer::Impl::createUniforms(std::string* error) {
    auto makeVec4 = [&](const char* name) {
        return bgfx::createUniform(name, bgfx::UniformType::Vec4);
    };
    auto makeSampler = [&](const char* name) {
        return bgfx::createUniform(name, bgfx::UniformType::Sampler);
    };

    u_shadowDepth = makeVec4("u_shadowDepth");
    u_shadowMtx[0] = bgfx::createUniform("u_shadowMtx0", bgfx::UniformType::Mat4);
    u_shadowMtx[1] = bgfx::createUniform("u_shadowMtx1", bgfx::UniformType::Mat4);
    u_shadowMtx[2] = bgfx::createUniform("u_shadowMtx2", bgfx::UniformType::Mat4);
    u_shadowMtx[3] = bgfx::createUniform("u_shadowMtx3", bgfx::UniformType::Mat4);
    u_shadowParams = makeVec4("u_shadowParams");
    u_shadowTexel = makeVec4("u_shadowTexel");
    u_cascadeSplits = makeVec4("u_cascadeSplits");
    u_sunDir = makeVec4("u_sunDir");
    u_sunColor = makeVec4("u_sunColor");
    u_iblParams = makeVec4("u_iblParams");
    u_camPos = makeVec4("u_camPos");
    u_fogParams = makeVec4("u_fogParams");
    u_fogParams2 = makeVec4("u_fogParams2");
    u_fogColor = makeVec4("u_fogColor");
    u_baseColor = makeVec4("u_baseColor");
    u_solidParams = makeVec4("u_solidParams");
    u_surfaceParams = makeVec4("u_surfaceParams");
    u_emissive = makeVec4("u_emissive");
    u_camFwd = makeVec4("u_camFwd");
    u_camRight = makeVec4("u_camRight");
    u_camUp = makeVec4("u_camUp");
    u_skyParams = makeVec4("u_skyParams");
    u_aoParams = makeVec4("u_aoParams");
    u_aoProj = makeVec4("u_aoProj");
    u_aoKernel = bgfx::createUniform("u_aoKernel", bgfx::UniformType::Vec4, 16);
    u_blurParams = makeVec4("u_blurParams");
    u_bloomParams = makeVec4("u_bloomParams");
    u_bloomDir = makeVec4("u_bloomDir");
    u_tonemap = makeVec4("u_tonemap");
    u_fxaaParams = makeVec4("u_fxaaParams");
    u_asphaltTileParams = makeVec4("u_asphaltTileParams");
    u_asphaltMatParams = makeVec4("u_asphaltMatParams");
    u_atmoParams = makeVec4("u_atmoParams");
    u_reflParams = makeVec4("u_reflParams");

    s_albedo = makeSampler("s_albedo");
    s_normal = makeSampler("s_normal");
    s_surface = makeSampler("s_surface");
    s_skyCubeGround = makeSampler("s_skyCubeGround");
    s_irradiance = makeSampler("s_irradiance");
    s_prefiltered = makeSampler("s_prefiltered");
    s_brdfLut = makeSampler("s_brdfLut");
    s_ao = makeSampler("s_ao");
    s_shadow[0] = makeSampler("s_shadow0");
    s_shadow[1] = makeSampler("s_shadow1");
    s_shadow[2] = makeSampler("s_shadow2");
    s_shadow[3] = makeSampler("s_shadow3");
    s_skyCube = makeSampler("s_skyCube");
    s_gbuf = makeSampler("s_gbuf");
    s_aoInput = makeSampler("s_aoInput");
    s_hdr = makeSampler("s_hdr");
    s_bloom = makeSampler("s_bloom");
    s_ldr = makeSampler("s_ldr");
    s_reflection = makeSampler("s_reflection");
    (void)error;
    return true;
}

namespace {

// 运行时调用 shaderc 将单个 .sc 源文件现场编译为 SPIR-V 字节码。
// 产物写到临时文件再读回内存，编译过程不落盘到源码树。
// 失败时把 shaderc 的诊断输出写入 error，返回 false。
bool compileShaderToSpv(const std::string& shadercBin,
                        const std::string& shadersDir,
                        const std::string& bgfxIncludeDir,
                        const std::string& varyingDef,
                        const std::string& stem,
                        const char* type,
                        std::vector<uint8_t>& out,
                        std::string* error) {
    char spvTmpl[] = "/tmp/autofuture_spv_XXXXXX";
    const int spvFd = ::mkstemp(spvTmpl);
    if (spvFd < 0) {
        if (error) *error = "failed to create temporary shader output";
        return false;
    }
    ::close(spvFd);
    const std::string spvPath = spvTmpl;

    char errTmpl[] = "/tmp/autofuture_shaderc_XXXXXX";
    const int errFd = ::mkstemp(errTmpl);
    if (errFd < 0) {
        ::unlink(spvPath.c_str());
        if (error) *error = "failed to create temporary shaderc log";
        return false;
    }
    ::close(errFd);
    const std::string errPath = errTmpl;

    const std::string srcPath = shadersDir + "/" + stem + ".sc";

    // 在多线程进程里 fork，子进程在 exec 之前只能调用 async-signal-safe 函数，
    // 因此这里先把所有 std::string 的 c_str() 提取为裸指针，避免子进程触碰
    // std::string 方法（可能触发 malloc 锁导致死锁）。
    const char* shadercBinC = shadercBin.c_str();
    const char* bgfxIncludeDirC = bgfxIncludeDir.c_str();
    const char* shadersDirC = shadersDir.c_str();
    const char* varyingDefC = varyingDef.c_str();
    const char* srcPathC = srcPath.c_str();
    const char* spvPathC = spvPath.c_str();
    const char* errPathC = errPath.c_str();

    const pid_t pid = ::fork();
    if (pid < 0) {
        ::unlink(spvPathC);
        ::unlink(errPathC);
        if (error) *error = "failed to fork shaderc";
        return false;
    }
    if (pid == 0) {
        const int logFd = ::open(errPathC, O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (logFd >= 0) {
            ::dup2(logFd, STDOUT_FILENO);
            ::dup2(logFd, STDERR_FILENO);
            ::close(logFd);
        }
        ::execl(shadercBinC, shadercBinC,
                "-i", bgfxIncludeDirC,
                "-i", shadersDirC,
                "--varyingdef", varyingDefC,
                "--platform", "linux",
                "-p", "spirv",
                "--type", type,
                "-f", srcPathC,
                "-o", spvPathC,
                static_cast<char*>(nullptr));
        ::_exit(127);
    }

    int status = 0;
    ::waitpid(pid, &status, 0);

    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        std::ifstream log(errPath, std::ios::binary);
        const std::string detail((std::istreambuf_iterator<char>(log)),
                                 std::istreambuf_iterator<char>());
        if (error) *error = "shaderc failed for " + stem + ": " + detail;
        ::unlink(spvPath.c_str());
        ::unlink(errPath.c_str());
        return false;
    }

    {
        std::ifstream in(spvPath, std::ios::binary);
        out.assign((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    }
    ::unlink(spvPath.c_str());
    ::unlink(errPath.c_str());

    if (out.empty()) {
        if (error) *error = "shaderc produced empty output for " + stem;
        return false;
    }
    return true;
}

} // namespace

bool BgfxRenderer::Impl::createPrograms(std::string* error) {
    const std::string shadercBin = assetsDir + "/bin/shadercRelease";
    const std::string shadersDir = assetsDir + "/shaders";
    const std::string bgfxIncludeDir = shadersDir + "/bgfx";
    const std::string varyingDef = shadersDir + "/varying.def.sc";

    std::vector<uint8_t> vsSpv;
    std::vector<uint8_t> fsSpv;
    auto loadProgram = [&](const char* vs, const char* fs, bgfx::ProgramHandle& dst) -> bool {
        if (!compileShaderToSpv(shadercBin, shadersDir, bgfxIncludeDir, varyingDef,
                                vs, "vertex", vsSpv, error) ||
            !compileShaderToSpv(shadercBin, shadersDir, bgfxIncludeDir, varyingDef,
                                fs, "fragment", fsSpv, error)) {
            return false;
        }
        auto vsh = bgfx::createShader(bgfx::copy(vsSpv.data(), static_cast<uint32_t>(vsSpv.size())));
        auto fsh = bgfx::createShader(bgfx::copy(fsSpv.data(), static_cast<uint32_t>(fsSpv.size())));
        dst = bgfx::createProgram(vsh, fsh, true);
        if (!bgfx::isValid(dst)) {
            setError(error, std::string("failed to create program ") + vs + "/" + fs);
            return false;
        }
        return true;
    };

    if (!loadProgram("vs_shadow", "fs_shadow", progShadow)) return false;
    if (!loadProgram("vs_gbuffer", "fs_gbuffer", progGbuffer)) return false;
    if (!loadProgram("vs_fullscreen", "fs_ssao", progSsao)) return false;
    if (!loadProgram("vs_fullscreen", "fs_ssao_blur", progSsaoBlur)) return false;
    if (!loadProgram("vs_fullscreen", "fs_sky", progSky)) return false;
    if (!loadProgram("vs_pbr", "fs_pbr_ground", progPbrGround)) return false;
    if (!loadProgram("vs_pbr_solid", "fs_pbr_solid", progPbrSolid)) return false;
    if (!loadProgram("vs_fullscreen", "fs_bloom_prefilter", progBloomPrefilter)) return false;
    if (!loadProgram("vs_fullscreen", "fs_bloom_blur", progBloomBlur)) return false;
    if (!loadProgram("vs_fullscreen", "fs_tonemap", progTonemap)) return false;
    if (!loadProgram("vs_fullscreen", "fs_fxaa", progFxaa)) return false;
    if (windowed && !loadProgram("vs_fullscreen", "fs_present", progPresent)) return false;
    return true;
}

bool BgfxRenderer::Impl::createGeometry(std::string* error) {
    meshLayout.begin()
        .add(bgfx::Attrib::Position, 3, bgfx::AttribType::Float)
        .add(bgfx::Attrib::Normal, 3, bgfx::AttribType::Float)
        .add(bgfx::Attrib::TexCoord0, 2, bgfx::AttribType::Float)
        .end();
    fsLayout.begin()
        .add(bgfx::Attrib::Position, 3, bgfx::AttribType::Float)
        .end();

    // Fullscreen triangle.
    {
        const float verts[3][3] = {
            {-1.0f, -1.0f, 0.0f}, {3.0f, -1.0f, 0.0f}, {-1.0f, 3.0f, 0.0f}};
        fullscreenVB = bgfx::createVertexBuffer(bgfx::copy(verts, sizeof(verts)), fsLayout);
        const uint16_t idx[3] = {0, 1, 2};
        fullscreenIB = bgfx::createIndexBuffer(bgfx::copy(idx, sizeof(idx)));
    }

    // Camera-centered radial ground disc with geometric ring spacing (continuous LOD):
    // dense (~0.08 m) right below the car, extending beyond the 500 m far plane (~720 m).
    // Drawn at (camX, camY, 0) via setTransform so geometry stays at world z = 0.
    {
        constexpr int kRings = 145;
        constexpr int kSegs = 144;
        const float r0 = 0.08f;
        const float growth = 1.064f;
        std::vector<VertexPNUV> verts;
        verts.reserve(static_cast<size_t>(kRings) * kSegs + 1);
        verts.push_back({0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f});
        for (int r = 1; r <= kRings; ++r) {
            const float rad = r0 * std::pow(growth, static_cast<float>(r));
            for (int s = 0; s < kSegs; ++s) {
                const float theta = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(kSegs);
                const float x = rad * std::cos(theta);
                const float y = rad * std::sin(theta);
                verts.push_back({x, y, 0.0f, 0.0f, 0.0f, 1.0f, x, y});
            }
        }
        std::vector<uint16_t> idx;
        idx.reserve(static_cast<size_t>(kSegs) * 3 + static_cast<size_t>(kRings - 1) * kSegs * 6);
        for (int s = 0; s < kSegs; ++s) {
            const uint16_t a = static_cast<uint16_t>(1 + s);
            const uint16_t b = static_cast<uint16_t>(1 + (s + 1) % kSegs);
            idx.push_back(0); idx.push_back(a); idx.push_back(b);
        }
        for (int r = 1; r < kRings; ++r) {
            const int ring0 = 1 + (r - 1) * kSegs;
            const int ring1 = 1 + r * kSegs;
            for (int s = 0; s < kSegs; ++s) {
                const uint16_t a = static_cast<uint16_t>(ring0 + s);
                const uint16_t b = static_cast<uint16_t>(ring1 + s);
                const uint16_t c = static_cast<uint16_t>(ring1 + (s + 1) % kSegs);
                const uint16_t d = static_cast<uint16_t>(ring0 + (s + 1) % kSegs);
                idx.push_back(a); idx.push_back(b); idx.push_back(c);
                idx.push_back(a); idx.push_back(c); idx.push_back(d);
            }
        }
        groundVB = bgfx::createVertexBuffer(bgfx::copy(verts.data(), static_cast<uint32_t>(verts.size() * sizeof(VertexPNUV))), meshLayout);
        groundIB = bgfx::createIndexBuffer(bgfx::copy(idx.data(), static_cast<uint32_t>(idx.size() * sizeof(uint16_t))));
        groundIndexCount = static_cast<uint32_t>(idx.size());
    }

    // Cone assets.
    static const char* kConeNames[3] = {"blue", "yellow", "big_orange"};
    for (int i = 0; i < 3; ++i) {
        const std::string path = assetsDir + "/models/" + kConeNames[i] + "_cone.glb";
        std::string loadErr;
        if (!cone_glb::load(path, coneAssets[i], &loadErr)) {
            setError(error, "failed to load cone asset '" + path + "': " + loadErr);
            return false;
        }
        const auto& a = coneAssets[i];
        ConeGpu& gpu = coneGpu[i];
        gpu.vb = bgfx::createVertexBuffer(
            bgfx::copy(a.vertices.data(), static_cast<uint32_t>(a.vertices.size() * sizeof(float))),
            meshLayout);

        auto uploadIndices = [&](const std::vector<uint32_t>& src, uint16_t& countOut) {
            std::vector<uint16_t> idx(src.size());
            for (size_t k = 0; k < src.size(); ++k) idx[k] = static_cast<uint16_t>(src[k]);
            countOut = static_cast<uint16_t>(idx.size());
            return bgfx::createIndexBuffer(
                bgfx::copy(idx.data(), static_cast<uint32_t>(idx.size() * sizeof(uint16_t))));
        };
        gpu.coneIB = uploadIndices(a.coneIndices, gpu.coneIndexCount);
        gpu.bandIB = uploadIndices(a.bandIndices, gpu.bandIndexCount);
    }

    // Vehicle asset (optional: only loaded when the GLB exists).
    {
        const std::string path = assetsDir + "/models/racecar.glb";
        std::ifstream probe(path, std::ios::binary);
        if (probe.good()) {
            probe.close();
            std::string loadErr;
            if (!car_glb::load(path, carAsset, &loadErr)) {
                setError(error, "failed to load car asset '" + path + "': " + loadErr);
                return false;
            }
            const uint32_t totalVerts = carAsset.vertexCount();
            constexpr size_t kFloatsPerVertex = car_glb::Asset::kFloatsPerVertex;
            constexpr uint32_t kMaxVertsPerChunk = 65536; // 16-bit index range
            std::vector<uint32_t> remap(totalVerts, UINT32_MAX);
            std::vector<uint32_t> localToGlobal;
            std::vector<uint16_t> chunkIndices;
            localToGlobal.reserve(kMaxVertsPerChunk);
            chunkIndices.reserve(static_cast<size_t>(kMaxVertsPerChunk) * 3);

            auto makeChunk = [&](const car_glb::Primitive& prim, bool steerable,
                                 float pivotX, float pivotY) {
                if (chunkIndices.empty()) return;
                std::vector<float> vbData;
                vbData.reserve(localToGlobal.size() * kFloatsPerVertex);
                for (uint32_t g : localToGlobal) {
                    const float* src =
                        &carAsset.vertices[static_cast<size_t>(g) * kFloatsPerVertex];
                    vbData.insert(vbData.end(), src, src + kFloatsPerVertex);
                }
                CarChunkGpu gpu;
                gpu.vb = bgfx::createVertexBuffer(
                    bgfx::copy(vbData.data(),
                               static_cast<uint32_t>(vbData.size() * sizeof(float))),
                    meshLayout);
                gpu.ib = bgfx::createIndexBuffer(
                    bgfx::copy(chunkIndices.data(),
                               static_cast<uint32_t>(chunkIndices.size() * sizeof(uint16_t))));
                gpu.indexCount = static_cast<uint32_t>(chunkIndices.size());
                gpu.baseColor[0] = prim.baseColor[0];
                gpu.baseColor[1] = prim.baseColor[1];
                gpu.baseColor[2] = prim.baseColor[2];
                gpu.baseColor[3] = prim.roughness;
                gpu.reflectance =
                    0.5f + 0.45f * std::max(0.0f, std::min(1.0f, prim.metallic));
                gpu.metallic = std::max(0.0f, std::min(1.0f, prim.metallic));
                gpu.materialClass = prim.materialClass;
                gpu.clearcoat = std::max(0.0f, std::min(1.0f, prim.clearcoat));
                gpu.clearcoatRoughness = prim.clearcoatRoughness;
                gpu.steerable = steerable;
                gpu.pivotX = pivotX;
                gpu.pivotY = pivotY;
                if (bgfx::isValid(gpu.vb) && bgfx::isValid(gpu.ib)) {
                    carChunks.push_back(gpu);
                }
                for (uint32_t g : localToGlobal) remap[g] = UINT32_MAX;
                localToGlobal.clear();
                chunkIndices.clear();
            };

            // Emits chunks for a pre-grouped triangle list, splitting into <=64k-vertex
            // 16-bit-index sub-meshes as needed. Steerable chunks record their pivot.
            auto emitTriangles = [&](const car_glb::Primitive& prim,
                                     const std::vector<uint32_t>& triIndices,
                                     bool steerable, float pivotX, float pivotY) {
                const size_t triCount = triIndices.size() / 3;
                for (size_t t = 0; t < triCount; ++t) {
                    const uint32_t i0 = triIndices[t * 3 + 0];
                    const uint32_t i1 = triIndices[t * 3 + 1];
                    const uint32_t i2 = triIndices[t * 3 + 2];
                    if (i0 >= totalVerts || i1 >= totalVerts || i2 >= totalVerts) continue;
                    uint32_t newVerts = 0;
                    if (remap[i0] == UINT32_MAX) ++newVerts;
                    if (remap[i1] == UINT32_MAX && i1 != i0) ++newVerts;
                    if (remap[i2] == UINT32_MAX && i2 != i0 && i2 != i1) ++newVerts;
                    if (localToGlobal.size() + newVerts > kMaxVertsPerChunk) {
                        makeChunk(prim, steerable, pivotX, pivotY);
                    }
                    auto localOf = [&](uint32_t g) -> uint16_t {
                        if (remap[g] == UINT32_MAX) {
                            remap[g] = static_cast<uint32_t>(localToGlobal.size());
                            localToGlobal.push_back(g);
                        }
                        return static_cast<uint16_t>(remap[g]);
                    };
                    chunkIndices.push_back(localOf(i0));
                    chunkIndices.push_back(localOf(i1));
                    chunkIndices.push_back(localOf(i2));
                }
                makeChunk(prim, steerable, pivotX, pivotY);
            };

            // The loader tags each wheel mesh with a wheel index; the tire and its
            // coaxial rim/hub disc share that index so the whole front wheel
            // assembly steers rigidly around the wheel-center pivot. All other
            // geometry (bodywork, suspension, etc.) stays static.
            for (const auto& p : carAsset.primitives) {
                bool steerable = false;
                float pivotX = 0.0f;
                float pivotY = 0.0f;
                if (p.wheel >= 0 && p.wheel < static_cast<int>(carAsset.wheels.size())) {
                    const car_glb::Wheel& wh = carAsset.wheels[p.wheel];
                    steerable = wh.steerable;
                    pivotX = wh.cx;
                    pivotY = wh.cy;
                }
                emitTriangles(p, p.indices, steerable, pivotX, pivotY);
            }
            hasCar = !carChunks.empty();
            carAsset.vertices.clear();
            carAsset.vertices.shrink_to_fit();
            carAsset.primitives.clear();
            carAsset.primitives.shrink_to_fit();
        }
    }
    return true;
}

bool BgfxRenderer::Impl::createEnvironment(std::string* error) {
    // Physically scaled asphalt maps (procedural base + optional external overrides).
    uint32_t texSize = static_cast<uint32_t>(std::max(512, std::min(4096, asphaltParams.texture_size)));
    uint32_t pow2 = 512;
    while (pow2 < texSize) pow2 <<= 1;
    texSize = pow2;

    const float tileM = std::max(0.1f, asphaltParams.tile_meters);
    const float depthM = std::max(0.0002f, asphaltParams.parallax_depth_m);
    asphaltParams.parallax_depth_m = depthM;

    std::vector<uint8_t> albedoMap, normalMap, surfaceMap;
    makeAsphaltMaps(texSize, tileM, depthM, asphaltParams.seed,
                    albedoMap, normalMap, surfaceMap);

    if (!asphaltParams.external_albedo.empty() ||
        !asphaltParams.external_normal.empty() ||
        !asphaltParams.external_roughness.empty()) {
        uint32_t w = 0, h = 0;
        std::vector<uint8_t> raw, res;
        if (!asphaltParams.external_albedo.empty()) {
            if (loadExternalImage(asphaltParams.external_albedo, w, h, raw)) {
                resampleRGBA8Wrap(raw, w, h, texSize, res);
                for (size_t i = 0; i < albedoMap.size(); i += 4) {
                    albedoMap[i + 0] = res[i + 0];
                    albedoMap[i + 1] = res[i + 1];
                    albedoMap[i + 2] = res[i + 2];
                }
            } else {
                setError(error, "failed to decode asphalt_external_albedo: " + asphaltParams.external_albedo);
                return false;
            }
        }
        if (!asphaltParams.external_normal.empty()) {
            if (loadExternalImage(asphaltParams.external_normal, w, h, raw)) {
                resampleRGBA8Wrap(raw, w, h, texSize, res);
                for (size_t i = 0; i < normalMap.size(); i += 4) {
                    float nx = res[i + 0] / 255.0f * 2.0f - 1.0f;
                    float ny = res[i + 1] / 255.0f * 2.0f - 1.0f;
                    float nz = res[i + 2] / 255.0f * 2.0f - 1.0f;
                    normalize3(nx, ny, nz);
                    normalMap[i + 0] = static_cast<uint8_t>(clampf(nx * 0.5f + 0.5f, 0.0f, 1.0f) * 255.0f + 0.5f);
                    normalMap[i + 1] = static_cast<uint8_t>(clampf(ny * 0.5f + 0.5f, 0.0f, 1.0f) * 255.0f + 0.5f);
                    normalMap[i + 2] = static_cast<uint8_t>(clampf(nz * 0.5f + 0.5f, 0.0f, 1.0f) * 255.0f + 0.5f);
                }
            } else {
                setError(error, "failed to decode asphalt_external_normal: " + asphaltParams.external_normal);
                return false;
            }
        }
        if (!asphaltParams.external_roughness.empty()) {
            if (loadExternalImage(asphaltParams.external_roughness, w, h, raw)) {
                resampleRGBA8Wrap(raw, w, h, texSize, res);
                // Heuristic: ORM packing has R=AO, G=roughness, B=metallic (R far from B);
                // plain grayscale roughness maps use R.
                double chromaDiff = 0.0;
                for (size_t i = 0; i < res.size(); i += 4) {
                    chromaDiff += std::abs(int(res[i]) - int(res[i + 2]));
                }
                const bool isOrm = (chromaDiff / (texSize * texSize)) > 18.0;
                for (size_t i = 0; i < surfaceMap.size(); i += 4) {
                    const uint8_t rByte = isOrm ? res[i + 1] : res[i + 0];
                    surfaceMap[i + 0] = rByte;
                    if (isOrm) {
                        surfaceMap[i + 1] = static_cast<uint8_t>(0.3f * 255.0f);
                        normalMap[i + 3] = static_cast<uint8_t>(
                            (normalMap[i + 3] / 255.0f) * (res[i] / 255.0f) * 255.0f);
                    }
                }
            } else {
                setError(error, "failed to decode asphalt_external_roughness: " + asphaltParams.external_roughness);
                return false;
            }
        }
    }

    std::vector<uint8_t> albedoMips, normalMips, surfaceMips;
    int levels = 1;
    buildGroundMipChains(texSize, albedoMap, normalMap, surfaceMap,
                         albedoMips, normalMips, surfaceMips, levels);

    const uint64_t aniso = BGFX_SAMPLER_MIN_ANISOTROPIC | BGFX_SAMPLER_MAG_ANISOTROPIC;
    const uint64_t mipFlags = BGFX_TEXTURE_MIP_COUNT(static_cast<uint64_t>(levels));
    auto createMippedTex = [&](const std::vector<uint8_t>& data, uint64_t flags) {
        return bgfx::createTexture2D(
            static_cast<uint16_t>(texSize), static_cast<uint16_t>(texSize),
            true, 1, bgfx::TextureFormat::RGBA8,
            flags | mipFlags,
            bgfx::copy(data.data(), static_cast<uint32_t>(data.size())));
    };

    groundAlbedoTex = createMippedTex(albedoMips, BGFX_TEXTURE_SRGB | aniso);
    groundNormalTex = createMippedTex(normalMips, aniso);
    groundSurfaceTex = createMippedTex(surfaceMips, aniso);
    if (!bgfx::isValid(groundAlbedoTex) || !bgfx::isValid(groundNormalTex) ||
        !bgfx::isValid(groundSurfaceTex)) {
        setError(error, "failed to create asphalt textures");
        return false;
    }

    // Sky cubemap (CPU base + mips).
    const int skySize = static_cast<int>(kSkyBaseSize);
    CubeMap skyCubeData;
    buildSkyCube(skyCubeData, skySize);

    int skyLevels = 1;
    for (int s = skySize; s > 16; s >>= 1) ++skyLevels;
    std::array<std::vector<std::vector<float>>, 6> skyFaceMips;
    for (int face = 0; face < 6; ++face) {
        skyFaceMips[face].resize(skyLevels);
        skyFaceMips[face][0] = skyCubeData.faces[face];
        int w = skySize;
        for (int level = 1; level < skyLevels; ++level) {
            downsampleCubeFace(skyFaceMips[face][level - 1], w, skyFaceMips[face][level]);
            w = std::max(1, w / 2);
        }
    }
    skyCube = createCubeTextureFromMips(skySize, skyLevels, skyFaceMips,
                                        BGFX_SAMPLER_NONE, true);
    if (!bgfx::isValid(skyCube)) {
        setError(error, "failed to create sky cubemap texture");
        return false;
    }

    // Irradiance cubemap.
    {
        CubeMap irr;
        buildIrradianceCube(skyCubeData, irr, kIrradianceSize);
        std::array<std::vector<std::vector<float>>, 6> mips;
        for (int f = 0; f < 6; ++f) mips[f].push_back(irr.faces[f]);
        irradianceCube = createCubeTextureFromMips(kIrradianceSize, 1, mips,
                                                   BGFX_SAMPLER_NONE, false);
    }

    // Prefiltered specular cubemap (GGX importance sampling per roughness mip).
    // High base resolution + stratified Hammersley samples on rough mips avoid
    // low-resolution blotchiness / cloud Monte-Carlo outliers in rough asphalt sheen.
    {
        std::array<std::vector<std::vector<float>>, 6> mips;
        for (int face = 0; face < 6; ++face) mips[face].resize(kPrefilteredLevels);

        constexpr int kMaxSamples = 384;
        std::vector<float> hammersleyX0(kMaxSamples);
        for (int i = 0; i < kMaxSamples; ++i) {
            uint32_t bits = static_cast<uint32_t>(i);
            bits = (bits << 16) | (bits >> 16);
            bits = ((bits & 0x00ff00ffU) << 8) | ((bits & 0xff00ff00U) >> 8);
            bits = ((bits & 0x0f0f0f0fU) << 4) | ((bits & 0xf0f0f0f0U) >> 4);
            bits = ((bits & 0x33333333U) << 2) | ((bits & 0xccccccccU) >> 2);
            bits = ((bits & 0x55555555U) << 1) | ((bits & 0xaaaaaaaaU) >> 1);
            hammersleyX0[i] = static_cast<float>(bits) * 2.3283064365386963e-10f;
        }

        for (int level = 0; level < kPrefilteredLevels; ++level) {
            const int size = std::max(1, kPrefilteredBaseSize >> level);
            const float roughness = static_cast<float>(level) / static_cast<float>(kPrefilteredLevels - 1);
            const float a = roughness * roughness;
            const float a2 = a * a;
            const int numSamples = (level >= 2) ? kMaxSamples : 128;
            for (int face = 0; face < 6; ++face) {
                mips[face][level].assign(static_cast<size_t>(size) * size * 4, 0.0f);
            }

            parallelFor(6 * size, [&](int task) {
                const int face = task / size;
                const int y = task % size;
                std::vector<float>& dst = mips[face][level];
                const float v = 2.0f * (static_cast<float>(y) + 0.5f) / static_cast<float>(size) - 1.0f;
                for (int x = 0; x < size; ++x) {
                    const float u = 2.0f * (static_cast<float>(x) + 0.5f) / static_cast<float>(size) - 1.0f;
                    const Vec3f n = vnorm(cubeDirection(face, u, v));
                    Vec3f col;
                    if (roughness <= 0.001f) {
                        col = skyCubeData.sample(n);
                    } else {
                        Vec3f t, b;
                        makeBasis(n, t, b);
                        Vec3f acc{0, 0, 0};
                        float wsum = 0.0f;
                        for (int i = 0; i < numSamples; ++i) {
                            const float xi1 = (static_cast<float>(i) + 0.5f) / static_cast<float>(numSamples);
                            const float phi = 2.0f * kPi * hammersleyX0[i];
                            const float cosTheta = std::sqrt((1.0f - xi1) /
                                (1.0f + (a2 - 1.0f) * xi1));
                            const float sinTheta = std::sqrt(std::max(0.0f, 1.0f - cosTheta * cosTheta));
                            const Vec3f h = t * (sinTheta * std::cos(phi)) +
                                            b * (sinTheta * std::sin(phi)) +
                                            n * cosTheta;
                            const float ndoth = vdot(n, h);
                            const Vec3f l = vnorm(n * (2.0f * ndoth) - h);
                            const float ndotl = std::max(vdot(n, l), 0.0f);
                            if (ndotl > 0.0f) {
                                acc = acc + skyCubeData.sample(l) * ndotl;
                                wsum += ndotl;
                            }
                        }
                        col = wsum > 0.0f ? acc * (1.0f / wsum) : Vec3f{0, 0, 0};
                    }
                    float* p = &dst[(static_cast<size_t>(y) * size + x) * 4];
                    p[0] = col.x; p[1] = col.y; p[2] = col.z; p[3] = 1.0f;
                }
            });
        }
        prefilteredCube = createCubeTextureFromMips(kPrefilteredBaseSize, kPrefilteredLevels,
                                                    mips, BGFX_SAMPLER_NONE, true);
    }

    // BRDF LUT.
    {
        std::vector<float> lut;
        buildBRDFLUT(kBrdfLutSize, lut);
        std::vector<uint16_t> halfData;
        appendHalfRGBA(halfData, lut);
        brdfLut = bgfx::createTexture2D(
            static_cast<uint16_t>(kBrdfLutSize), static_cast<uint16_t>(kBrdfLutSize),
            false, 1, bgfx::TextureFormat::RGBA16F,
            BGFX_SAMPLER_U_CLAMP | BGFX_SAMPLER_V_CLAMP,
            bgfx::copy(halfData.data(), static_cast<uint32_t>(halfData.size() * sizeof(uint16_t))));
    }

    if (!bgfx::isValid(irradianceCube) || !bgfx::isValid(prefilteredCube) ||
        !bgfx::isValid(brdfLut)) {
        setError(error, "failed to create IBL textures");
        return false;
    }
    return true;
}

bool BgfxRenderer::Impl::createRenderTargets(std::string* error) {
    // Shadow cascades: R32F color (cast depth) + D32F depth.
    for (int i = 0; i < kShadowCascades; ++i) {
        shadowColor[i] = bgfx::createTexture2D(
            static_cast<uint16_t>(kShadowSize), static_cast<uint16_t>(kShadowSize), false, 1,
            bgfx::TextureFormat::R32F,
            BGFX_TEXTURE_RT | BGFX_SAMPLER_U_CLAMP | BGFX_SAMPLER_V_CLAMP |
                BGFX_SAMPLER_MIN_POINT | BGFX_SAMPLER_MAG_POINT | BGFX_SAMPLER_MIP_POINT);
        shadowDepth[i] = bgfx::createTexture2D(
            static_cast<uint16_t>(kShadowSize), static_cast<uint16_t>(kShadowSize), false, 1,
            bgfx::TextureFormat::D32F, BGFX_TEXTURE_RT);
        bgfx::TextureHandle attachments[2] = {shadowColor[i], shadowDepth[i]};
        shadowFB[i] = bgfx::createFrameBuffer(2, attachments, true);
        if (!bgfx::isValid(shadowFB[i])) {
            setError(error, "failed to create shadow map framebuffer");
            return false;
        }
    }

    const uint16_t w = static_cast<uint16_t>(width);
    const uint16_t h = static_cast<uint16_t>(height);

    // G-buffer (normal + linear depth).
    gbufTex = bgfx::createTexture2D(w, h, false, 1, bgfx::TextureFormat::RGBA16F,
        BGFX_TEXTURE_RT | BGFX_SAMPLER_U_CLAMP | BGFX_SAMPLER_V_CLAMP);
    gbufDepth = bgfx::createTexture2D(w, h, false, 1, bgfx::TextureFormat::D32F,
        BGFX_TEXTURE_RT);
    {
        bgfx::TextureHandle fbTex[2] = {gbufTex, gbufDepth};
        gbufFB = bgfx::createFrameBuffer(2, fbTex, true);
    }

    auto makeColorRT = [&](bgfx::TextureHandle& tex, bgfx::FrameBufferHandle& fb,
                           bgfx::TextureFormat::Enum fmt, uint16_t rw, uint16_t rh) {
        tex = bgfx::createTexture2D(rw, rh, false, 1, fmt,
            BGFX_TEXTURE_RT | BGFX_SAMPLER_U_CLAMP | BGFX_SAMPLER_V_CLAMP);
        bgfx::TextureHandle hnd = tex;
        fb = bgfx::createFrameBuffer(1, &hnd, true);
    };

    makeColorRT(aoRawTex, aoRawFB, bgfx::TextureFormat::RGBA8, w, h);
    makeColorRT(aoTempTex, aoTempFB, bgfx::TextureFormat::RGBA8, w, h);
    makeColorRT(aoBlurTex, aoBlurFB, bgfx::TextureFormat::RGBA8, w, h);

    // HDR main target with MSAA 4x.
    hdrTex = bgfx::createTexture2D(w, h, false, 1, bgfx::TextureFormat::RGBA16F,
        BGFX_TEXTURE_RT | BGFX_TEXTURE_RT_MSAA_X4 |
            BGFX_SAMPLER_U_CLAMP | BGFX_SAMPLER_V_CLAMP);
    hdrDepth = bgfx::createTexture2D(w, h, false, 1, bgfx::TextureFormat::D32F,
        BGFX_TEXTURE_RT_WRITE_ONLY | BGFX_TEXTURE_RT_MSAA_X4);
    {
        bgfx::TextureHandle fbTex[2] = {hdrTex, hdrDepth};
        hdrFB = bgfx::createFrameBuffer(2, fbTex, true);
    }
    if (!bgfx::isValid(hdrFB)) {
        setError(error, "failed to create MSAA HDR framebuffer (RGBA16F x4)");
        return false;
    }

    // Planar reflection target (half resolution, HDR, 4x MSAA).
    // MSAA is cheap at half res and removes the temporal aliasing (crawling
    // cone silhouettes, sparkling specular bands) seen while the camera moved.
    reflW = std::max(1, width / 2);
    reflH = std::max(1, height / 2);
    reflTex = bgfx::createTexture2D(
        static_cast<uint16_t>(reflW), static_cast<uint16_t>(reflH), false, 1,
        bgfx::TextureFormat::RGBA16F,
        BGFX_TEXTURE_RT | BGFX_TEXTURE_RT_MSAA_X4 |
            BGFX_SAMPLER_U_CLAMP | BGFX_SAMPLER_V_CLAMP);
    reflDepth = bgfx::createTexture2D(
        static_cast<uint16_t>(reflW), static_cast<uint16_t>(reflH), false, 1,
        bgfx::TextureFormat::D32F,
        BGFX_TEXTURE_RT_WRITE_ONLY | BGFX_TEXTURE_RT_MSAA_X4);
    {
        bgfx::TextureHandle fbTex[2] = {reflTex, reflDepth};
        reflFB = bgfx::createFrameBuffer(2, fbTex, true);
    }
    {
        const uint8_t white[4] = {255, 255, 255, 255};
        whiteTex = bgfx::createTexture2D(
            1, 1, false, 1, bgfx::TextureFormat::RGBA8,
            BGFX_SAMPLER_U_CLAMP | BGFX_SAMPLER_V_CLAMP, bgfx::copy(white, 4));
    }

    bloomW = std::max(1, width / 2);
    bloomH = std::max(1, height / 2);
    makeColorRT(bloomATex, bloomAFB, bgfx::TextureFormat::RGBA16F,
                static_cast<uint16_t>(bloomW), static_cast<uint16_t>(bloomH));
    makeColorRT(bloomBTex, bloomBFB, bgfx::TextureFormat::RGBA16F,
                static_cast<uint16_t>(bloomW), static_cast<uint16_t>(bloomH));

    makeColorRT(ldrTex, ldrFB, bgfx::TextureFormat::RGBA8, w, h);
    makeColorRT(fxaaTex, fxaaFB, bgfx::TextureFormat::RGBA8, w, h);

    readbackTex = bgfx::createTexture2D(w, h, false, 1, bgfx::TextureFormat::RGBA8,
        BGFX_TEXTURE_BLIT_DST | BGFX_TEXTURE_READ_BACK);

    if (!bgfx::isValid(gbufFB) || !bgfx::isValid(aoRawFB) || !bgfx::isValid(aoTempFB) ||
        !bgfx::isValid(aoBlurFB) || !bgfx::isValid(bloomAFB) || !bgfx::isValid(bloomBFB) ||
        !bgfx::isValid(ldrFB) || !bgfx::isValid(fxaaFB) || !bgfx::isValid(readbackTex) ||
        !bgfx::isValid(reflFB) || !bgfx::isValid(whiteTex)) {
        setError(error, "failed to create post-processing framebuffers");
        return false;
    }

    for (auto& buffer : readbackRGBA) {
        buffer.resize(static_cast<size_t>(width) * height * 4);
    }
    readbackSubmitSlot = 0;
    hasCompletedReadback = false;
    return true;
}

void BgfxRenderer::Impl::setupStaticViews() {
    const uint16_t w = static_cast<uint16_t>(width);
    const uint16_t h = static_cast<uint16_t>(height);

    for (int i = 0; i < kShadowCascades; ++i) {
        const bgfx::ViewId view = static_cast<bgfx::ViewId>(kViewShadow0 + i);
        bgfx::setViewRect(view, 0, 0,
                          static_cast<uint16_t>(kShadowSize), static_cast<uint16_t>(kShadowSize));
        bgfx::setViewFrameBuffer(view, shadowFB[i]);
        bgfx::setViewClear(view, BGFX_CLEAR_COLOR | BGFX_CLEAR_DEPTH, 0xffffffff, 1.0f, 0);
    }

    bgfx::setViewRect(kViewGbuffer, 0, 0, w, h);
    bgfx::setViewFrameBuffer(kViewGbuffer, gbufFB);
    bgfx::setViewClear(kViewGbuffer, BGFX_CLEAR_COLOR | BGFX_CLEAR_DEPTH, 0x00000000, 1.0f, 0);

    bgfx::setViewRect(kViewSsao, 0, 0, w, h);
    bgfx::setViewFrameBuffer(kViewSsao, aoRawFB);
    bgfx::setViewClear(kViewSsao, BGFX_CLEAR_COLOR, 0xffffffff, 1.0f, 0);

    bgfx::setViewRect(kViewSsaoBlurH, 0, 0, w, h);
    bgfx::setViewFrameBuffer(kViewSsaoBlurH, aoTempFB);

    bgfx::setViewRect(kViewSsaoBlurV, 0, 0, w, h);
    bgfx::setViewFrameBuffer(kViewSsaoBlurV, aoBlurFB);

    bgfx::setViewRect(kViewReflection, 0, 0,
                      static_cast<uint16_t>(reflW), static_cast<uint16_t>(reflH));
    bgfx::setViewFrameBuffer(kViewReflection, reflFB);
    bgfx::setViewClear(kViewReflection, BGFX_CLEAR_COLOR | BGFX_CLEAR_DEPTH, 0x000000ff, 1.0f, 0);

    bgfx::setViewRect(kViewMain, 0, 0, w, h);
    bgfx::setViewFrameBuffer(kViewMain, hdrFB);
    bgfx::setViewClear(kViewMain, BGFX_CLEAR_COLOR | BGFX_CLEAR_DEPTH, 0x000000ff, 1.0f, 0);

    bgfx::setViewRect(kViewBloomPrefilter, 0, 0,
                      static_cast<uint16_t>(bloomW), static_cast<uint16_t>(bloomH));
    bgfx::setViewFrameBuffer(kViewBloomPrefilter, bloomAFB);
    bgfx::setViewClear(kViewBloomPrefilter, BGFX_CLEAR_NONE);

    bgfx::setViewRect(kViewBloomBlurH, 0, 0,
                      static_cast<uint16_t>(bloomW), static_cast<uint16_t>(bloomH));
    bgfx::setViewFrameBuffer(kViewBloomBlurH, bloomBFB);
    bgfx::setViewClear(kViewBloomBlurH, BGFX_CLEAR_NONE);

    bgfx::setViewRect(kViewBloomBlurV, 0, 0,
                      static_cast<uint16_t>(bloomW), static_cast<uint16_t>(bloomH));
    bgfx::setViewFrameBuffer(kViewBloomBlurV, bloomAFB);
    bgfx::setViewClear(kViewBloomBlurV, BGFX_CLEAR_NONE);

    bgfx::setViewRect(kViewTonemap, 0, 0, w, h);
    bgfx::setViewFrameBuffer(kViewTonemap, ldrFB);
    bgfx::setViewClear(kViewTonemap, BGFX_CLEAR_NONE);

    bgfx::setViewRect(kViewFxaa, 0, 0, w, h);
    bgfx::setViewFrameBuffer(kViewFxaa, fxaaFB);
    bgfx::setViewClear(kViewFxaa, BGFX_CLEAR_NONE);

    if (windowed) {
        bgfx::setViewRect(kViewPresent, 0, 0, w, h);
        bgfx::setViewFrameBuffer(kViewPresent, BGFX_INVALID_HANDLE);
        bgfx::setViewClear(kViewPresent, BGFX_CLEAR_COLOR, 0x000000ff, 1.0f, 0);
    }
}

void BgfxRenderer::Impl::submitConeGeometry(bgfx::ViewId view, bgfx::ProgramHandle prog,
                                            bool withMaterials) {
    for (const auto& cone : cones) {
        const int type = std::max(0, std::min(2, cone.type));
        const ConeGpu& gpu = coneGpu[type];
        const auto& asset = coneAssets[type];

        const float yaw = hash2(static_cast<int>(std::lround(cone.x * 100.0f)),
                                static_cast<int>(std::lround(cone.y * 100.0f)), 9001U) *
                          (2.0f * kPi);
        const Mat4 model = matTranslationYaw(cone.x, cone.y, yaw);
        bgfx::setTransform(model.m);

        // Cone plastic.
        bgfx::setVertexBuffer(0, gpu.vb);
        bgfx::setIndexBuffer(gpu.coneIB);
        if (withMaterials) {
            const float baseColor[4] = {
                asset.coneColor[0], asset.coneColor[1], asset.coneColor[2], asset.coneRoughness};
            const float solidParams[4] = {asset.coneReflectance, 0.0f, 1.0f, 0.0f};
            const float surfaceParams[4] = {0.0f, 0.15f, 0.0f, 0.0f};
            const float emissive[4] = {0.0f, 0.0f, 0.0f, 1.0f};
            bgfx::setUniform(u_baseColor, baseColor);
            bgfx::setUniform(u_solidParams, solidParams);
            bgfx::setUniform(u_surfaceParams, surfaceParams);
            bgfx::setUniform(u_emissive, emissive);
        }
        bgfx::submit(view, prog, 0, BGFX_DISCARD_NONE);

        // Reflective band.
        bgfx::setVertexBuffer(0, gpu.vb);
        bgfx::setIndexBuffer(gpu.bandIB);
        if (withMaterials) {
            const float baseColor[4] = {
                asset.bandColor[0], asset.bandColor[1], asset.bandColor[2], asset.bandRoughness};
            const float solidParams[4] = {asset.bandReflectance, 0.0f, 1.0f, 0.0f};
            const float surfaceParams[4] = {0.0f, 0.15f, 0.0f, 0.0f};
            const float emissive[4] = {
                asset.bandEmissive[0], asset.bandEmissive[1], asset.bandEmissive[2], 1.0f};
            bgfx::setUniform(u_baseColor, baseColor);
            bgfx::setUniform(u_solidParams, solidParams);
            bgfx::setUniform(u_surfaceParams, surfaceParams);
            bgfx::setUniform(u_emissive, emissive);
        }
        bgfx::submit(view, prog, 0, BGFX_DISCARD_NONE);
    }
}

void BgfxRenderer::Impl::submitCarGeometry(bgfx::ViewId view, bgfx::ProgramHandle prog,
                                           bool withMaterials) {
    if (!hasCar) return;
    Mat4 model = matTranslationYaw(vehicleX, vehicleY, vehicleYaw);
    model.m[14] = vehicleZ;
    const Mat4 steerRot = matRotationZ(steering);
    for (const auto& chunk : carChunks) {
        if (chunk.indexCount == 0) continue;
        Mat4 m = model;
        if (chunk.steerable) {
            const Mat4 toPivot = matTranslation(chunk.pivotX, chunk.pivotY, 0.0f);
            const Mat4 fromPivot = matTranslation(-chunk.pivotX, -chunk.pivotY, 0.0f);
            m = matMul(model, matMul(toPivot, matMul(steerRot, fromPivot)));
        }
        bgfx::setTransform(m.m);
        bgfx::setVertexBuffer(0, chunk.vb);
        bgfx::setIndexBuffer(chunk.ib);
        if (withMaterials) {
            bgfx::setUniform(u_baseColor, chunk.baseColor);
            const float solidParams[4] = {
                chunk.reflectance, chunk.metallic, 1.0f, static_cast<float>(chunk.materialClass)};
            const float surfaceParams[4] = {
                chunk.clearcoat, chunk.clearcoatRoughness, 0.0f, 0.0f};
            const float emissive[4] = {0.0f, 0.0f, 0.0f, 1.0f};
            bgfx::setUniform(u_solidParams, solidParams);
            bgfx::setUniform(u_surfaceParams, surfaceParams);
            bgfx::setUniform(u_emissive, emissive);
        }
        bgfx::submit(view, prog, 0, BGFX_DISCARD_NONE);
    }
}

void BgfxRenderer::Impl::submitScene(const CameraPose& pose, const Mat4& view,
                                     const Mat4& proj,
                                     const Mat4 cascadeViewProj[kShadowCascades],
                                     const float camRight[3], const float camUp[3],
                                     bool writeReadback) {
    // ---- Shadow cascades ----
    const float shadowDepthScale = homogeneousDepth ? 0.5f : 1.0f;
    const float shadowDepthBias = homogeneousDepth ? 0.5f : 0.0f;
    const float shadowDepthParams[4] = {shadowDepthScale, shadowDepthBias, 0.0f, 0.0f};
    for (int i = 0; i < kShadowCascades; ++i) {
        const bgfx::ViewId viewId = static_cast<bgfx::ViewId>(kViewShadow0 + i);
        bgfx::setUniform(u_shadowDepth, shadowDepthParams);
        bgfx::setState(kStateGeometry);
        if (cones.empty() && !hasCar) {
            // bgfx skips views with zero draws, which would leave shadow maps uninitialized.
            // Submit a draw with all color/depth writes disabled so the render pass runs
            // its clear-to-1.0 and never casts a shadow itself.
            bgfx::setTransform(matIdentity().m);
            bgfx::setVertexBuffer(0, groundVB);
            bgfx::setIndexBuffer(groundIB);
            bgfx::setState(BGFX_STATE_DEPTH_TEST_LESS | BGFX_STATE_CULL_CW);
            bgfx::submit(viewId, progShadow, 0, BGFX_DISCARD_NONE);
        }
        submitConeGeometry(viewId, progShadow, false);
        submitCarGeometry(viewId, progShadow, false);
    }

    // ---- G-buffer prepass ----
    bgfx::setViewTransform(kViewGbuffer, view.m, proj.m);
    bgfx::setVertexBuffer(0, groundVB);
    bgfx::setIndexBuffer(groundIB);
    bgfx::setTransform(matTranslationYaw(pose.px, pose.py, 0.0f).m);
    bgfx::setState(kStateGeometry);
    bgfx::submit(kViewGbuffer, progGbuffer, 0, BGFX_DISCARD_NONE);
    bgfx::setState(kStateGeometry);
    submitConeGeometry(kViewGbuffer, progGbuffer, false);
    bgfx::setState(kStateGeometry);
    submitCarGeometry(kViewGbuffer, progGbuffer, false);

    // ---- SSAO ----
    {
        const float aoParams[4] = {0.30f, 0.010f, 0.45f, 60.0f};
        const float aoProj[4] = {proj.m[0], proj.m[5], 1.25f, 16.0f};
        bgfx::setUniform(u_aoParams, aoParams);
        bgfx::setUniform(u_aoProj, aoProj);
        bgfx::setUniform(u_aoKernel, aoKernel, 16);
        bgfx::setTexture(0, s_gbuf, gbufTex);
        bgfx::setVertexBuffer(0, fullscreenVB);
        bgfx::setIndexBuffer(fullscreenIB);
        bgfx::setState(kStateFullscreen);
        bgfx::submit(kViewSsao, progSsao, 0, BGFX_DISCARD_NONE);

        const float blurH[4] = {1.0f / static_cast<float>(width), 0.0f, 0.0f, 0.0f};
        bgfx::setUniform(u_blurParams, blurH);
        bgfx::setTexture(0, s_aoInput, aoRawTex);
        bgfx::setTexture(1, s_gbuf, gbufTex);
        bgfx::setVertexBuffer(0, fullscreenVB);
        bgfx::setIndexBuffer(fullscreenIB);
        bgfx::setState(kStateFullscreen);
        bgfx::submit(kViewSsaoBlurH, progSsaoBlur, 0, BGFX_DISCARD_NONE);

        const float blurV[4] = {0.0f, 1.0f / static_cast<float>(height), 0.0f, 0.0f};
        bgfx::setUniform(u_blurParams, blurV);
        bgfx::setTexture(0, s_aoInput, aoTempTex);
        bgfx::setTexture(1, s_gbuf, gbufTex);
        bgfx::setVertexBuffer(0, fullscreenVB);
        bgfx::setIndexBuffer(fullscreenIB);
        bgfx::setState(kStateFullscreen);
        bgfx::submit(kViewSsaoBlurV, progSsaoBlur, 0, BGFX_DISCARD_NONE);
    }

    // ---- Shared lighting uniforms (planar reflection + main pass) ----
    const float sunDir[4] = {kSunDirArr[0], kSunDirArr[1], kSunDirArr[2], 0.0f};
    const float sunColor[4] = {1.0f * kSunIntensity, 0.955f * kSunIntensity,
                               0.88f * kSunIntensity, 0.0f};
    // Direct sun calibrated to Filament; IBL shading intensity tuned to match
    // reference ground/cone shading (skybox itself still uses the 800 lux env scale).
    const float iblParams[4] = {kIblShadingIntensity, 0.0f, 0.0f, 0.0f};
    const float shadowParams[4] = {shadowDepthScale, shadowDepthBias, 0.0006f, 0.0f};
    const float shadowTexel[4] = {1.0f / static_cast<float>(kShadowSize),
                                  1.0f / static_cast<float>(kShadowSize), 0.04f, 0.0f};
    const float splits[4] = {
        kShadowFar * kShadowSplitPositions[0],
        kShadowFar * kShadowSplitPositions[1],
        kShadowFar * kShadowSplitPositions[2],
        kShadowFar};
    const float camPos[4] = {pose.px, pose.py, pose.pz, 1.0f};
    const float fogParams[4] = {0.004f, 0.008f, 0.0f, 0.90f};
    const float fogParams2[4] = {28.0f, 340.0f, 60.0f, 4.0f};
    const float fogColor[4] = {0.62f, 0.72f, 0.86f, 1.0f};

    bgfx::setUniform(u_sunDir, sunDir);
    bgfx::setUniform(u_sunColor, sunColor);
    bgfx::setUniform(u_iblParams, iblParams);
    bgfx::setUniform(u_shadowParams, shadowParams);
    bgfx::setUniform(u_shadowTexel, shadowTexel);
    bgfx::setUniform(u_cascadeSplits, splits);
    bgfx::setUniform(u_camPos, camPos);
    bgfx::setUniform(u_fogParams, fogParams);
    bgfx::setUniform(u_fogParams2, fogParams2);
    bgfx::setUniform(u_fogColor, fogColor);
    for (int i = 0; i < kShadowCascades; ++i) {
        bgfx::setUniform(u_shadowMtx[i], cascadeViewProj[i].m);
    }

    // Samplers shared by ground and solid PBR (also used by the reflection pass).
    for (int i = 0; i < kShadowCascades; ++i) {
        bgfx::setTexture(static_cast<uint8_t>(6 + i), s_shadow[i], shadowColor[i]);
    }
    bgfx::setTexture(2, s_irradiance, irradianceCube);
    bgfx::setTexture(3, s_prefiltered, prefilteredCube);
    bgfx::setTexture(4, s_brdfLut, brdfLut);

    // ---- Planar reflection pass (mirror plane z = 0) ----
    // Renders sky + cones + vehicle from the reflected camera (view * mirrorZ),
    // skipping the ground itself. The reflection is sampled by the ground shader
    // at the same screen UV, since the reflection view shares the main projection.
    {
        Mat4 mirrorZ = matIdentity();
        mirrorZ.m[10] = -1.0f;
        const Mat4 reflView = matMul(view, mirrorZ);
        bgfx::setViewTransform(kViewReflection, reflView.m, proj.m);

        // Screen-space AO is meaningless for the mirrored geometry; use white.
        bgfx::setTexture(5, s_ao, whiteTex);

        // Mirrored skybox: camera basis reflected across z = 0.
        float fwd[3] = {pose.fx, pose.fy, -pose.fz};
        normalize3(fwd[0], fwd[1], fwd[2]);
        float up[3] = {pose.ux, pose.uy, -pose.uz};
        normalize3(up[0], up[1], up[2]);
        const float reflFwd[4] = {fwd[0], fwd[1], fwd[2], 0.0f};
        const float reflRight[4] = {camRight[0], camRight[1], -camRight[2], 0.0f};
        const float reflUp[4] = {up[0], up[1], up[2], 0.0f};
        const float skyParams[4] = {tanHalfFovX, tanHalfFovY, kIblIntensity, 0.0f};
        bgfx::setUniform(u_camFwd, reflFwd);
        bgfx::setUniform(u_camRight, reflRight);
        bgfx::setUniform(u_camUp, reflUp);
        bgfx::setUniform(u_skyParams, skyParams);
        bgfx::setTexture(0, s_skyCube, skyCube);
        bgfx::setVertexBuffer(0, fullscreenVB);
        bgfx::setIndexBuffer(fullscreenIB);
        bgfx::setState(kStateReflectionSky);
        bgfx::submit(kViewReflection, progSky, 0, BGFX_DISCARD_NONE);

        bgfx::setState(kStateReflectionGeometry);
        submitConeGeometry(kViewReflection, progPbrSolid, true);
        bgfx::setState(kStateReflectionGeometry);
        submitCarGeometry(kViewReflection, progPbrSolid, true);
    }

    // ---- Main HDR forward pass ----
    bgfx::setViewTransform(kViewMain, view.m, proj.m);
    bgfx::setTexture(5, s_ao, aoBlurTex);

    // Skybox (fullscreen).
    {
        float fwd[3] = {pose.fx, pose.fy, pose.fz};
        normalize3(fwd[0], fwd[1], fwd[2]);
        float up[3] = {pose.ux, pose.uy, pose.uz};
        normalize3(up[0], up[1], up[2]);
        const float camFwd[4] = {fwd[0], fwd[1], fwd[2], 0.0f};
        const float rightVec[4] = {camRight[0], camRight[1], camRight[2], 0.0f};
        const float upVec[4] = {camUp[0], camUp[1], camUp[2], 0.0f};
        const float skyParams[4] = {tanHalfFovX, tanHalfFovY, kIblIntensity, 0.0f};
        bgfx::setUniform(u_camFwd, camFwd);
        bgfx::setUniform(u_camRight, rightVec);
        bgfx::setUniform(u_camUp, upVec);
        bgfx::setUniform(u_skyParams, skyParams);
        bgfx::setTexture(0, s_skyCube, skyCube);
        bgfx::setVertexBuffer(0, fullscreenVB);
        bgfx::setIndexBuffer(fullscreenIB);
        bgfx::setState(kStateSky);
        bgfx::submit(kViewMain, progSky, 0, BGFX_DISCARD_NONE);
    }

    // Ground (asphalt pavement).
    {
        const float tileParams[4] = {
            std::max(0.1f, asphaltParams.tile_meters),
            asphaltParams.parallax_depth_m,
            asphaltParams.normal_strength,
            asphaltParams.parallax_enabled ? 1.0f : 0.0f};
        const float matParams[4] = {
            asphaltParams.albedo_scale,
            asphaltParams.roughness_offset,
            clampf(asphaltParams.wetness, 0.0f, 1.0f),
            std::max(0.0f, asphaltParams.sparkle_strength)};
        // Aerial perspective color is sampled directly from the skybox cubemap so
        // distant asphalt converges to the exact sky radiance at the horizon.
        // Extinction 2.2e-4 /m ~ 15 dB/km (clear-day aerosol), so asphalt detail
        // stays legible out to the mid field and only the far clip blends to sky.
        const float atmoParams[4] = {kIblIntensity, 0.00022f, 500.0f, 1.0f};
        // Planar reflection: x = enable, y = puddle reflection weight, z/w unused.
        const float reflParams[4] = {1.0f, 1.0f, 0.0f, 0.0f};
        bgfx::setUniform(u_asphaltTileParams, tileParams);
        bgfx::setUniform(u_asphaltMatParams, matParams);
        bgfx::setUniform(u_atmoParams, atmoParams);
        bgfx::setUniform(u_reflParams, reflParams);
        bgfx::setTexture(0, s_albedo, groundAlbedoTex);
        bgfx::setTexture(1, s_normal, groundNormalTex);
        bgfx::setTexture(10, s_surface, groundSurfaceTex);
        bgfx::setTexture(11, s_skyCubeGround, skyCube);
        bgfx::setTexture(12, s_reflection, reflTex);
    }
    bgfx::setTransform(matTranslationYaw(pose.px, pose.py, 0.0f).m);
    bgfx::setVertexBuffer(0, groundVB);
    bgfx::setIndexBuffer(groundIB);
    bgfx::setState(kStateGeometryMsaa);
    bgfx::submit(kViewMain, progPbrGround, 0, BGFX_DISCARD_NONE);

    // Cones.
    bgfx::setState(kStateGeometryMsaa);
    submitConeGeometry(kViewMain, progPbrSolid, true);

    // Vehicle body.
    bgfx::setState(kStateGeometryMsaa);
    submitCarGeometry(kViewMain, progPbrSolid, true);

    // ---- Bloom ----
    {
        const float bloomParams[4] = {700.0f, 200.0f,
            1.0f / static_cast<float>(width), 1.0f / static_cast<float>(height)};
        bgfx::setUniform(u_bloomParams, bloomParams);
        bgfx::setTexture(0, s_hdr, hdrTex);
        bgfx::setVertexBuffer(0, fullscreenVB);
        bgfx::setIndexBuffer(fullscreenIB);
        bgfx::setState(kStateFullscreen);
        bgfx::submit(kViewBloomPrefilter, progBloomPrefilter, 0, BGFX_DISCARD_NONE);

        const float dirH[4] = {1.0f / static_cast<float>(bloomW), 0.0f, 0.0f, 0.0f};
        bgfx::setUniform(u_bloomDir, dirH);
        bgfx::setTexture(0, s_bloom, bloomATex);
        bgfx::setVertexBuffer(0, fullscreenVB);
        bgfx::setIndexBuffer(fullscreenIB);
        bgfx::setState(kStateFullscreen);
        bgfx::submit(kViewBloomBlurH, progBloomBlur, 0, BGFX_DISCARD_NONE);

        const float dirV[4] = {0.0f, 1.0f / static_cast<float>(bloomH), 0.0f, 0.0f};
        bgfx::setUniform(u_bloomDir, dirV);
        bgfx::setTexture(0, s_bloom, bloomBTex);
        bgfx::setVertexBuffer(0, fullscreenVB);
        bgfx::setIndexBuffer(fullscreenIB);
        bgfx::setState(kStateFullscreen);
        bgfx::submit(kViewBloomBlurV, progBloomBlur, 0, BGFX_DISCARD_NONE);
    }

    // ---- Tone mapping ----
    {
        const float tonemap[4] = {kExposure, 0.045f, 1.02f, 1.02f};
        bgfx::setUniform(u_tonemap, tonemap);
        bgfx::setTexture(0, s_hdr, hdrTex);
        bgfx::setTexture(1, s_bloom, bloomATex);
        bgfx::setVertexBuffer(0, fullscreenVB);
        bgfx::setIndexBuffer(fullscreenIB);
        bgfx::setState(kStateFullscreen);
        bgfx::submit(kViewTonemap, progTonemap, 0, BGFX_DISCARD_NONE);
    }

    // ---- FXAA ----
    {
        const float fxaaParams[4] = {1.0f / static_cast<float>(width),
                                     1.0f / static_cast<float>(height), 0.75f, 0.0f};
        bgfx::setUniform(u_fxaaParams, fxaaParams);
        bgfx::setTexture(0, s_ldr, ldrTex);
        bgfx::setVertexBuffer(0, fullscreenVB);
        bgfx::setIndexBuffer(fullscreenIB);
        bgfx::setState(kStateFullscreen);
        bgfx::submit(kViewFxaa, progFxaa, 0, BGFX_DISCARD_NONE);
    }

    // ---- Window present (on-screen) ----
    if (windowed) {
        bgfx::setTexture(0, s_ldr, fxaaTex);
        bgfx::setVertexBuffer(0, fullscreenVB);
        bgfx::setIndexBuffer(fullscreenIB);
        bgfx::setState(kStateFullscreen);
        bgfx::submit(kViewPresent, progPresent, 0, BGFX_DISCARD_NONE);
    }

    // ---- Readback blit ----
    if (writeReadback) {
        bgfx::blit(kViewBlit, {.handle = readbackTex}, {.handle = fxaaTex});
    }
}

void BgfxRenderer::Impl::destroy() {
    if (!initialized) return;
    bgfx::shutdown();
    initialized = false;
}

bool BgfxRenderer::initialize(int w, int h, float fov, const std::string& assets,
                              std::string* error, const AsphaltParams& asphaltParamsIn,
                              const NativeWindow* native_window) {
    if (!impl_) impl_ = std::make_unique<Impl>();
    Impl& d = *impl_;

    if (w <= 0 || h <= 0 || fov <= 1.0f || fov >= 179.0f) {
        Impl::setError(error, "invalid renderer dimensions or FOV");
        return false;
    }

    d.windowed = native_window != nullptr && native_window->valid();
    d.asphaltParams = asphaltParamsIn;
    d.width = w;
    d.height = h;
    d.fovDeg = fov;
    d.aspect = static_cast<float>(w) / static_cast<float>(h);
    d.tanHalfFovX = std::tan(fov * kPi / 180.0f * 0.5f);
    d.tanHalfFovY = d.tanHalfFovX / d.aspect;
    d.assetsDir = assets;

    // Load cone assets before touching the GPU.
    {
        static const char* kConeNames[3] = {"blue", "yellow", "big_orange"};
        for (int i = 0; i < 3; ++i) {
            const std::string path = d.assetsDir + "/models/" + kConeNames[i] + "_cone.glb";
            std::string loadErr;
            if (!cone_glb::load(path, d.coneAssets[i], &loadErr)) {
                Impl::setError(error, "failed to load cone asset '" + path + "': " + loadErr);
                return false;
            }
        }
    }

    // Initialize bgfx (Vulkan): headless offscreen, or on-screen when a native window is given.
    {
        static BgfxLogCallback logCallback;
        bgfx::Init init;
        init.callback = &logCallback;
        init.type = bgfx::RendererType::Vulkan;
        if (d.windowed) {
            init.swapChain.width = static_cast<uint32_t>(w);
            init.swapChain.height = static_cast<uint32_t>(h);
            init.swapChain.nwh = native_window->window;
            init.swapChain.ndt = native_window->display;
            if (native_window->type == NativeWindowType::Wayland) {
                init.platformData.type = bgfx::NativeWindowHandleType::Wayland;
            }
        } else {
            init.swapChain.width = 0;
            init.swapChain.height = 0;
            init.swapChain.nwh = nullptr;
        }
        if (!bgfx::init(init)) {
            Impl::setError(error, d.windowed
                                      ? "bgfx::init(Vulkan, windowed) failed"
                                      : "bgfx::init(Vulkan) failed");
            return false;
        }
        d.initialized = true;
        const bgfx::Caps* caps = bgfx::getCaps();
        d.homogeneousDepth = caps->homogeneousDepth;
    }

    // Sun direction normalization.
    normalize3(kSunDirArr[0], kSunDirArr[1], kSunDirArr[2]);

    // AO hemisphere kernel (deterministic golden-angle spiral).
    for (int i = 0; i < 16; ++i) {
        const float t = (static_cast<float>(i) + 0.5f) / 16.0f;
        const float r = std::sqrt(t);
        const float phi = static_cast<float>(i) * 2.39996323f;
        const float scale = 0.15f + 0.85f * t * t;
        d.aoKernel[i][0] = r * std::cos(phi) * scale;
        d.aoKernel[i][1] = r * std::sin(phi) * scale;
        d.aoKernel[i][2] = std::sqrt(std::max(0.0f, 1.0f - r * r)) * scale;
        d.aoKernel[i][3] = 1.0f;
    }

    if (!d.createUniforms(error) || !d.createPrograms(error) ||
        !d.createGeometry(error) || !d.createEnvironment(error) ||
        !d.createRenderTargets(error)) {
        d.destroy();
        return false;
    }

    d.setupStaticViews();
    if (error) error->clear();
    return true;
}

void BgfxRenderer::shutdown() {
    if (impl_) impl_->destroy();
}

int BgfxRenderer::width() const { return impl_ ? impl_->width : 0; }
int BgfxRenderer::height() const { return impl_ ? impl_->height : 0; }

bool BgfxRenderer::setCones(const std::vector<TrafficCone>& cones, std::string* error) {
    if (!impl_ || !impl_->initialized) {
        if (error) *error = "renderer not initialized";
        return false;
    }
    impl_->cones = cones;
    if (error) error->clear();
    return true;
}

bool BgfxRenderer::setVehiclePose(float x, float y, float z, float yaw, std::string* error) {
    if (!impl_ || !impl_->initialized) {
        if (error) *error = "renderer not initialized";
        return false;
    }
    impl_->vehicleX = x;
    impl_->vehicleY = y;
    impl_->vehicleZ = z;
    impl_->vehicleYaw = yaw;
    if (error) error->clear();
    return true;
}

bool BgfxRenderer::setSteering(float steer_rad, std::string* error) {
    if (!impl_ || !impl_->initialized) {
        if (error) *error = "renderer not initialized";
        return false;
    }
    impl_->steering = steer_rad;
    if (error) error->clear();
    return true;
}

bool BgfxRenderer::render(const CameraPose& pose, uint8_t* rgb_out, size_t rgb_out_size,
                          std::string* error) {
    if (!impl_ || !impl_->initialized) {
        if (error) *error = "renderer not initialized";
        return false;
    }
    Impl& d = *impl_;
    const size_t expected = static_cast<size_t>(d.width) * d.height * 3;
    const bool writeReadback = rgb_out != nullptr;
    if (writeReadback && rgb_out_size < expected) {
        if (error) *error = "output buffer too small";
        return false;
    }

    // Build camera basis.
    float fwd[3] = {pose.fx, pose.fy, pose.fz};
    normalize3(fwd[0], fwd[1], fwd[2]);
    float upIn[3] = {pose.ux, pose.uy, pose.uz};
    normalize3(upIn[0], upIn[1], upIn[2]);
    float right[3] = {
        fwd[1] * upIn[2] - fwd[2] * upIn[1],
        fwd[2] * upIn[0] - fwd[0] * upIn[2],
        fwd[0] * upIn[1] - fwd[1] * upIn[0],
    };
    normalize3(right[0], right[1], right[2]);
    float up[3] = {
        right[1] * fwd[2] - right[2] * fwd[1],
        right[2] * fwd[0] - right[0] * fwd[2],
        right[0] * fwd[1] - right[1] * fwd[0],
    };
    normalize3(up[0], up[1], up[2]);

    const float eye[3] = {pose.px, pose.py, pose.pz};
    const float at[3] = {pose.px + fwd[0], pose.py + fwd[1], pose.pz + fwd[2]};
    Mat4 view = matLookAtRH(eye, at, up);
    Mat4 proj = matPerspectiveRH(d.fovDeg * kPi / 180.0f, d.aspect, 0.10f, 500.0f,
                                 d.homogeneousDepth);

    // Cascaded shadow matrices.
    Mat4 cascadeViewProj[kShadowCascades];
    const float splits[4] = {
        kShadowFar * kShadowSplitPositions[0],
        kShadowFar * kShadowSplitPositions[1],
        kShadowFar * kShadowSplitPositions[2],
        kShadowFar};
    const float p00 = proj.m[0];
    const float p11 = proj.m[5];
    for (int c = 0; c < kShadowCascades; ++c) {
        const float nearD = c == 0 ? 0.10f : splits[c - 1];
        const float farD = splits[c];
        Vec3f corners[8];
        int idx = 0;
        for (int di = 0; di < 2; ++di) {
            const float depth = di == 0 ? nearD : farD;
            for (int sy = 0; sy < 2; ++sy) {
                for (int sx = 0; sx < 2; ++sx) {
                    const float ndcX = sx == 0 ? -1.0f : 1.0f;
                    const float ndcY = sy == 0 ? -1.0f : 1.0f;
                    const float lx = ndcX * depth / p00;
                    const float ly = ndcY * depth / p11;
                    corners[idx++] = {
                        pose.px + right[0] * lx + up[0] * ly + fwd[0] * depth,
                        pose.py + right[1] * lx + up[1] * ly + fwd[1] * depth,
                        pose.pz + right[2] * lx + up[2] * ly + fwd[2] * depth,
                    };
                }
            }
        }
        Vec3f center{0, 0, 0};
        for (const auto& p : corners) { center.x += p.x; center.y += p.y; center.z += p.z; }
        center.x *= 0.125f; center.y *= 0.125f; center.z *= 0.125f;

        const float lightDir[3] = {kSunDirArr[0], kSunDirArr[1], kSunDirArr[2]};
        const float eyeOffset = 300.0f;
        const float lightEye[3] = {
            center.x + lightDir[0] * eyeOffset,
            center.y + lightDir[1] * eyeOffset,
            center.z + lightDir[2] * eyeOffset,
        };
        const float lightAt[3] = {center.x, center.y, center.z};
        const float upWorld[3] = {0.0f, 0.0f, 1.0f};
        Mat4 lightView = matLookAtRH(lightEye, lightAt, upWorld);

        float minX = 1e30f, maxX = -1e30f;
        float minY = 1e30f, maxY = -1e30f;
        float minZ = 1e30f, maxZ = -1e30f;
        for (const auto& p : corners) {
            float vp[4];
            matTransformPoint(lightView, p.x, p.y, p.z, vp);
            minX = std::min(minX, vp[0]); maxX = std::max(maxX, vp[0]);
            minY = std::min(minY, vp[1]); maxY = std::max(maxY, vp[1]);
            minZ = std::min(minZ, vp[2]); maxZ = std::max(maxZ, vp[2]);
        }
        const float margin = 0.05f + 0.002f * std::max(maxX - minX, maxY - minY);
        // Texel snapping for stable shadows.
        const float extentX = (maxX - minX) + 2.0f * margin;
        const float extentY = (maxY - minY) + 2.0f * margin;
        const float texelX = extentX / static_cast<float>(kShadowSize);
        const float texelY = extentY / static_cast<float>(kShadowSize);
        const float cx = 0.5f * (minX + maxX);
        const float cy = 0.5f * (minY + maxY);
        const float halfX = 0.5f * extentX;
        const float halfY = 0.5f * extentY;
        const float snappedCx = std::floor(cx / texelX) * texelX;
        const float snappedCy = std::floor(cy / texelY) * texelY;
        const float nearDist = -maxZ - margin;
        const float farDist = -minZ + margin;
        Mat4 lightProj = matOrthoRH(snappedCx - halfX, snappedCx + halfX,
                                    snappedCy - halfY, snappedCy + halfY,
                                    std::max(nearDist, 0.1f), std::max(farDist, nearDist + 0.2f),
                                    d.homogeneousDepth);
        Mat4 lightViewProj = matMul(lightProj, lightView);

        const bgfx::ViewId viewId = static_cast<bgfx::ViewId>(kViewShadow0 + c);
        bgfx::setViewTransform(viewId, lightView.m, lightProj.m);
        cascadeViewProj[c] = lightViewProj;
    }

    static const bool kTiming = std::getenv("CAM_TIMING") != nullptr;
    auto nowMs = []() {
        return std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    };
    const double t0 = kTiming ? nowMs() : 0.0;
    d.submitScene(pose, view, proj, cascadeViewProj, right, up, writeReadback);
    const double t1 = kTiming ? nowMs() : 0.0;

    if (!writeReadback) {
        bgfx::frame();
        if (error) error->clear();
        return true;
    }

    const int submitSlot = d.readbackSubmitSlot;
    const int outputSlot = 1 - submitSlot;
    const bool haveCompletedReadback = d.hasCompletedReadback;
    const uint32_t expectedFrame =
        bgfx::read({.handle = d.readbackTex}, d.readbackRGBA[submitSlot].data());
    uint32_t frame = bgfx::frame();
    int useSlot = submitSlot;
    if (!haveCompletedReadback) {
        const uint32_t readyFrame = expectedFrame > 0 ? expectedFrame - 1 : 0;
        int guard = 0;
        while (frame < readyFrame && guard++ < 128) {
            frame = bgfx::frame();
        }
        if (frame < readyFrame) {
            if (error) *error = "bgfx readback timed out";
            return false;
        }
        useSlot = submitSlot;
    } else {
        useSlot = outputSlot;
    }
    const double t2 = kTiming ? nowMs() : 0.0;

    const size_t pixels = static_cast<size_t>(d.width) * d.height;
    convertRgbaToRgb(d.readbackRGBA[useSlot].data(), rgb_out, pixels);
    d.readbackSubmitSlot = outputSlot;
    d.hasCompletedReadback = true;
    const double t3 = kTiming ? nowMs() : 0.0;
    if (kTiming) {
        static int cnt = 0;
        static double sSubmit = 0, sWait = 0, sConv = 0;
        sSubmit += t1 - t0; sWait += t2 - t1; sConv += t3 - t2;
        if (++cnt == 120) {
            std::fprintf(stderr, "[timing] submit=%.2f wait=%.2f convert=%.2f total=%.2f ms\n",
                         sSubmit / cnt, sWait / cnt, sConv / cnt, (sSubmit + sWait + sConv) / cnt);
            cnt = 0; sSubmit = sWait = sConv = 0;
        }
    }
    if (error) error->clear();
    return true;
}

// ---------------------------------------------------------------------------
// Public wrapper
// ---------------------------------------------------------------------------

BgfxRenderer::BgfxRenderer() = default;
BgfxRenderer::~BgfxRenderer() { shutdown(); }

} // namespace autofuture_sim