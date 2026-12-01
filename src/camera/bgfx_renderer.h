// In-process bgfx camera renderer for autofuture_sim.
//
// Replaces the previous out-of-process Filament render service: pure C++ (GCC/libstdc++),
// links bgfx/bx/bimg statically, renders offscreen with Vulkan and reads back RGB8 frames.
//
// Scene / look (calibrated against the Filament reference):
//   - Physically scaled multi-scale crushed-aggregate asphalt PBR (procedural Voronoi
//     gradation with basalt/granite/quartz mineral palette, or external maps),
//     parallax occlusion mapping + micro self-shadowing, dual-copy anti-tiling,
//     band-limited weathering (polished wear, oxidation, oil drips, cracks, sealant),
//     analytic-gradient macro undulation, stochastic footprint-filtered aggregate glints,
//     Oren-Nayar rough diffuse + multiple-scattering GGX, Toksvig + geometric specular AA,
//     optional two-layer wetness (pore darkening, water-film coat, basin puddles with
//     Fresnel sky IBL), exponential aerosol aerial perspective
//   - FSDS traffic cone assets loaded at runtime from models/*.glb
//   - Procedural physically-based sky cubemap (Hillaire 2020) + CPU-prefiltered IBL
//     (irradiance, GGX specular prefilter, BRDF LUT)
//   - 100000 lux directional sun with 4-cascade PCF soft shadow maps
//   - Screen-space ambient occlusion, bloom, ACES tone mapping + color grading, FXAA
//   - Physical camera exposure (f/10, 1/125 s, ISO 50), horizontal FOV projection

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace autofuture_sim {

// Native platform window handles:
//   X11:     display = Display*,      window = Window
//   Wayland: display = wl_display*,   window = wl_surface*
//   Win32:   display = nullptr,       window = HWND
// Passing a valid NativeWindow to initialize() enables on-screen presentation.
enum class NativeWindowType {
    X11,
    Wayland,
    Win32,
};

struct NativeWindow {
    NativeWindowType type = NativeWindowType::X11;
    void* display = nullptr;
    void* window = nullptr;

    bool valid() const {
        return window != nullptr &&
               (type == NativeWindowType::Win32 || display != nullptr);
    }
};

struct CameraPose {
    float px = 0.0f, py = 0.0f, pz = 0.0f;
    float fx = 1.0f, fy = 0.0f, fz = 0.0f;
    float ux = 0.0f, uy = 0.0f, uz = 1.0f;
};

struct TrafficCone {
    float x = 0.0f;
    float y = 0.0f;
    int type = 0; // 0 = blue, 1 = yellow, 2 = orange

    bool operator==(const TrafficCone& o) const {
        return x == o.x && y == o.y && type == o.type;
    }
};

// Asphalt pavement rendering configuration (camera simulation).
struct AsphaltParams {
    // Physical size (meters) covered by one repetition of the base aggregate maps.
    float tile_meters = 1.6f;
    // Procedural base map resolution (power of two, clamped to [512, 4096]).
    int texture_size = 2048;
    // Deterministic seed for the procedural asphalt synthesis.
    uint32_t seed = 2027;
    // Physical macro-texture relief depth (meters) spanned by height in [0, 1].
    // Real AC/SMA asphalt macro-texture depth (MPD) is typically ~0.8-2.5 mm; 3.0 mm
    // spans peak stone to bottom of binder crevice and drives both normals and POM.
    float parallax_depth_m = 0.0030f;
    // Multiplier on shading normal slopes (1.0 = physically calibrated gradients).
    float normal_strength = 1.0f;
    // Multiplier on dry linear base albedo.
    float albedo_scale = 1.0f;
    // Additive offset on dry roughness before clamping.
    float roughness_offset = 0.0f;
    // Surface wetness [0..1]: darkens porous binder, fills micro-voids and adds water coat.
    float wetness = 0.0f;
    // Aggregate micro-facet glint (sunlit quartz/feldspar sparkle) strength; 0 disables.
    float sparkle_strength = 0.80f;
    // Enable parallax occlusion mapping and parallax self-shadowing.
    bool parallax_enabled = true;
    // Optional external tileable PBR maps (PNG/JPG/TGA/DDS, decoded via bimg).
    // Empty fields fall back to the procedural layers. Standard tangent normal maps
    // (OpenGL +Y convention) and roughness maps (R channel, or G when packed as ORM) are expected.
    std::string external_albedo;
    std::string external_normal;
    std::string external_roughness;
};

class BgfxRenderer {
public:
    BgfxRenderer();
    ~BgfxRenderer();

    BgfxRenderer(const BgfxRenderer&) = delete;
    BgfxRenderer& operator=(const BgfxRenderer&) = delete;

    bool initialize(int width, int height, float horizontal_fov_deg,
                    const std::string& assets_dir, std::string* error,
                    const AsphaltParams& asphalt_params = AsphaltParams{},
                    const NativeWindow* native_window = nullptr);
    void shutdown();

    bool setCones(const std::vector<TrafficCone>& cones, std::string* error);
    bool setVehiclePose(float x, float y, float z, float yaw, std::string* error);
    bool setSteering(float steer_rad, std::string* error);
    bool render(const CameraPose& pose, uint8_t* rgb_out, size_t rgb_out_size,
                std::string* error);

    int width() const;
    int height() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace autofuture_sim