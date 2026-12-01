$input v_uv, v_worldPos, v_worldNormal, v_shadow0, v_shadow1, v_shadow2, v_shadow3

#include "pbr_common.sh"

// ===========================================================================
// High-fidelity asphalt pavement material (autofuture_sim camera simulation)
// ===========================================================================
// Layered physically-motivated model:
//   1. Three-scale aggregate/mortar structure with parallax occlusion mapping,
//      parallax self-shadowing and dual-copy stochastic anti-tiling.
//   2. Macro weathering: band-limited oxidation, traffic-polished zones, oil
//      stains, raveling pockets, fatigue cracks and hot-poured sealant seams.
//   3. Rough diffuse (Oren-Nayar) + GGX specular with Toksvig/geometric AA and
//      multi-scattering energy compensation.
//   4. Aggregate micro-facet glints (stochastic, footprint-band-limited sparkle).
//   5. Wet-road two-layer model (Jensen et al. 1999; Nguyenova et al. 2021):
//      pore darkening + thin water-film coat + low-spot water accumulation with
//      Fresnel reflection of the sky IBL (IOR 1.333).
//   6. Long-wavelength pavement undulation (band-limited analytic gradient
//      noise) that modulates grazing-angle sheen without aliasing.
//   7. Physically plausible aerial perspective converging to the skybox.
//
// Material maps (identical physical tile size):
//   s_albedo  : RGB = sRGB dry base color (hardware decoded), A = height [0,1]
//   s_normal  : RGB = tangent-space normal (+X world X, +Y world Y), A = cavity AO
//   s_surface : R = roughness, G = (F0 - 0.03)/0.04, B = aggregate exposure, A = porosity
SAMPLER2D(s_albedo, 0);
SAMPLER2D(s_normal, 1);
SAMPLER2D(s_surface, 10);
SAMPLERCUBE(s_skyCubeGround, 11);
SAMPLER2D(s_reflection, 12);

uniform vec4 u_asphaltTileParams; // x = tile meters, y = parallax depth (m), z = normal strength, w = parallax enable
uniform vec4 u_asphaltMatParams;  // x = albedo scale, y = roughness offset, z = wetness [0..1], w = sparkle strength
uniform vec4 u_atmoParams;        // x = sky intensity (lux), y = aerosol extinction (1/m), z = far clip (m), w = micro shadow strength
uniform vec4 u_reflParams;        // x = planar reflection enable, y = puddle weight, z/w unused

// ---------------------------------------------------------------------------
// Precision-stable procedural noise helpers (wrapped domains, no sin hashing)
// ---------------------------------------------------------------------------

float wrapMod(float x, float m) {
    return x - m * floor(x / m);
}

vec2 wrapMod2(vec2 p, float m) {
    return vec2(wrapMod(p.x, m), wrapMod(p.y, m));
}

float hash12(vec2 p) {
    vec2 q = wrapMod2(p, 256.0);
    vec3 p3 = fract(vec3(q.x, q.y, q.x) * 0.1031);
    p3 = p3 + vec3_splat(dot(p3, vec3(p3.y, p3.z, p3.x) + 33.33));
    return fract((p3.x + p3.y) * p3.z);
}

vec2 hash22(vec2 p) {
    vec2 q = wrapMod2(p, 256.0);
    vec3 p3 = fract(vec3(q.x, q.y, q.x) * vec3(0.1031, 0.1030, 0.0973));
    p3 = p3 + vec3_splat(dot(p3, vec3(p3.y, p3.z, p3.x) + 33.33));
    return vec2(fract((p3.x + p3.z) * p3.z), fract((p3.y + p3.z) * p3.z));
}

vec3 hash32(vec2 p) {
    vec2 q = wrapMod2(p, 4096.0);
    vec3 p3 = fract(vec3(q.x, q.y, q.x) * vec3(0.1031, 0.1030, 0.0973));
    p3 = p3 + vec3_splat(dot(p3, vec3(p3.y, p3.z, p3.x) + 33.33));
    return fract((p3.xxy + p3.yzz) * p3.zyx);
}

float vnoise2(vec2 p) {
    vec2 ip = floor(p);
    vec2 fp = fract(p);
    vec2 w = fp * fp * (3.0 - 2.0 * fp);
    float a = hash12(ip);
    float b = hash12(ip + vec2(1.0, 0.0));
    float c = hash12(ip + vec2(0.0, 1.0));
    float d = hash12(ip + vec2(1.0, 1.0));
    return mix(mix(a, b, w.x), mix(c, d, w.x), w.y);
}

// Value noise with analytic partial derivatives: x = value, yz = d/dp.
vec3 vnoise2D(vec2 p) {
    vec2 ip = floor(p);
    vec2 fp = fract(p);
    vec2 w = fp * fp * (3.0 - 2.0 * fp);
    vec2 dw = 6.0 * fp * (1.0 - fp);
    float a = hash12(ip);
    float b = hash12(ip + vec2(1.0, 0.0));
    float c = hash12(ip + vec2(0.0, 1.0));
    float d = hash12(ip + vec2(1.0, 1.0));
    float k1 = b - a;
    float k2 = c - a;
    float k3 = a - b - c + d;
    float v = a + k1 * w.x + k2 * w.y + k3 * w.x * w.y;
    return vec3(v, dw.x * (k1 + k3 * w.y), dw.y * (k2 + k3 * w.x));
}

// Band-limited value noise: returns neutral 0.5 once pixel footprint exceeds
// the Nyquist-safe feature size, so world-space detail never aliases/shimmer.
float bandNoise(vec2 wp, float freq, float footM) {
    float wavelength = 1.0 / freq;
    float fade = 1.0 - smoothstep(wavelength * 0.35, wavelength * 0.95, footM);
    if (fade <= 0.0) return 0.5;
    return mix(0.5, vnoise2(wp * freq), fade);
}

float fbm2(vec2 p) {
    float s = 0.5 * vnoise2(p);
    s = s + 0.25 * vnoise2(p * 2.03 + vec2(13.1, 7.7));
    s = s + 0.125 * vnoise2(p * 4.01 + vec2(31.7, 19.3));
    return s / 0.875;
}

// Distance (m) to nearest Voronoi polygon boundary on a domain-warped grid.
float voronoiEdgeDistanceM(vec2 pMeters, float cellSize) {
    vec2 p = pMeters / cellSize;
    vec2 ip = floor(p);
    float f1 = 1e6, f2 = 1e6;
    for (int oy = -1; oy <= 1; ++oy) {
        for (int ox = -1; ox <= 1; ++ox) {
            vec2 g = vec2(float(ox), float(oy));
            vec2 cell = wrapMod2(ip + g, 256.0);
            vec2 jitter = hash22(cell + vec2(3.7, 9.1));
            vec2 r = g + jitter - fract(p);
            float d = dot(r, r);
            if (d < f1) {
                f2 = f1;
                f1 = d;
            } else if (d < f2) {
                f2 = d;
            }
        }
    }
    return (sqrt(f2) - sqrt(f1)) * 0.5 * cellSize;
}

// Pavement distress field (world-space, never tiles; analytically prefiltered):
//   x = open crack groove depth (meters, <= 0)
//   y = open fatigue crack coverage [0..1]
//   z = hot-poured sealant (灌缝胶) coverage [0..1]
vec3 crackField(vec2 wp, float footM) {
    vec2 warp = (vec2(vnoise2(wp * 2.3 + vec2(11.0, 3.0)),
                      vnoise2(wp * 2.3 + vec2(41.0, 27.0))) - vec2_splat(0.5)) * 0.55;
    float jagFade = 1.0 - smoothstep(0.015, 0.05, footM);
    vec2 jag = (vec2(vnoise2(wp * 9.5), vnoise2(wp * 9.5 + vec2(7.7, 19.1))) - vec2_splat(0.5)) * 0.05 * jagFade;
    vec2 pw = wp + warp + jag;

    float region = smoothstep(0.575, 0.605, fbm2(wp * 0.11 + vec2(5.2, 1.3)));
    float edgeM = voronoiEdgeDistanceM(pw, 1.35);

    // Box-filtered line coverage keeps sub-pixel cracks energy conserving.
    const float openHalfW = 0.0046;
    float aaW = max(openHalfW, footM * 0.65);
    float openAmp = clamp(openHalfW / aaW, 0.0, 1.0);
    float openCrack = region * (1.0 - smoothstep(aaW * 0.45, aaW, edgeM)) * openAmp;

    float sealRegion = smoothstep(0.73, 0.76, vnoise2(wp * 0.065 + vec2(91.7, 44.1)));
    float sealEdgeM = voronoiEdgeDistanceM(pw * 1.13 + vec2(7.3, 2.9), 2.6);
    const float sealHalfW = 0.0115;
    float aaS = max(sealHalfW, footM * 0.65);
    float sealAmp = clamp(sealHalfW / aaS, 0.0, 1.0);
    float sealMask = sealRegion * (1.0 - smoothstep(aaS * 0.4, aaS, sealEdgeM)) * sealAmp;

    return vec3(-0.0018 * openCrack, openCrack, sealMask);
}

// Whiteout-style partial blend of a detail tangent normal onto a base normal.
vec3 blendDetailNormal(vec3 nBase, vec3 nDetail, float strength) {
    vec3 d = vec3(nDetail.x * strength, nDetail.y * strength, 1.0);
    return normalize(vec3(nBase.xy + d.xy, nBase.z * max(d.z, 0.2)));
}

// Oren & Nayar (1994) rough-diffuse factor, normalized by its approximate
// hemispherical mean so mean-albedo calibration is preserved while porous
// mineral backscatter brightening is retained.
float orenNayarFactor(float NoL, float NoV, vec3 L, vec3 V, vec3 N, float sigma) {
    float s2 = sigma * sigma;
    float A = 1.0 - 0.5 * s2 / (s2 + 0.33);
    float B = 0.45 * s2 / (s2 + 0.09);

    vec3 lProj = L - N * dot(L, N);
    vec3 vProj = V - N * dot(V, N);
    float lLen = length(lProj);
    float vLen = length(vProj);
    float cosPhi = (lLen * vLen > 1e-4) ? dot(lProj, vProj) / (lLen * vLen) : 0.0;

    float sL = sqrt(max(0.0, 1.0 - NoL * NoL));
    float sV = sqrt(max(0.0, 1.0 - NoV * NoV));
    float sinAlpha = max(sL, sV);
    float tanBeta = min(sL / max(NoL, 0.05), sV / max(NoV, 0.05));
    float on = A + B * max(cosPhi, 0.0) * sinAlpha * tanBeta;
    return on / (A + 0.16 * B);
}

// Stochastic aggregate micro-facet glint (Jakob et al. 2014 / Chermain et al.
// 2020 principle, closed-form single-cell evaluation). Each cell holds a tiny
// mineral facet whose normal is randomly tilted around the meso normal N;
// it flashes when its normal lines up with the half vector H.
float glintCell(vec2 cell, vec3 N, vec3 H, float theta) {
    vec3 r = hash32(cell + vec2(17.0, 41.0));
    float ang = r.x * 6.2831853;
    float rad = sqrt(r.y) * 0.62;
    vec2 tilt = vec2(cos(ang), sin(ang)) * rad;
    vec3 Ng = normalize(vec3(N.x + tilt.x, N.y + tilt.y, max(N.z, 0.2)));
    float c = clamp(dot(Ng, H), 0.0, 1.0);
    // Soft angular lobe; theta widens with footprint (energy-conserving fade).
    float g = smoothstep(1.0 - 2.0 * theta * theta, 1.0 - 0.5 * theta * theta, c);
    return g * r.z;
}

void main() {
    vec2 wp = v_worldPos.xy;
    // Ground-plane pixel footprint in meters (top-level derivatives -> branch safe).
    float footM = max(length(dFdx(wp)), length(dFdy(wp)));

    vec3 toCam = u_camPos.xyz - v_worldPos;
    float distToCam = length(toCam);
    vec3 V = normalize(toCam);
    vec3 L = normalize(u_sunDir.xyz);

    float tileM = max(u_asphaltTileParams.x, 0.05);
    float normalStrength = u_asphaltTileParams.z;
    float parallaxEnabled = u_asphaltTileParams.w;
    float wet = clamp(u_asphaltMatParams.z, 0.0, 1.0);
    float sparkleStrength = max(u_asphaltMatParams.w, 0.0);

    // -----------------------------------------------------------------------
    // 1. Anti-tiling UVs: low-frequency domain warp + rotated/rescaled copy
    //    blended through a non-periodic world-space mask.
    // -----------------------------------------------------------------------
    vec2 warp = vec2(vnoise2(wp * 0.42), vnoise2(wp * 0.42 + vec2(19.7, 7.3))) - vec2_splat(0.5);
    vec2 pW = wp + warp * 0.28;

    vec2 uvA = pW / tileM;
    const float rotAngleScale = 1.273;
    const float cB = 0.75470958;
    const float sB = 0.65605903;
    vec2 pB = vec2(cB * pW.x - sB * pW.y, sB * pW.x + cB * pW.y);
    vec2 uvB = pB / (tileM * rotAngleScale) + vec2(0.371, 0.619);

    float wB = smoothstep(0.36, 0.64, fbm2(wp * 0.075 + vec2(3.1, 8.7)));

    // Explicit gradients of the UNSHIFTED UVs (used for every texture2DGrad so
    // parallax offsets never corrupt mipmap/anisotropic filtering).
    vec2 dUvAx = dFdx(uvA), dUvAy = dFdy(uvA);
    vec2 dUvBx = dFdx(uvB), dUvBy = dFdy(uvB);

    // -----------------------------------------------------------------------
    // 2. Parallax Occlusion Mapping (McGuire & McGuire 2005, Tatarchuk 2006):
    //    distance-faded, angle-adaptive layers, linear intersection refinement.
    //    Both decorrelated UV sets receive the SAME physical displacement.
    // -----------------------------------------------------------------------
    float heightUV = max(u_asphaltTileParams.y, 0.0) / tileM;
    float parallaxFade = (1.0 - smoothstep(9.0, 26.0, distToCam)) * parallaxEnabled;
    vec2 parallaxWorldShift = vec2_splat(0.0);
    float marchHitDepth = 0.0;

    if (parallaxFade > 0.002) {
        float nLayers = mix(26.0, 9.0, clamp(abs(V.z), 0.0, 1.0));
        float layerStep = 1.0 / nLayers;
        vec2 deltaUv = -(V.xy / max(V.z, 0.28)) * (heightUV * layerStep);

        float curDepth = 0.0;
        vec2 curUv = uvA;
        float curMapDepth = 1.0 - texture2DGrad(s_albedo, curUv, dUvAx, dUvAy).a;
        for (int i = 0; i < 28; ++i) {
            if (curDepth >= curMapDepth || curDepth >= 1.0) break;
            curUv = curUv + deltaUv;
            curDepth = curDepth + layerStep;
            curMapDepth = 1.0 - texture2DGrad(s_albedo, curUv, dUvAx, dUvAy).a;
        }

        vec2 prevUv = curUv - deltaUv;
        float prevMapDepth = 1.0 - texture2DGrad(s_albedo, prevUv, dUvAx, dUvAy).a;
        float prevDiff = prevMapDepth - (curDepth - layerStep);
        float curDiff = curMapDepth - curDepth;
        float denom = prevDiff - curDiff;
        float t = (abs(denom) > 1e-5) ? clamp(prevDiff / denom, 0.0, 1.0) : 0.0;
        vec2 hitUv = mix(prevUv, curUv, t);

        parallaxWorldShift = (hitUv - uvA) * tileM * parallaxFade;
        marchHitDepth = mix(1.0 - prevMapDepth, 1.0 - curMapDepth, t);
    }

    vec2 uvFinalA = uvA + parallaxWorldShift / tileM;
    vec2 shiftB = vec2(cB * parallaxWorldShift.x - sB * parallaxWorldShift.y,
                       sB * parallaxWorldShift.x + cB * parallaxWorldShift.y);
    vec2 uvFinalB = uvB + shiftB / (tileM * rotAngleScale);

    // Parallax micro self-shadowing (soft shadow march toward the sun).
    float selfShadow = 1.0;
    if (parallaxFade > 0.01 && L.z > 0.10 && heightUV > 0.0) {
        float hitDepth = (marchHitDepth > 0.0)
            ? marchHitDepth : (1.0 - texture2DGrad(s_albedo, uvFinalA, dUvAx, dUvAy).a);
        vec2 sunStepUv = (L.xy / max(L.z, 0.25)) * (heightUV * parallaxFade) * (hitDepth / 5.0);
        vec2 rayUv = uvFinalA;
        float occ = 0.0;
        for (int k = 1; k <= 5; ++k) {
            rayUv = rayUv + sunStepUv;
            float rayDepth = hitDepth * (1.0 - float(k) / 5.0);
            float mapDepth = 1.0 - texture2DGrad(s_albedo, rayUv, dUvAx, dUvAy).a;
            if (mapDepth < rayDepth) {
                float depthOcc = (rayDepth - mapDepth) * (1.0 - float(k - 1) / 5.0);
                occ = max(occ, depthOcc);
            }
        }
        selfShadow = 1.0 - clamp(occ * 5.0, 0.0, 0.8) * parallaxFade * u_atmoParams.w;
    }

    // -----------------------------------------------------------------------
    // 3. Material layers (two decorrelated fetches + micro detail normal).
    // -----------------------------------------------------------------------
    vec4 albA = texture2DGrad(s_albedo, uvFinalA, dUvAx, dUvAy);
    vec4 albB = texture2DGrad(s_albedo, uvFinalB, dUvBx, dUvBy);
    vec4 nrmA = texture2DGrad(s_normal, uvFinalA, dUvAx, dUvAy);
    vec4 nrmB = texture2DGrad(s_normal, uvFinalB, dUvBx, dUvBy);
    vec4 srfA = texture2DGrad(s_surface, uvFinalA, dUvAx, dUvAy);
    vec4 srfB = texture2DGrad(s_surface, uvFinalB, dUvBx, dUvBy);

    vec3 baseColor = mix(albA.rgb, albB.rgb, wB) * u_asphaltMatParams.x;
    float heightField = mix(albA.a, albB.a, wB);
    float roughness = mix(srfA.r, srfB.r, wB) + u_asphaltMatParams.y;
    float f0 = 0.03 + 0.04 * mix(srfA.g, srfB.g, wB);
    float exposure = mix(srfA.b, srfB.b, wB);
    float porosity = mix(srfA.a, srfB.a, wB);
    float microAO = mix(nrmA.a, nrmB.a, wB);

    vec3 nA = nrmA.xyz * 2.0 - 1.0;
    vec3 nB = nrmB.xyz * 2.0 - 1.0;
    vec3 nTS = normalize(mix(nA, nB, wB));
    // Cross-fading decorrelated normals loses slope variance in transition zones
    // (visible glossy blotches); restore variance around the blend midpoint.
    nTS = normalize(vec3(nTS.xy * (1.0 + 1.3 * wB * (1.0 - wB)), nTS.z));

    vec2 uvDetail = pW / (tileM * 0.29) + vec2(0.43, 0.71);
    vec3 nDetail = texture2DGrad(s_normal, uvDetail, dUvAx / 0.29, dUvAy / 0.29).xyz * 2.0 - 1.0;
    float detailFade = (1.0 - smoothstep(4.0, 18.0, distToCam)) * 0.28;
    nTS = blendDetailNormal(nTS, nDetail, detailFade);

    // -----------------------------------------------------------------------
    // 4. Band-limited world-space weathering (never tiles, never aliases):
    //    octave wavelengths ~18 m, 5 m, 1.4 m, 45 cm, 16 cm.
    // -----------------------------------------------------------------------
    float m02 = bandNoise(wp, 0.055, footM) - 0.5;
    float m05 = bandNoise(wp + vec2(31.0, 9.0), 0.2, footM) - 0.5;
    float m14 = bandNoise(wp + vec2(7.0, 53.0), 0.7, footM) - 0.5;
    float m45 = bandNoise(wp + vec2(83.0, 21.0), 2.2, footM) - 0.5;
    float m16 = bandNoise(wp + vec2(19.0, 67.0), 6.0, footM) - 0.5;
    float mottle = m02 * 1.2 + m05 * 0.8 + m14 * 0.5 + m45 * 0.3 + m16 * 0.2;

    baseColor = baseColor * clamp(1.0 + mottle * 0.40, 0.62, 1.50);
    roughness = roughness + mottle * 0.11;

    // Traffic-polished zones (long-world-scale, never tile): compacted, slightly
    // darker binder-rich surface with flattened aggregate relief and lower
    // roughness (the familiar wheel-path sheen on driven asphalt).
    float wearSeed = fbm2(wp * 0.052 + vec2(17.0, 53.0)) + m05 * 0.22;
    float wear = smoothstep(0.54, 0.70, wearSeed);
    baseColor = baseColor * mix(1.0, 0.90, wear);
    roughness = roughness - 0.085 * wear;
    nTS = normalize(vec3(nTS.xy * (1.0 - 0.20 * wear), nTS.z));

    // Aged / oxidized patches: binder film bleaches grey and turns matte.
    float aged = smoothstep(0.56, 0.74, fbm2(wp * 0.038 + vec2(61.0, 23.0)) + m14 * 0.12);
    baseColor = mix(baseColor, baseColor * vec3(1.18, 1.18, 1.18) + vec3_splat(0.008), aged * 0.45);
    roughness = roughness + 0.05 * aged;
    f0 = mix(f0, 0.040, aged * 0.6);

    // Very sparse soft oil drips (high-power falloff avoids ring contours).
    float oilBase = vnoise2(wp * 2.4 + vec2(41.3, 12.7)) * vnoise2(wp * 0.9 + vec2(9.0, 3.0));
    float oilMask = pow(max(oilBase, 0.0), 4.0) * 8.0;
    oilMask = clamp(oilMask, 0.0, 1.0) * (1.0 - smoothstep(0.025, 0.08, footM));
    baseColor = baseColor * mix(1.0, 0.78, oilMask);
    roughness = mix(roughness, 0.62, oilMask * 0.55);
    nTS = normalize(vec3(nTS.xy * (1.0 - 0.22 * oilMask), nTS.z));

    // Cracks (open fatigue cracks + satin hot-poured sealant seams).
    vec3 cf = crackField(wp, footM);
    if (distToCam < 22.0 && cf.x < -0.00008) {
        float eps = 0.003;
        float gx = (crackField(wp + vec2(eps, 0.0), footM).x - cf.x) / eps;
        float gy = (crackField(wp + vec2(0.0, eps), footM).x - cf.x) / eps;
        nTS = normalize(vec3(nTS.x - gx * 0.42, nTS.y - gy * 0.42, nTS.z));
    }
    baseColor = baseColor * mix(1.0, 0.28, cf.y);
    microAO = microAO * mix(1.0, 0.42, cf.y);
    roughness = mix(roughness, 0.88, cf.y * 0.8);

    baseColor = mix(baseColor, vec3_splat(0.022), cf.z * 0.90);
    roughness = mix(roughness, 0.50, cf.z * 0.9);
    nTS = normalize(vec3(nTS.xy * (1.0 - 0.5 * cf.z), nTS.z));
    exposure = exposure * (1.0 - max(cf.y, cf.z));

    // Gentle long-wavelength pavement waviness (~1.2 cm height over ~1.5 m).
    float mesoFade = 1.0 - smoothstep(0.15, 0.45, footM);
    if (mesoFade > 0.01) {
        float m0 = vnoise2(wp * 0.65);
        float mx = vnoise2((wp + vec2(0.08, 0.0)) * 0.65);
        float my = vnoise2((wp + vec2(0.0, 0.08)) * 0.65);
        vec2 mesoGrad = vec2(mx - m0, my - m0) / 0.08;
        nTS = normalize(vec3(nTS.xy + mesoGrad * (0.012 * mesoFade), nTS.z));
    }

    // -----------------------------------------------------------------------
    // 5. Wetness: two-layer water model (pore absorption + film + puddles).
    // -----------------------------------------------------------------------
    float puddle = 0.0;
    float pool = 0.0;
    float dampHalo = 0.0;
    if (wet > 0.01) {
        // Water fills pores -> substrate darkens and micro-relief is flooded.
        baseColor = baseColor * mix(1.0, mix(0.62, 0.44, clamp(porosity * 1.15, 0.0, 1.0)), wet);
        roughness = mix(roughness, min(roughness, 0.60), wet);
        nTS = normalize(vec3(nTS.xy * mix(1.0, 0.50, wet), nTS.z));

        // Standing water accumulates in broad world-space basins (22 m and 6 m
        // undulation) with a small tile-height contribution at the shoreline.
        float basin1 = fbm2(wp * 0.045 + vec2(13.7, 71.3));
        float basin2 = fbm2(wp * 0.16 + vec2(4.2, 9.8));
        pool = basin1 * 0.52 + basin2 * 0.34 + heightField * 0.14;
        float wetT = smoothstep(0.28, 1.0, wet);
        float level = mix(1.12, 0.545, wetT);
        float wetRamp = smoothstep(0.28, 0.68, wet);
        puddle = smoothstep(level, level + 0.024, pool) * wetRamp;
        // Damp, darker rim around puddles (capillary wetting of the aggregate).
        dampHalo = smoothstep(level - 0.075, level, pool) * wetRamp;
        baseColor = baseColor * mix(1.0, 0.86, dampHalo * (1.0 - puddle));
    }

    // -----------------------------------------------------------------------
    // 6. Macro undulation: band-limited analytic-gradient noise adds long-wave
    //    pavement unevenness (ruts / settlement) that breaks up grazing sheen
    //    at every viewing distance without aliasing.
    // -----------------------------------------------------------------------
    vec2 macroSlope = vec2_splat(0.0);
    {
        float fLong = 1.0 - smoothstep(0.35, 1.30, footM);   // ~11.8 m
        if (fLong > 0.01) {
            vec3 g1 = vnoise2D(wp * 0.085 + vec2(3.1, 9.7));
            macroSlope += vec2(g1.y, g1.z) * (0.017 * fLong);
        }
        float fMid = 1.0 - smoothstep(0.14, 0.55, footM);    // ~4.3 m
        if (fMid > 0.01) {
            vec3 g2 = vnoise2D(wp * 0.23 + vec2(27.0, 5.0));
            macroSlope += vec2(g2.y, g2.z) * (0.012 * fMid);
        }
        float fShort = 1.0 - smoothstep(0.05, 0.22, footM);  // ~1.8 m
        if (fShort > 0.01) {
            vec3 g3 = vnoise2D(wp * 0.55 + vec2(9.0, 41.0));
            macroSlope += vec2(g3.y, g3.z) * (0.008 * fShort);
        }
    }

    nTS = normalize(vec3(nTS.xy * normalStrength + macroSlope, max(nTS.z, 0.05)));
    vec3 N = normalize(nTS); // ground tangent frame: T=+X, B=+Y, N_geom=+Z

    // Water-surface normal: flat mirror in puddles, large-scale tilt preserved.
    vec3 upMacro = normalize(vec3(macroSlope.x, macroSlope.y, 1.0));
    vec3 Ncoat = normalize(mix(N, upMacro, clamp(puddle * 0.93, 0.0, 0.94)));

    // -----------------------------------------------------------------------
    // 7. Specular anti-aliasing:
    //    (a) Toksvig normal variance pre-baked into roughness mips;
    //    (b) Tokuyoshi & Kaplanyan (2019) screen-space NDF filtering.
    // -----------------------------------------------------------------------
    vec3 dndu = dFdx(N);
    vec3 dndv = dFdy(N);
    float geomVariance = 0.5 * (dot(dndu, dndu) + dot(dndv, dndv));
    float kernelRoughness2 = min(geomVariance, 0.18);
    roughness = sqrt(clamp(roughness * roughness + kernelRoughness2, 0.03, 1.0));
    roughness = clamp(roughness, 0.04, 1.0);

    // Thin water-film / puddle coat parameters (water IOR 1.333 -> F0 0.0204).
    float coatWeight = clamp(wet * 0.55 + puddle * 0.45 + dampHalo * 0.10, 0.0, 1.0);
    float coatRoughness = mix(0.30, 0.045, puddle) * mix(1.0, 0.72, wet);
    float coatF0 = 0.0204;
    // Coat NDF filtering uses the coat normal's own screen derivative instead
    // of the substrate normal's: inside puddles Ncoat is the flat water surface
    // (upMacro), so the aggregate normal variance of N must not modulate water
    // roughness — doing so made the reflection blur radius and sun glints
    // flicker per frame as the camera moved across the aggregate field.
    vec3 dcndu = dFdx(Ncoat);
    vec3 dcndv = dFdy(Ncoat);
    float coatVariance = 0.5 * (dot(dcndu, dcndu) + dot(dcndv, dcndv));
    float coatKernelRoughness2 = min(coatVariance, 0.18);
    coatRoughness = sqrt(clamp(coatRoughness * coatRoughness + coatKernelRoughness2 * 0.25, 0.004, 1.0));
    // Substrate energy transmitted through the water layer is attenuated.
    float underCoat = 1.0 - 0.65 * puddle;

    vec3 F0 = vec3_splat(f0);
    vec3 Vfinal = normalize(u_camPos.xyz - v_worldPos);
    float NoV = clamp(dot(N, Vfinal), 1e-4, 1.0);
    float NoL = clamp(dot(N, L), 0.0, 1.0);

    vec2 envBRDF = texture2DLod(s_brdfLut, vec2(NoV, clamp(roughness, 0.04, 1.0)), 0.0).rg;
    float Ess = clamp(envBRDF.x + envBRDF.y, 0.05, 1.0);
    // Multiple-scattering energy compensation (Fdez-Aguera 2019, JCGT).
    float energyComp = min(1.0 + f0 * (1.0 / Ess - 1.0), 2.5);

    float screenAO = texture2D(s_ao, gl_FragCoord.xy / u_viewRect.zw).r;
    float cavityAO = clamp(microAO * screenAO, 0.0, 1.0);
    float viewDepth = -mul(u_view, vec4(v_worldPos, 1.0)).z;
    float visibility = computeShadowVisibility(v_shadow0, v_shadow1, v_shadow2, v_shadow3, viewDepth);

    // ---- Direct sun ----
    vec3 direct = vec3_splat(0.0);
    if (NoL > 0.0) {
        vec3 H = normalize(L + Vfinal);
        float NoH = clamp(dot(N, H), 0.0, 1.0);
        float VoH = clamp(dot(Vfinal, H), 0.0, 1.0);
        vec3 F = fresnelSchlick(VoH, F0);

        float D = distributionGGX(NoH, roughness);
        float Vis = visibilitySmithGGX(NoV, NoL, roughness);
        vec3 spec = D * Vis * F * (NoL * energyComp);

        float on = orenNayarFactor(NoL, NoV, L, Vfinal, N, 0.48);
        vec3 diff = baseColor * (vec3_splat(1.0) - F) * (NoL * 0.88 * on);

        vec3 coatTerm = vec3_splat(0.0);
        if (coatWeight > 0.01) {
            float NoHc = clamp(dot(Ncoat, H), 0.0, 1.0);
            float NoVc = clamp(dot(Ncoat, Vfinal), 1e-4, 1.0);
            float NoLc = clamp(dot(Ncoat, L), 0.0, 1.0);
            if (NoLc > 0.0) {
                vec3 coatF = fresnelSchlick(VoH, vec3_splat(coatF0));
                float coatD = distributionGGX(NoHc, coatRoughness);
                float coatVis = visibilitySmithGGX(NoVc, NoLc, coatRoughness);
                coatTerm = coatF * coatD * coatVis * (NoLc * coatWeight);
            }
        }

        // Aggregate micro-facet glints: sunlit quartz/feldspar cleavage flash.
        vec3 glint = vec3_splat(0.0);
        if (sparkleStrength > 0.001) {
            const float cellM = 0.0075;
            float ratio = footM / cellM;
            float fade = 1.0 - smoothstep(0.80, 2.70, ratio);
            float glintMask = smoothstep(0.12, 0.55, exposure) * (1.0 - puddle) * (1.0 - 0.55 * wet);
            if (fade > 0.001 && glintMask > 0.01) {
                float theta0 = 0.045;
                float theta = theta0 * (1.0 + 1.15 * ratio * ratio);
                float thetaSq = theta * theta;
                float amp = 7.0 * (theta0 * theta0 / thetaSq) * fade * glintMask * sparkleStrength;
                vec2 g = wp / cellM;
                vec2 base = floor(g) + vec2_splat(0.5);
                float acc = 0.0;
                acc += glintCell(base + vec2(-0.5, -0.5), N, H, theta);
                acc += glintCell(base + vec2( 0.5, -0.5), N, H, theta);
                acc += glintCell(base + vec2(-0.5,  0.5), N, H, theta);
                acc += glintCell(base + vec2( 0.5,  0.5), N, H, theta);
                acc *= 0.25;
                float glintF = fresnelSchlick(VoH, vec3_splat(0.05)).r;
                glint = vec3_splat(acc * amp * glintF * NoL);
            }
        }

        direct = (diff * underCoat + spec * underCoat + coatTerm + glint)
               * u_sunColor.rgb * (visibility * selfShadow);
    }

    // ---- Image-based lighting ----
    vec3 irr = textureCube(s_irradiance, N).rgb;
    vec3 Fenv = fresnelSchlickRoughness(NoV, F0, roughness);
    vec3 diffuseIBL = irr * baseColor * (vec3_splat(1.0) - Fenv) * underCoat;

    float maxMip = 6.0;
    vec3 R = reflect(-Vfinal, N);
    vec3 prefiltered = textureCubeLod(s_prefiltered, R, clamp(roughness, 0.0, 1.0) * maxMip).rgb;
    vec3 specularIBL = prefiltered * (F0 * envBRDF.x + vec3_splat(envBRDF.y)) * energyComp * underCoat;

    // Lagarde & de Rousiers (2014) specular occlusion from AO/roughness/NoV.
    // Dry rough asphalt uses a calibrated sky term: its irradiance cube is strongly
    // blue (zenith/horizon ratio), so full-strength IBL would tint sunlit dry
    // pavement blue and overpower the direct-sun diffuse balance. Mirror-like
    // water coat reflections below still use the full sky radiance.
    float specAO = clamp(pow(clamp(NoV + cavityAO, 0.0, 1.0), pow(2.0, -16.0 * roughness - 1.0)) - 1.0 + cavityAO, 0.0, 1.0);
    vec3 ambient = (diffuseIBL * (cavityAO * 0.44) + specularIBL * (specAO * 0.42)) * u_iblParams.x;

    if (coatWeight > 0.01) {
        float NoVcoat = clamp(dot(Ncoat, Vfinal), 1e-4, 1.0);
        vec3 Rcoat = reflect(-Vfinal, Ncoat);
        vec3 prefCoat = textureCubeLod(s_prefiltered, Rcoat, clamp(coatRoughness, 0.0, 1.0) * maxMip).rgb;
        vec2 cbrdf = texture2DLod(s_brdfLut, vec2(NoVcoat, clamp(coatRoughness, 0.04, 1.0)), 0.0).rg;
        // Puddle mirrors sit above the aggregate, so substrate cavity AO must not
        // darken their sky reflection; only screen-space occlusion applies there.
        float coatOcc = mix(cavityAO, screenAO, puddle);
        float coatSpecAO = clamp(pow(clamp(NoVcoat + coatOcc, 0.0, 1.0), pow(2.0, -16.0 * coatRoughness - 1.0)) - 1.0 + coatOcc, 0.0, 1.0);
        vec3 coatEnv = prefCoat * u_iblParams.x;
        // Planar reflection replaces the sky-only cubemap inside puddles so the
        // cones / vehicle / sky are mirrored coherently. Outside puddles (or if
        // the reflection pass is disabled) the cubemap path is unchanged.
        float reflBlend = clamp(puddle * u_reflParams.x * u_reflParams.y, 0.0, 1.0);
        if (reflBlend > 0.001) {
            // The mirror plane z = 0 shares the main projection, so the
            // reflection target is sampled at the current screen position
            // (no normal offset: keeps mirror image geometrically aligned).
            vec2 reflUV = gl_FragCoord.xy / u_viewRect.zw;
            vec3 reflCol = texture2D(s_reflection, reflUV).rgb;
            // Roughness-driven 4-tap rotated blur (half-res RT, no mips).
            // The tap pattern is rotated per pixel with interleaved gradient
            // noise: a fixed screen-space pattern made moving high-frequency
            // reflections (cone bands) flicker coherently. The blur weight
            // ramps smoothly instead of a hard threshold to avoid popping when
            // coatRoughness crosses the cutoff.
            float blurUV = clamp(coatRoughness * 0.05, 0.0, 0.01);
            float blurW = smoothstep(0.0003, 0.0009, blurUV);
            if (blurW > 0.001) {
                float ign = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
                float ang = ign * 6.2831853;
                vec2 cs = vec2(cos(ang), sin(ang));
                vec2 b1 = vec2(0.9239 * cs.x - 0.3827 * cs.y,
                               0.9239 * cs.y + 0.3827 * cs.x) * blurUV;
                vec2 b2 = vec2(-b1.y, b1.x);
                vec3 acc = reflCol * 0.36;
                acc = acc + texture2D(s_reflection, clamp(reflUV + b1, vec2_splat(0.001), vec2_splat(0.999))).rgb * 0.16;
                acc = acc + texture2D(s_reflection, clamp(reflUV + b2, vec2_splat(0.001), vec2_splat(0.999))).rgb * 0.16;
                acc = acc + texture2D(s_reflection, clamp(reflUV - b1, vec2_splat(0.001), vec2_splat(0.999))).rgb * 0.16;
                acc = acc + texture2D(s_reflection, clamp(reflUV - b2, vec2_splat(0.001), vec2_splat(0.999))).rgb * 0.16;
                reflCol = mix(reflCol, acc, blurW);
            }
            coatEnv = mix(coatEnv, reflCol, reflBlend);
        }
        ambient = ambient + coatEnv * (vec3_splat(coatF0) * cbrdf.x + vec3_splat(cbrdf.y))
                * (coatWeight * mix(specAO, coatSpecAO, puddle));
    }

    vec3 radiance = direct + ambient;

    // -----------------------------------------------------------------------
    // 8. Aerial perspective converging to exact skybox radiance at far clip.
    //    Exponential aerosol extinction (visibility ~ 10-15 km) preserves road
    //    detail out to the mid field; only the final stretch blends to sky.
    // -----------------------------------------------------------------------
    vec3 viewDir = normalize(v_worldPos - u_camPos.xyz);
    vec3 skyDir = vec3(viewDir.x, viewDir.y, max(viewDir.z, -0.04));
    float hazeDist = min(distToCam, u_atmoParams.z);
    float tau = u_atmoParams.y * hazeDist;
    float farBlend = smoothstep(u_atmoParams.z * 0.60, u_atmoParams.z * 0.985, hazeDist);
    float opacity = mix(1.0 - exp(-tau), 1.0, farBlend);
    float lodHaze = mix(2.0, 0.0, farBlend);
    vec3 skyHaze = textureCubeLod(s_skyCubeGround, skyDir, lodHaze).rgb * u_atmoParams.x;
    radiance = mix(radiance, skyHaze, opacity);

    gl_FragColor = vec4(radiance, 1.0);
}