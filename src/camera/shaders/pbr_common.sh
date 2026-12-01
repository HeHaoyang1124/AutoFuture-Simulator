// Shared PBR / lighting helpers for the bgfx camera shaders.
// All radiance values are in physical light units (lux), matching Filament's
// SUN intensity (100000) and IndirectLight intensity (800).

#ifndef AUTOFUTURE_PBR_COMMON_SH
#define AUTOFUTURE_PBR_COMMON_SH

#include <bgfx_shader.sh>

#define PI 3.14159265358979323846

// IBL + shadow samplers (stage numbers shared by all PBR fragment shaders).
SAMPLERCUBE(s_irradiance, 2);
SAMPLERCUBE(s_prefiltered, 3);
SAMPLER2D(s_brdfLut, 4);
SAMPLER2D(s_ao, 5);
SAMPLER2D(s_shadow0, 6);
SAMPLER2D(s_shadow1, 7);
SAMPLER2D(s_shadow2, 8);
SAMPLER2D(s_shadow3, 9);

uniform vec4 u_sunDir;        // xyz = direction toward sun (normalized)
uniform vec4 u_sunColor;      // rgb = sun radiance (lux)
uniform vec4 u_iblParams;     // x = indirect light intensity (lux)
uniform vec4 u_shadowParams;  // x = depth scale, y = depth bias, z = depth bias, w = normal bias
uniform vec4 u_shadowTexel;   // xy = 1 / shadowMapSize, z = normalBias, w = unused
uniform vec4 u_cascadeSplits; // xyz = cascade split distances (m), w = shadow far
uniform vec4 u_camPos;        // xyz = camera world position
uniform vec4 u_fogParams;     // x = density, y = heightFalloff, z = height, w = maxOpacity
uniform vec4 u_fogParams2;    // x = distance, y = cutOff, z = inScatterStart, w = inScatterSize
uniform vec4 u_fogColor;      // rgb = fog tint, w = fogColorFromIbl factor
uniform mat4 u_shadowMtx0;
uniform mat4 u_shadowMtx1;
uniform mat4 u_shadowMtx2;
uniform mat4 u_shadowMtx3;

float luma(vec3 c) {
    return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

vec3 fresnelSchlick(float cosTheta, vec3 F0) {
    float f = pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
    return F0 + (vec3_splat(1.0) - F0) * f;
}

vec3 fresnelSchlickRoughness(float cosTheta, vec3 F0, float roughness) {
    float f = pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
    return F0 + (max(vec3_splat(1.0 - roughness), F0) - F0) * f;
}

// GGX / Trowbridge-Reitz normal distribution (Filament uses alpha = roughness^2).
float distributionGGX(float NoH, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float d = NoH * NoH * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 1e-7);
}

// Height-correlated Smith GGX visibility term: V = G / (4 * NoL * NoV).
float visibilitySmithGGX(float NoV, float NoL, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float ggxV = NoL * sqrt(NoV * NoV * (1.0 - a2) + a2);
    float ggxL = NoV * sqrt(NoL * NoL * (1.0 - a2) + a2);
    return 0.5 / max(ggxV + ggxL, 1e-5);
}

// Directional light (sun) direct radiance (lux).
vec3 evalDirectPBR(vec3 baseColor, float roughness, float reflectance,
                   vec3 N, vec3 V, vec3 L, vec3 sunColor) {
    float NoL = clamp(dot(N, L), 0.0, 1.0);
    float NoV = clamp(dot(N, V), 1e-4, 1.0);
    if (NoL <= 0.0) return vec3_splat(0.0);

    vec3 H = normalize(L + V);
    float NoH = clamp(dot(N, H), 0.0, 1.0);
    float VoH = clamp(dot(V, H), 0.0, 1.0);

    vec3 F0 = vec3_splat(0.16 * reflectance * reflectance);
    vec3 F = fresnelSchlick(VoH, F0);
    float D = distributionGGX(NoH, roughness);
    float Vis = visibilitySmithGGX(NoV, NoL, roughness);

    vec3 spec = D * Vis * F * NoL;
    // Filament sun illuminance scale: diffuse without 1/PI (calibrated against reference).
    vec3 diff = baseColor * (vec3_splat(1.0) - F) * (NoL * 0.72);
    return (diff + spec) * sunColor;
}

float sampleShadowCascade(sampler2D shadowMap, vec4 clipCoord, float viewDepth,
                          float bias, vec2 texelSize) {
    vec3 ndc = clipCoord.xyz / max(clipCoord.w, 1e-5);
    // Render-target textures are sampled with v=0 at the top row of the view.
    vec2 uv = vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
        return 1.0;
    }
    float receiverDepth = ndc.z * u_shadowParams.x + u_shadowParams.y;
    // 4x4 PCF.
    float sum = 0.0;
    for (int y = 0; y < 4; ++y) {
        for (int x = 0; x < 4; ++x) {
            vec2 offset = (vec2(float(x), float(y)) - vec2(1.5, 1.5)) * texelSize * 1.35;
            float d = texture2DLod(shadowMap, uv + offset, 0.0).r;
            sum += step(receiverDepth - bias, d);
        }
    }
    return sum / 16.0;
}

// CSM cascade selection with smooth transition near split boundaries.
float computeShadowVisibility(vec4 sc0, vec4 sc1, vec4 sc2, vec4 sc3, float viewDepth) {
    float bias = u_shadowParams.z;
    vec2 texelSize = u_shadowTexel.xy;
    float s0 = u_cascadeSplits.x;
    float s1 = u_cascadeSplits.y;
    float s2 = u_cascadeSplits.z;
    float s3 = u_cascadeSplits.w;
    float blendRange = 0.12;

    if (viewDepth < s0) {
        float w = smoothstep(s0 * (1.0 - blendRange), s0, viewDepth);
        float v0 = sampleShadowCascade(s_shadow0, sc0, viewDepth, bias, texelSize);
        if (w > 0.0) {
            float v1 = sampleShadowCascade(s_shadow1, sc1, viewDepth, bias, texelSize);
            return mix(v0, v1, w);
        }
        return v0;
    }
    if (viewDepth < s1) {
        float w = smoothstep(s1 * (1.0 - blendRange), s1, viewDepth);
        float v0 = sampleShadowCascade(s_shadow1, sc1, viewDepth, bias, texelSize);
        if (w > 0.0) {
            float v1 = sampleShadowCascade(s_shadow2, sc2, viewDepth, bias, texelSize);
            return mix(v0, v1, w);
        }
        return v0;
    }
    if (viewDepth < s2) {
        float w = smoothstep(s2 * (1.0 - blendRange), s2, viewDepth);
        float v0 = sampleShadowCascade(s_shadow2, sc2, viewDepth, bias, texelSize);
        if (w > 0.0) {
            float v1 = sampleShadowCascade(s_shadow3, sc3, viewDepth, bias, texelSize);
            return mix(v0, v1, w);
        }
        return v0;
    }
    return sampleShadowCascade(s_shadow3, sc3, viewDepth, bias, texelSize);
}

// IBL diffuse + specular (split-sum), scaled by indirect light intensity.
vec3 evalIBL(vec3 baseColor, float roughness, float reflectance, vec3 N, vec3 V,
             float ao) {
    float NoV = clamp(dot(N, V), 1e-4, 1.0);
    vec3 F0 = vec3_splat(0.16 * reflectance * reflectance);
    vec3 F = fresnelSchlickRoughness(NoV, F0, roughness);

    vec3 irradiance = textureCube(s_irradiance, N).rgb;
    // Match Filament's IBL diffuse scaling (no 1/PI; calibrated against reference).
    vec3 diffuse = irradiance * baseColor * (vec3_splat(1.0) - F);

    vec3 R = reflect(-V, N);
    float maxMip = 6.0;
    float lod = clamp(roughness, 0.0, 1.0) * maxMip;
    vec3 prefiltered = textureCubeLod(s_prefiltered, R, lod).rgb;
    vec2 envBRDF = texture2D(s_brdfLut, vec2(NoV, clamp(roughness, 0.04, 1.0))).rg;
    vec3 specular = prefiltered * (F0 * envBRDF.x + vec3_splat(envBRDF.y));

    float intensity = u_iblParams.x;
    return (diffuse + specular) * intensity * ao;
}

// Exponential height fog + IBL fog color, applied in physical radiance units.
vec3 applyFog(vec3 radiance, vec3 worldPos) {
    vec3 toPoint = worldPos - u_camPos.xyz;
    float dist = length(toPoint);
    float density = u_fogParams.x;
    float heightFalloff = u_fogParams.y;
    float fogHeight = u_fogParams.z;
    float maxOpacity = u_fogParams.w;

    // Height-weighted optical depth (analytic integral over constant view height is
    // adapted by using the average of camera and point heights).
    float avgHeight = 0.5 * (u_camPos.z + worldPos.z) - fogHeight;
    float densityScale = exp(-heightFalloff * max(avgHeight, -50.0));
    float tau = density * dist * densityScale;

    // Fade out beyond cutOffDistance.
    float cutOff = u_fogParams2.y;
    float distanceFade = 1.0 - smoothstep(cutOff * 0.85, cutOff, dist);

    float opacity = (1.0 - exp(-tau)) * distanceFade;
    opacity = min(opacity, maxOpacity);

    // Fog color from IBL horizon + tint.
    vec3 dir = normalize(toPoint);
    vec3 horizonDir = normalize(vec3(dir.x, dir.y, 0.06));
    vec3 iblFog = textureCube(s_irradiance, horizonDir).rgb * (u_iblParams.x / PI);
    vec3 fogCol = mix(u_fogColor.rgb, iblFog, clamp(u_fogColor.w, 0.0, 1.0));

    return mix(radiance, fogCol, opacity);
}

#endif // AUTOFUTURE_PBR_COMMON_SH
