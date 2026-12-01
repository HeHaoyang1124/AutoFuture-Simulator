$input v_uv, v_worldPos, v_worldNormal, v_localPos, v_localNormal, v_shadow0, v_shadow1, v_shadow2, v_shadow3

#include "pbr_common.sh"

// Solid-material PBR shader (racecar + traffic cones).
//   u_baseColor.rgb = linear base color, .a = roughness
//   u_solidParams.x = dielectric reflectance (legacy F0 = 0.16 * refl^2),
//   u_solidParams.y = metallic [0..1] (metal workflow: F0 = mix(dielectric, base, metallic)),
//   u_solidParams.z = emissive scale,
//   u_solidParams.w = material class (0 generic, 1 paint, 2 composite, 3 rubber, 4 metal, 5 matte)
//   u_surfaceParams.x = clearcoat strength, .y = clearcoat roughness
//   u_emissive.rgb = linear emissive
uniform vec4 u_baseColor;
uniform vec4 u_solidParams;
uniform vec4 u_surfaceParams;
uniform vec4 u_emissive;

// ---------------------------------------------------------------------------
// Procedural object-space micro detail (car has no UVs; pattern rides with the
// mesh so it stays stable under vehicle motion and steering).
// ---------------------------------------------------------------------------
float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.x, p.y, p.x) * 0.1031);
    p3 = p3 + vec3_splat(dot(p3, vec3(p3.y, p3.z, p3.x) + 33.33));
    return fract((p3.x + p3.y) * p3.z);
}

float vnoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    float a = hash12(i);
    float b = hash12(i + vec2(1.0, 0.0));
    float c = hash12(i + vec2(0.0, 1.0));
    float d = hash12(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

vec3 triWeights(vec3 n) {
    vec3 w = pow(abs(n), vec3_splat(4.0));
    return w / max(w.x + w.y + w.z, 1e-4);
}

float triNoise(vec3 p, vec3 w) {
    float nx = vnoise(p.yz);
    float ny = vnoise(p.xz);
    float nz = vnoise(p.xy);
    return nx * w.x + ny * w.y + nz * w.z;
}

// 2x2 twill carbon-fiber weave in tow-width units; returns a height/tone in [0..1].
float twillWeave(vec2 uv) {
    vec2 cell = floor(uv);
    vec2 f = fract(uv);
    float phase = mod(cell.x + cell.y, 4.0);
    float warp = step(phase, 1.5); // 2 over / 2 under -> diagonal twill
    float across = mix(f.x, f.y, warp);
    float along = mix(f.y, f.x, warp);
    float bulge = sin(across * PI);
    float gap = smoothstep(0.0, 0.10, across) * smoothstep(0.0, 0.10, 1.0 - across);
    float fiber = 0.5 + 0.5 * sin(along * 10.0 + across * 4.0);
    float h = bulge * gap * (0.88 + 0.12 * fiber);
    float tone = mix(0.72, 1.0, warp);
    return h * tone;
}

float carbonWeave(vec3 p, vec3 n) {
    vec3 w = triWeights(n);
    float tow = 0.0065; // 6.5 mm tow width
    float a = twillWeave(p.xy / tow);
    float b = twillWeave(p.xz / tow);
    float c = twillWeave(p.yz / tow);
    return a * w.z + b * w.y + c * w.x;
}

// Oren-Nayar rough diffuse BRDF (without 1/PI, matching scene diffuse calibration).
float orenNayar(float NoL, float NoV, vec3 N, vec3 V, vec3 L, float roughness) {
    float s2 = roughness * roughness;
    float A = 1.0 - 0.5 * s2 / (s2 + 0.33);
    float B = 0.45 * s2 / (s2 + 0.09);
    vec3 Lp = L - N * dot(L, N);
    vec3 Vp = V - N * dot(V, N);
    float cosPhi = 0.0;
    float ll = dot(Lp, Lp);
    float vv = dot(Vp, Vp);
    if (ll > 1e-6 && vv > 1e-6) {
        cosPhi = clamp(dot(Lp, Vp) * inversesqrt(ll * vv), 0.0, 1.0);
    }
    float sinAlpha = sqrt(max(0.0, 1.0 - min(NoL, NoV) * min(NoL, NoV)));
    float tanBeta = sqrt(max(0.0, 1.0 - max(NoL, NoV) * max(NoL, NoV))) / max(max(NoL, NoV), 1e-4);
    return NoL * (A + B * cosPhi * sinAlpha * tanBeta);
}

void main() {
    vec3 N = normalize(v_worldNormal);
    vec3 V = normalize(u_camPos.xyz - v_worldPos);
    vec3 L = normalize(u_sunDir.xyz);

    vec3 baseColor = u_baseColor.rgb;
    float roughness = clamp(u_baseColor.a, 0.04, 1.0);
    float reflectance = u_solidParams.x;
    float metallic = clamp(u_solidParams.y, 0.0, 1.0);
    float matClass = floor(u_solidParams.w + 0.5);
    float clearcoat = clamp(u_surfaceParams.x, 0.0, 1.0);
    float ccRough = clamp(u_surfaceParams.y, 0.04, 1.0);

    vec3 localP = v_localPos;
    vec3 localN = normalize(v_localNormal);
    vec3 tw = triWeights(localN);
    float roughDiffuse = 0.0;

    if (matClass > 1.5 && matClass < 2.5) {
        // Composite / carbon fiber: satin resin + visible 2x2 twill weave.
        float pat = carbonWeave(localP, localN);
        baseColor *= 0.64 + 0.60 * pat;
        roughness = clamp(roughness * (1.10 - 0.26 * pat), 0.04, 1.0);
    } else if (matClass > 2.5 && matClass < 3.5) {
        // Rubber: matte micro-grain diffuse (sidewall/tread grain).
        float g1 = triNoise(localP * 260.0, tw);
        float g2 = triNoise(localP * 820.0 + vec3_splat(17.3), tw);
        float grain = 0.62 * g1 + 0.38 * g2;
        baseColor *= 0.82 + 0.36 * grain;
        roughness = clamp(roughness + (grain - 0.5) * 0.12, 0.04, 1.0);
        roughDiffuse = 1.0;
    } else if (matClass > 4.5 && matClass < 5.5) {
        // Matte polymer / fabric interior.
        float g = triNoise(localP * 160.0, tw);
        baseColor *= 0.88 + 0.24 * g;
        roughDiffuse = 1.0;
    } else if (matClass > 3.5 && matClass < 4.5) {
        // Metal: subtle micro roughness variation (cast / brushed feel).
        float g = triNoise(localP * 110.0, tw);
        roughness = clamp(roughness + (g - 0.5) * 0.09, 0.04, 1.0);
    }

    float NoL = clamp(dot(N, L), 0.0, 1.0);
    float NoV = clamp(dot(N, V), 1e-4, 1.0);
    vec3 H = normalize(L + V);
    float NoH = clamp(dot(N, H), 0.0, 1.0);
    float VoH = clamp(dot(V, H), 0.0, 1.0);

    // Legacy dielectric F0 (keeps traffic cones identical) blended to metal workflow.
    vec3 F0dielectric = vec3_splat(0.16 * reflectance * reflectance);
    vec3 F0 = mix(F0dielectric, baseColor, metallic);
    vec3 diffuseColor = baseColor * (1.0 - metallic);

    vec3 direct = vec3_splat(0.0);
    if (NoL > 0.0) {
        vec3 F = fresnelSchlick(VoH, F0);
        float D = distributionGGX(NoH, roughness);
        float Vis = visibilitySmithGGX(NoV, NoL, roughness);
        vec3 spec = D * Vis * F * NoL;

        float diffTerm = NoL;
        if (roughDiffuse > 0.5) {
            diffTerm = orenNayar(NoL, NoV, N, V, L, roughness);
        }
        vec3 diff = diffuseColor * (vec3_splat(1.0) - F) * (diffTerm * 0.72);
        if (clearcoat > 0.001) {
            diff *= 1.0 - 0.30 * clearcoat;
        }
        direct = diff + spec;

        // Clearcoat lobe (glossy resin / automotive clearcoat).
        if (clearcoat > 0.001) {
            vec3 Fcc = fresnelSchlick(VoH, vec3_splat(0.04));
            float Dcc = distributionGGX(NoH, ccRough);
            float Viscc = visibilitySmithGGX(NoV, NoL, ccRough);
            direct += Dcc * Viscc * Fcc * NoL * clearcoat;
        }
        direct *= u_sunColor.rgb;
    }

    // Image-based ambient lighting (diffuse irradiance + split-sum specular).
    float ao = texture2D(s_ao, gl_FragCoord.xy / u_viewRect.zw).r;
    vec3 Fibl = fresnelSchlickRoughness(NoV, F0, roughness);
    vec3 irradiance = textureCube(s_irradiance, N).rgb;
    vec3 diffuseIBL = irradiance * diffuseColor * (vec3_splat(1.0) - Fibl);
    if (clearcoat > 0.001) {
        diffuseIBL *= 1.0 - 0.30 * clearcoat;
    }

    vec3 R = reflect(-V, N);
    float maxMip = 6.0;
    float lod = clamp(roughness, 0.0, 1.0) * maxMip;
    vec3 prefiltered = textureCubeLod(s_prefiltered, R, lod).rgb;
    vec2 envBRDF = texture2D(s_brdfLut, vec2(NoV, clamp(roughness, 0.04, 1.0))).rg;
    vec3 specIBL = prefiltered * (F0 * envBRDF.x + vec3_splat(envBRDF.y));

    if (clearcoat > 0.001) {
        vec3 preC = textureCubeLod(s_prefiltered, R, clamp(ccRough, 0.0, 1.0) * maxMip).rgb;
        vec2 envC = texture2D(s_brdfLut, vec2(NoV, ccRough)).rg;
        specIBL += preC * (vec3_splat(0.04) * envC.x + vec3_splat(envC.y)) * clearcoat;
    }

    vec3 ambient = (diffuseIBL + specIBL) * u_iblParams.x * ao;

    vec3 viewPos = mul(u_view, vec4(v_worldPos, 1.0)).xyz;
    float viewDepth = -viewPos.z;
    float visibility = computeShadowVisibility(v_shadow0, v_shadow1, v_shadow2, v_shadow3, viewDepth);

    vec3 radiance = direct * visibility + ambient + u_emissive.rgb * u_solidParams.z;
    radiance = applyFog(radiance, v_worldPos);
    gl_FragColor = vec4(radiance, 1.0);
}
