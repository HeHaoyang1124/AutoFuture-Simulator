$input v_uv

#include <bgfx_shader.sh>

SAMPLER2D(s_hdr, 0);
SAMPLER2D(s_bloom, 1);

uniform vec4 u_tonemap; // x = exposure, y = bloomStrength, z = saturation, w = contrast

// ACES filmic tone mapping (Stephen Hill fitted RRT+ODT).
vec3 RRTAndODTFit(vec3 v) {
    vec3 a = v * (v + 0.0245786) - 0.000090537;
    vec3 b = v * (0.983729 * v + 0.4329510) + 0.238081;
    return a / b;
}

vec3 ACESFitted(vec3 color) {
    const mat3 ACESInputMat = mtxFromRows(
        vec3(0.59719, 0.35458, 0.04823),
        vec3(0.07600, 0.90834, 0.01566),
        vec3(0.02840, 0.13383, 0.83777));
    const mat3 ACESOutputMat = mtxFromRows(
        vec3(1.60475, -0.53108, -0.07367),
        vec3(-0.10208, 1.10813, -0.00605),
        vec3(-0.00327, -0.07276, 1.07602));
    color = mul(ACESInputMat, color);
    color = RRTAndODTFit(color);
    color = mul(ACESOutputMat, color);
    return clamp(color, 0.0, 1.0);
}

vec3 applyGamma(vec3 c) {
    // sRGB OETF.
    vec3 lo = c * 12.92;
    vec3 hi = 1.055 * pow(max(c, vec3_splat(0.0)), vec3_splat(1.0 / 2.4)) - 0.055;
    return mix(lo, hi, step(vec3_splat(0.0031308), c));
}

void main() {
    vec3 hdr = texture2D(s_hdr, v_uv).rgb;
    vec3 bloom = texture2D(s_bloom, v_uv).rgb;
    vec3 color = hdr + bloom * u_tonemap.y;
    color *= u_tonemap.x;

    color = ACESFitted(color);

    // Saturation / contrast grading (slightly around mid-gray like Filament grading).
    float l = dot(color, vec3(0.2126, 0.7152, 0.0722));
    color = max(mix(vec3_splat(l), color, u_tonemap.z), vec3_splat(0.0));
    color = clamp((color - 0.5) * u_tonemap.w + 0.5, 0.0, 1.0);

    color = applyGamma(clamp(color, 0.0, 1.0));
    gl_FragColor = vec4(color, 1.0);
}
