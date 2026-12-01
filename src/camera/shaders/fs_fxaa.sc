$input v_uv

#include <bgfx_shader.sh>

SAMPLER2D(s_ldr, 0);

uniform vec4 u_fxaaParams; // xy = 1 / resolution, z = blend strength, w = unused

float lumaOf(vec3 c) {
    return dot(c, vec3(0.299, 0.587, 0.114));
}

void main() {
    vec2 texel = u_fxaaParams.xy;
    vec2 uv = v_uv;
    vec3 rgbM = texture2D(s_ldr, uv).rgb;
    float lumaM = lumaOf(rgbM);

    float lumaNW = lumaOf(texture2D(s_ldr, uv + vec2(-1.0, -1.0) * texel).rgb);
    float lumaNE = lumaOf(texture2D(s_ldr, uv + vec2( 1.0, -1.0) * texel).rgb);
    float lumaSW = lumaOf(texture2D(s_ldr, uv + vec2(-1.0,  1.0) * texel).rgb);
    float lumaSE = lumaOf(texture2D(s_ldr, uv + vec2( 1.0,  1.0) * texel).rgb);

    float lumaMin = min(lumaM, min(min(lumaNW, lumaNE), min(lumaSW, lumaSE)));
    float lumaMax = max(lumaM, max(max(lumaNW, lumaNE), max(lumaSW, lumaSE)));
    float lumaRange = lumaMax - lumaMin;
    if (lumaRange < max(0.0312, lumaMax * 0.125)) {
        gl_FragColor = vec4(rgbM, 1.0);
        return;
    }

    vec2 dir;
    dir.x = -((lumaNW + lumaNE) - (lumaSW + lumaSE));
    dir.y =  ((lumaNW + lumaSW) - (lumaNE + lumaSE));
    float dirReduce = max((lumaNW + lumaNE + lumaSW + lumaSE) * (0.25 * 0.125), 1.0 / 128.0);
    float rcpDirMin = 1.0 / (min(abs(dir.x), abs(dir.y)) + dirReduce);
    dir = clamp(dir * rcpDirMin, vec2(-8.0), vec2(8.0)) * texel;

    vec3 rgbA = 0.5 * (
        texture2D(s_ldr, uv + dir * (1.0 / 3.0 - 0.5)).rgb +
        texture2D(s_ldr, uv + dir * (2.0 / 3.0 - 0.5)).rgb);
    vec3 rgbB = rgbA * 0.5 + 0.25 * (
        texture2D(s_ldr, uv + dir * -0.5).rgb +
        texture2D(s_ldr, uv + dir *  0.5).rgb);
    float lumaB = lumaOf(rgbB);
    vec3 result = (lumaB < lumaMin || lumaB > lumaMax) ? rgbA : rgbB;
    gl_FragColor = vec4(mix(rgbM, result, clamp(u_fxaaParams.z, 0.0, 1.0)), 1.0);
}
