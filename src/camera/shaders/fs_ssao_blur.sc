$input v_uv

#include <bgfx_shader.sh>

SAMPLER2D(s_aoInput, 0);
SAMPLER2D(s_gbuf, 1);

uniform vec4 u_blurParams; // xy = texel step (direction), z = depthScale, w = unused

void main() {
    float centerDepth = texture2D(s_gbuf, v_uv).a;
    if (centerDepth <= 0.0) {
        gl_FragColor = vec4(1.0, 1.0, 1.0, 1.0);
        return;
    }

    const float weights[5] = { 0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216 };
    float sum = texture2D(s_aoInput, v_uv).r * weights[0];
    float wsum = weights[0];

    for (int i = 1; i < 5; ++i) {
        vec2 offset = u_blurParams.xy * float(i) * 1.4;
        vec2 uv0 = v_uv + offset;
        vec2 uv1 = v_uv - offset;

        float d0 = texture2D(s_gbuf, uv0).a;
        float d1 = texture2D(s_gbuf, uv1).a;

        float w0 = weights[i] * exp(-abs(d0 - centerDepth) * 2.5);
        float w1 = weights[i] * exp(-abs(d1 - centerDepth) * 2.5);
        sum += texture2D(s_aoInput, uv0).r * w0;
        sum += texture2D(s_aoInput, uv1).r * w1;
        wsum += w0 + w1;
    }

    float ao = clamp(sum / max(wsum, 1e-5), 0.0, 1.0);
    gl_FragColor = vec4(ao, ao, ao, 1.0);
}
