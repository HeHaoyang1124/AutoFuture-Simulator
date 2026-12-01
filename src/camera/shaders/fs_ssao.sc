$input v_uv

#include <bgfx_shader.sh>

SAMPLER2D(s_gbuf, 0);

uniform vec4 u_aoParams;    // x = radius (m), y = bias (m), z = intensity, w = maxDistance (m)
uniform vec4 u_aoProj;      // x = 1/P00, y = 1/P11, z = power, w = sampleCount
uniform vec4 u_aoKernel[16];

float interleavedGradientNoise(vec2 p) {
    vec3 magic = vec3(0.06711056, 0.00583715, 52.9829189);
    return fract(magic.z * fract(dot(p, magic.xy)));
}

void main() {
    vec4 g = texture2D(s_gbuf, v_uv);
    float depth = g.a;
    if (depth <= 0.0 || depth > u_aoParams.w) {
        gl_FragColor = vec4(1.0, 1.0, 1.0, 1.0);
        return;
    }

    vec3 normal = normalize(g.rgb * 2.0 - 1.0);
    if (dot(normal, normal) < 0.5) {
        gl_FragColor = vec4(1.0, 1.0, 1.0, 1.0);
        return;
    }

    // Reconstruct view-space position from screen UV and linear depth.
    vec2 ndc = vec2(v_uv.x * 2.0 - 1.0, 1.0 - v_uv.y * 2.0);
    vec3 P;
    P.xy = ndc * depth / vec2(max(u_aoProj.x, 1e-5), max(u_aoProj.y, 1e-5));
    P.z = -depth;

    // Random rotation around the normal (per-pixel interleaved gradient noise).
    float angle = interleavedGradientNoise(gl_FragCoord.xy) * 6.2831853;
    float cs = cos(angle);
    float sn = sin(angle);
    vec3 up = abs(normal.z) < 0.99 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
    vec3 T = normalize(cross(up, normal));
    vec3 B = cross(normal, T);
    vec3 T2 = T * cs + B * sn;
    vec3 B2 = -T * sn + B * cs;

    float radius = u_aoParams.x;
    float bias = u_aoParams.y;
    float occlusion = 0.0;
    float weightSum = 0.0;

    int sampleCount = int(u_aoProj.w);
    for (int i = 0; i < 16; ++i) {
        if (i >= sampleCount) break;
        vec3 k = u_aoKernel[i].xyz;
        vec3 S = P + (T2 * k.x + B2 * k.y + normal * k.z) * radius;
        float sampleDepth = -S.z;
        if (sampleDepth <= 0.01) continue;

        vec2 sampleNdc;
        sampleNdc.x = S.x / sampleDepth * u_aoProj.x;
        sampleNdc.y = S.y / sampleDepth * u_aoProj.y;
        // NOTE: u_aoProj stores (P00, P11) so projection is a multiplication.
        vec2 sampleUv = vec2(sampleNdc.x * 0.5 + 0.5, 0.5 - sampleNdc.y * 0.5);
        if (sampleUv.x < 0.0 || sampleUv.x > 1.0 || sampleUv.y < 0.0 || sampleUv.y > 1.0) {
            continue;
        }

        float sceneDepth = texture2D(s_gbuf, sampleUv).a;
        if (sceneDepth <= 0.0) continue;

        float rangeCheck = smoothstep(0.0, 1.0, radius / max(abs(depth - sceneDepth), 1e-4));
        if (sceneDepth < sampleDepth - bias) {
            occlusion += rangeCheck;
            weightSum += 1.0;
        }
    }

    float ao = 1.0;
    if (sampleCount > 0) {
        ao = 1.0 - (occlusion / float(sampleCount)) * u_aoParams.z;
    }
    ao = clamp(ao, 0.0, 1.0);
    ao = pow(ao, u_aoProj.z);

    gl_FragColor = vec4(ao, ao, ao, 1.0);
}
