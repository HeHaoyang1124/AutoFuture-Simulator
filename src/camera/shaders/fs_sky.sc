$input v_uv

#include <bgfx_shader.sh>

SAMPLERCUBE(s_skyCube, 0);

uniform vec4 u_camFwd;    // xyz = camera forward (normalized)
uniform vec4 u_camRight;  // xyz = camera right (normalized)
uniform vec4 u_camUp;     // xyz = camera up (normalized)
uniform vec4 u_skyParams; // x = tan(fovX/2), y = tan(fovY/2), z = sky intensity (lux)

void main() {
    vec2 ndc = vec2(v_uv.x * 2.0 - 1.0, 1.0 - v_uv.y * 2.0);
    vec3 dir = normalize(u_camFwd.xyz
        + u_camRight.xyz * (ndc.x * u_skyParams.x)
        + u_camUp.xyz * (ndc.y * u_skyParams.y));
    vec3 col = textureCube(s_skyCube, dir).rgb * u_skyParams.z;
    gl_FragColor = vec4(col, 1.0);
}
