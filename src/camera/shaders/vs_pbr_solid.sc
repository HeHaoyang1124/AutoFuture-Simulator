$input a_position, a_normal, a_texcoord0
$output v_uv, v_worldPos, v_worldNormal, v_localPos, v_localNormal, v_shadow0, v_shadow1, v_shadow2, v_shadow3

#include <bgfx_shader.sh>

uniform mat4 u_shadowMtx0;
uniform mat4 u_shadowMtx1;
uniform mat4 u_shadowMtx2;
uniform mat4 u_shadowMtx3;
uniform vec4 u_shadowTexel; // xy = 1/shadowSize, z = normal offset bias

void main() {
    vec4 worldPos = mul(u_model[0], vec4(a_position, 1.0));
    gl_Position = mul(u_viewProj, worldPos);

    vec3 worldNormal = normalize(mul(u_model[0], vec4(a_normal, 0.0)).xyz);
    v_worldPos = worldPos.xyz;
    v_worldNormal = worldNormal;
    // Object-space position/normal for procedural material detail (carbon weave, rubber grain).
    v_localPos = a_position;
    v_localNormal = a_normal;
    v_uv = a_texcoord0;

    vec4 shadowPos = vec4(worldPos.xyz + worldNormal * u_shadowTexel.z, 1.0);
    v_shadow0 = mul(u_shadowMtx0, shadowPos);
    v_shadow1 = mul(u_shadowMtx1, shadowPos);
    v_shadow2 = mul(u_shadowMtx2, shadowPos);
    v_shadow3 = mul(u_shadowMtx3, shadowPos);
}
