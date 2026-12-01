$input a_position, a_normal
$output v_viewPos, v_viewNormal

#include <bgfx_shader.sh>

void main() {
    vec4 worldPos = mul(u_model[0], vec4(a_position, 1.0));
    vec4 viewPos = mul(u_view, worldPos);
    gl_Position = mul(u_viewProj, viewPos);

    vec3 worldNormal = normalize(mul(u_model[0], vec4(a_normal, 0.0)).xyz);
    v_viewNormal = normalize(mul(u_view, vec4(worldNormal, 0.0)).xyz);
    v_viewPos = viewPos.xyz;
}
