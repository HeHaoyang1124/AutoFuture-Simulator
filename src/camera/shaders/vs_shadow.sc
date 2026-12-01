$input a_position
$output v_aux

#include <bgfx_shader.sh>

uniform vec4 u_shadowDepth; // x = clip->[0,1] depth scale, y = bias

void main() {
    gl_Position = mul(u_modelViewProj, vec4(a_position, 1.0));
    v_aux.x = (gl_Position.z / gl_Position.w) * u_shadowDepth.x + u_shadowDepth.y;
}
