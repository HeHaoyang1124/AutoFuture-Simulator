$input a_position
$output v_uv

#include <bgfx_shader.sh>

void main() {
    // Fullscreen triangle in clip space; v_uv matches the render-target
    // coordinate orientation on the active backend (top row = v 0).
    gl_Position = vec4(a_position.xy, 0.0, 1.0);
    v_uv = vec2((a_position.x + 1.0) * 0.5, (1.0 - a_position.y) * 0.5);
}
