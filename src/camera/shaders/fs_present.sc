$input v_uv

#include <bgfx_shader.sh>

SAMPLER2D(s_ldr, 0);

void main() {
    gl_FragColor = vec4(texture2D(s_ldr, v_uv).rgb, 1.0);
}