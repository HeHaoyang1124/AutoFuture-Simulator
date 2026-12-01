$input v_aux

#include <bgfx_shader.sh>

void main() {
    gl_FragColor = vec4(v_aux.x, 0.0, 0.0, 1.0);
}
