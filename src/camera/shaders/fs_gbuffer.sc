$input v_viewPos, v_viewNormal

#include <bgfx_shader.sh>

void main() {
    vec3 n = normalize(v_viewNormal) * 0.5 + 0.5;
    float linearDepth = -v_viewPos.z;
    gl_FragColor = vec4(n, linearDepth);
}
