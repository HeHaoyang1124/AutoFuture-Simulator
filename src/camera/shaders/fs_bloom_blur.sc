$input v_uv

#include <bgfx_shader.sh>

SAMPLER2D(s_bloom, 0);

uniform vec4 u_bloomDir; // xy = blur direction * texel size, z = unused, w = unused

void main() {
    vec2 uv = v_uv;
    vec2 step = u_bloomDir.xy;
    vec3 result = texture2D(s_bloom, uv).rgb * 0.227027;
    result += texture2D(s_bloom, uv + step * 1.384615).rgb * 0.316216;
    result += texture2D(s_bloom, uv - step * 1.384615).rgb * 0.316216;
    result += texture2D(s_bloom, uv + step * 3.230769).rgb * 0.070270;
    result += texture2D(s_bloom, uv - step * 3.230769).rgb * 0.070270;
    gl_FragColor = vec4(result, 1.0);
}
