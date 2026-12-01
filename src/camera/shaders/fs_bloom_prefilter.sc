$input v_uv

#include <bgfx_shader.sh>

SAMPLER2D(s_hdr, 0);

uniform vec4 u_bloomParams; // x = threshold, y = knee, z = 1/srcW, w = 1/srcH

void main() {
    vec2 uv = v_uv;
    vec2 texel = vec2(u_bloomParams.z, u_bloomParams.w);
    vec3 c = texture2D(s_hdr, uv).rgb * 0.5;
    c += texture2D(s_hdr, uv + vec2(-texel.x, -texel.y)).rgb * 0.125;
    c += texture2D(s_hdr, uv + vec2( texel.x, -texel.y)).rgb * 0.125;
    c += texture2D(s_hdr, uv + vec2(-texel.x,  texel.y)).rgb * 0.125;
    c += texture2D(s_hdr, uv + vec2( texel.x,  texel.y)).rgb * 0.125;

    float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
    float threshold = u_bloomParams.x;
    float knee = max(u_bloomParams.y, 1e-4);
    float soft = clamp((l - threshold + knee) / (2.0 * knee), 0.0, 1.0);
    float contribution = max(soft * soft * knee, l - threshold) / max(l, 1e-5);
    contribution = max(contribution, 0.0);
    gl_FragColor = vec4(c * contribution, 1.0);
}
