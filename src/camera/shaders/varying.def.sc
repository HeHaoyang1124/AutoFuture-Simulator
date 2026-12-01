// Shared vertex attribute + varying declarations for all bgfx camera shaders.
// Attributes:
vec3 a_position    : POSITION;
vec3 a_normal      : NORMAL;
vec2 a_texcoord0   : TEXCOORD0;

// Varyings (each output uses a unique semantic slot):
vec2 v_uv          : TEXCOORD0 = vec2(0.0, 0.0);
vec3 v_worldPos    : TEXCOORD1 = vec3(0.0, 0.0, 0.0);
vec3 v_worldNormal : TEXCOORD2 = vec3(0.0, 0.0, 0.0);
vec3 v_viewNormal  : TEXCOORD3 = vec3(0.0, 0.0, 0.0);
vec3 v_viewPos     : TEXCOORD4 = vec3(0.0, 0.0, 0.0);
vec4 v_shadow0     : TEXCOORD5 = vec4(0.0, 0.0, 0.0, 0.0);
vec4 v_shadow1     : TEXCOORD6 = vec4(0.0, 0.0, 0.0, 0.0);
vec4 v_shadow2     : TEXCOORD7 = vec4(0.0, 0.0, 0.0, 0.0);
vec4 v_shadow3     : TEXCOORD8 = vec4(0.0, 0.0, 0.0, 0.0);
vec2 v_aux         : TEXCOORD9 = vec2(0.0, 0.0);
vec3 v_localPos    : TEXCOORD10 = vec3(0.0, 0.0, 0.0);
vec3 v_localNormal : TEXCOORD11 = vec3(0.0, 0.0, 0.0);
