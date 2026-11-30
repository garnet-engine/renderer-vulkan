#version 450
layout(location=0) in vec2 position;
layout(location=1) in vec2 uv;
layout(location=0) out vec2 texcoord;
layout(location=1) out vec2 maskcoord;
layout(location=2) out vec2 paintcoord;
layout(location=3) out vec4 lightColor;
layout(location=4) out vec3 darkColor;
layout(set=0,binding=3) uniform sampler2D vertexTint;
layout(push_constant) uniform Params {
  mat4 transform;
  vec4 region;
  vec4 tint;
  float rotated;
  float premultiplied;
  float maskMode;
  float maskPremultiplied;
} p;
void main() {
  ivec2 size = textureSize(vertexTint, 0);
  ivec2 at = ivec2(gl_VertexIndex % size.x, (gl_VertexIndex / size.x) % (size.y / 2));
  lightColor = texelFetch(vertexTint, at, 0);
  darkColor = texelFetch(vertexTint, at + ivec2(0, size.y / 2), 0).rgb;
  maskcoord = uv;
  paintcoord = position;
  vec2 local = p.rotated != 0 ? vec2(1-uv.y,uv.x) : uv;
  texcoord = p.region.xy + local * p.region.zw;
  gl_Position = p.transform * vec4(position,0,1);
  gl_Position.y = -gl_Position.y;
  gl_Position.z = (gl_Position.z + gl_Position.w) * 0.5;
}
