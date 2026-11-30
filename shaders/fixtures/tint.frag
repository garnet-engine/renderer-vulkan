#version 450
layout(location=0) out vec4 pixel;
layout(set=0,binding=2,std140) uniform Draw3D {
    mat4 viewProjection;
    mat4 models[32];
    vec4 tint;
    vec4 material;
    vec4 attributes;
    vec4 uvU;
    vec4 uvV;
    vec4 environment[23];
    vec4 userParameters;
} draw;
void main() {
    pixel = draw.userParameters;
}
