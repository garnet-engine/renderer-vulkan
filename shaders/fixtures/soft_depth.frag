#version 450
layout(location=0) in vec3 worldPosition;
layout(location=0) out vec4 pixel;
layout(set=0,binding=8) uniform sampler2D sceneDepthImage;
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
    mat4 shadowView;
    vec4 shadow;
    mat4 joints[128];
    vec4 physical;
    vec4 emission;
    vec4 mapFlags;
    vec4 diffuseProbe[6];
    vec4 spotCones[8];
    vec4 boundShadow[48];
    vec4 outline;
    vec4 clipPlane;
    mat4 inverseViewProjection;
    vec4 sceneDepthParams;
} draw;

void main() {
    ivec2 extent = textureSize(sceneDepthImage, 0);
    float d = texelFetch(sceneDepthImage, clamp(ivec2(floor(gl_FragCoord.xy)), ivec2(0), extent - 1), 0).r;
    float fade = 1.0;
    if (d < 1.0 && draw.userParameters.w > 0.0) {
        vec2 ndc = gl_FragCoord.xy * draw.sceneDepthParams.xy * 2.0 - 1.0;
        ndc.y *= draw.sceneDepthParams.w;
        vec4 sceneWorld = draw.inverseViewProjection * vec4(ndc, d, 1.0);
        float delta = length(sceneWorld.xyz / sceneWorld.w - worldPosition);
        fade = smoothstep(0.0, draw.userParameters.w, delta);
    }
    pixel = vec4(draw.userParameters.rgb * fade, fade);
}
