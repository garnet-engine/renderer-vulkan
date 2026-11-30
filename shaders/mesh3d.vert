#version 450
layout(location=0) in vec3 position;
layout(location=1) in vec2 uv;
layout(location=2) in vec3 normal;
layout(location=3) in vec4 jointIndices;
layout(location=4) in vec4 jointWeights;
layout(location=0) out vec3 worldPosition;
layout(location=1) out vec3 worldNormal;
layout(location=2) out vec2 texcoord;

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
    // Screen-space outline shells: x = width in target pixels, yz = one pixel
    // in NDC, w = view distance beyond which the width thins (0 = never).
    vec4 outline;
    vec4 clipPlane;
    mat4 inverseViewProjection;
    vec4 sceneDepthParams;
} draw;

void main() {
    vec4 point = vec4(position, 1.0);
    mat4 model = draw.models[gl_InstanceIndex];
    if (draw.attributes.w > 0.0) {
        ivec4 i = ivec4(jointIndices);
        model *= draw.joints[i.x] * jointWeights.x + draw.joints[i.y] * jointWeights.y +
                 draw.joints[i.z] * jointWeights.z + draw.joints[i.w] * jointWeights.w;
    }
    worldPosition = (model * point).xyz;
    mat3 basis = mat3(model);
    mat3 cofactor = mat3(cross(basis[1], basis[2]), cross(basis[2], basis[0]), cross(basis[0], basis[1]));
    worldNormal = draw.attributes.y > 0.0 ? sign(dot(basis[0], cofactor[0])) * cofactor * normal : vec3(0.0);
    texcoord = draw.attributes.x > 0.0 ? uv : vec2(0.0);
    gl_Position = draw.viewProjection * vec4(worldPosition, 1.0);
    // Push outline shells across the screen along the projected normal by a
    // constant pixel width, scaled by the object-space normal's length.
    if (draw.outline.x > 0.0 && draw.attributes.y > 0.0 && gl_Position.w > 0.0) {
        vec4 along = draw.viewProjection * vec4(worldNormal, 0.0);
        vec2 screen = (along.xy * gl_Position.w - gl_Position.xy * along.w) / draw.outline.yz;
        float extent = length(screen);
        if (extent > 1e-12)
            gl_Position.xy += screen / extent * draw.outline.x * length(normal) * draw.outline.yz *
                (draw.outline.w > 0.0 ? min(gl_Position.w, draw.outline.w) : gl_Position.w);
    }
    gl_Position.y = -gl_Position.y;
}
