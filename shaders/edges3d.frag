#version 450
#extension GL_GOOGLE_include_directive : require
// Edge lines over a 3D frame's opaque draws, read from their depth.
#include "edges3d.glsl"
layout(set=0,binding=0) uniform sampler2D depthImage;
layout(set=0,binding=1,std140) uniform Edges {
    mat4 inverseViewProjection;
    vec4 eye;      // w: relative depth step for contours
    vec4 settings; // crease radius, contour radius, cos crease angle, fade distance
    vec4 color;    // premultiplied
    vec4 pixel;    // xy: one pixel in [0, 1]
} edges;
layout(location=0) out vec4 pixel;

float depthAt(vec2 q) {
    ivec2 extent = textureSize(depthImage, 0);
    return texelFetch(depthImage, clamp(ivec2(q), ivec2(0), extent - 1), 0).r;
}

void main() {
    vec2 q = floor(gl_FragCoord.xy);
    vec2 x = vec2(1.0, 0.0);
    vec2 y = vec2(0.0, 1.0);
    float c = edges.settings.x;
    float d = edges.settings.y;
    vec4 crease = vec4(depthAt(q - x * c), depthAt(q + x * c), depthAt(q - y * c), depthAt(q + y * c));
    vec4 contour = vec4(depthAt(q - x * d), depthAt(q + x * d), depthAt(q - y * d), depthAt(q + y * d));
    // Vulkan rows grow downwards, as the 3D vertex stage flips Y.
    float line = garnetEdgeLine(q, depthAt(q), crease, contour, edges.inverseViewProjection, edges.eye,
                                edges.pixel.xy, -1.0, edges.settings);
    if (line <= 0.0) discard;
    pixel = edges.color * line;
}
