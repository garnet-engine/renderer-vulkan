#version 450
#extension GL_GOOGLE_include_directive : require
// Depth-aware bilateral blur for SSAO, blended onto opaque color.
#include "ssao3d.glsl"
layout(set=0,binding=0) uniform sampler2D depthImage;
layout(set=0,binding=1,std140) uniform Ssao {
    mat4 inverseViewProjection;
    vec4 eye;      // w: sample count
    vec4 settings; // radius, intensity, bias, distance
    vec4 pixel;    // xy: one pixel in [0, 1]
} ssao;
layout(set=0,binding=2) uniform sampler2D aoImage;
layout(location=0) out vec4 pixel;

float depthAt(vec2 q) {
    ivec2 extent = textureSize(depthImage, 0);
    return texelFetch(depthImage, clamp(ivec2(q), ivec2(0), extent - 1), 0).r;
}

float aoAt(vec2 q) {
    ivec2 extent = textureSize(aoImage, 0);
    return texelFetch(aoImage, clamp(ivec2(q), ivec2(0), extent - 1), 0).r;
}

void main() {
    vec2 q = floor(gl_FragCoord.xy);
    float dC = depthAt(q);
    if (dC >= 1.0) discard;
    vec2 px = ssao.pixel.xy;
    vec3 pos = garnetSsaoWorld(dC, q, ssao.inverseViewProjection, px, -1.0);
    float centerDist = length(pos - ssao.eye.xyz);
    float depthSigma = max(ssao.settings.x * 0.35, 0.05);
    float sum = 0.0;
    float total = 0.0;
    for (int dy = -2; dy <= 2; dy++) {
        for (int dx = -2; dx <= 2; dx++) {
            vec2 nq = q + vec2(float(dx), float(dy));
            float dn = depthAt(nq);
            if (dn >= 1.0) continue;
            vec3 pn = garnetSsaoWorld(dn, nq, ssao.inverseViewProjection, px, -1.0);
            float dd = abs(length(pn - ssao.eye.xyz) - centerDist) / depthSigma;
            float w = exp(-0.125 * float(dx * dx + dy * dy) - dd * dd);
            sum += aoAt(nq) * w;
            total += w;
        }
    }
    float occlusion = clamp(sum / max(total, 1e-5), 0.0, 1.0);
    if (occlusion <= 0.001) discard;
    pixel = vec4(0.0, 0.0, 0.0, occlusion);
}
