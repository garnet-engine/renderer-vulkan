#version 450
#extension GL_GOOGLE_include_directive : require
// Raw horizon ambient occlusion (GTAO) from opaque depth.
#include "ssao3d.glsl"
layout(set=0,binding=0) uniform sampler2D depthImage;
layout(set=0,binding=1,std140) uniform Ssao {
    mat4 inverseViewProjection;
    vec4 eye;      // w: sample count
    vec4 settings; // radius, intensity, bias, distance
    vec4 pixel;    // xy: one pixel in [0, 1]
} ssao;
layout(location=0) out vec4 pixel;

float depthAt(vec2 q) {
    ivec2 extent = textureSize(depthImage, 0);
    return texelFetch(depthImage, clamp(ivec2(q), ivec2(0), extent - 1), 0).r;
}

void main() {
    vec2 q = floor(gl_FragCoord.xy);
    float dC = depthAt(q);
    if (dC >= 1.0) {
        pixel = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }
    vec2 px = ssao.pixel.xy;
    vec3 pos = garnetSsaoWorld(dC, q, ssao.inverseViewProjection, px, -1.0);
    vec4 dLRDU = vec4(depthAt(q + vec2(-1.0, 0.0)), depthAt(q + vec2(1.0, 0.0)),
                      depthAt(q + vec2(0.0, -1.0)), depthAt(q + vec2(0.0, 1.0)));
    vec3 normal = garnetSsaoNormal(q, dC, dLRDU, pos, ssao.eye.xyz, ssao.inverseViewProjection, px, -1.0);
    float pixelRadius = garnetSsaoPixelRadius(q, dC, pos, ssao.settings.x, ssao.inverseViewProjection, px, -1.0);
    float noise = garnetSsaoNoise(q);
    int count = int(ssao.eye.w);
    float occSum = 0.0;
    for (int i = 0; i < 32; i++) {
        if (i >= count) break;
        float angle = (float(i) + noise) * (6.2831853 / float(count));
        vec2 dir = vec2(cos(angle), sin(angle));
        float maxOcc = 0.0;
        for (int s = 1; s <= 2; s++) {
            float stepPx = pixelRadius * (float(s) - 0.5 + 0.5 * fract(noise * 7.13 + float(i) * 0.37)) * 0.5;
            vec2 sq = q + dir * max(stepPx, 1.0);
            float sd = depthAt(sq);
            if (sd >= 1.0) continue;
            vec3 sp = garnetSsaoWorld(sd, sq, ssao.inverseViewProjection, px, -1.0);
            maxOcc = max(maxOcc, garnetSsaoTap(sp, pos, normal, ssao.settings.x, ssao.settings.z));
        }
        occSum += maxOcc;
    }
    float ao = clamp((occSum / float(count)) * 2.0 * ssao.settings.y, 0.0, 1.0);
    if (ssao.settings.w > 0.0) {
        ao *= 1.0 - smoothstep(0.6 * ssao.settings.w, ssao.settings.w, length(pos - ssao.eye.xyz));
    }
    pixel = vec4(ao, 0.0, 0.0, 1.0);
}
