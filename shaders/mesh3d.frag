#version 450
#extension GL_GOOGLE_include_directive : require
#include "physical3d.glsl"
layout(location=0) in vec3 worldPosition;
layout(location=1) in vec3 worldNormal;
layout(location=2) in vec2 texcoord;
layout(location=0) out vec4 pixel;
layout(set=0,binding=0) uniform sampler2D base;
layout(set=0,binding=1) uniform sampler2D shadowImage;
layout(set=0,binding=3) uniform sampler2D metallicRoughnessMap;
layout(set=0,binding=4) uniform sampler2D normalMap;
layout(set=0,binding=5) uniform sampler2D occlusionMap;
layout(set=0,binding=6) uniform sampler2D emissiveMap;
layout(set=0,binding=7) uniform sampler2D specularImage;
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
    vec4 cascadeShadow[15];
    vec4 sceneEnv[2];
} draw;

vec3 cubeShadowCoordinates(vec3 offset, mat4 viewInfo, vec2 extent) {
    vec3 a = abs(offset);
    vec3 face;
    int slot;
    if (a.x >= a.y && a.x >= a.z) {
        bool positive = offset.x >= 0.0;
        slot = positive ? 0 : 1;
        face = vec3(positive ? offset.z : -offset.z, offset.y, a.x);
    } else if (a.y >= a.z) {
        bool positive = offset.y >= 0.0;
        slot = positive ? 2 : 3;
        face = vec3(-offset.x, positive ? -offset.z : offset.z, a.y);
    } else {
        bool positive = offset.z >= 0.0;
        slot = positive ? 4 : 5;
        face = vec3(positive ? -offset.x : offset.x, offset.y, a.z);
    }
    float near = viewInfo[0].w, range = viewInfo[1].w;
    if (face.z < near || face.z > range) return vec3(0.0, 0.0, -1.0);
    vec2 margin = vec2(1.5, 1.0) / extent;
    vec2 uv = clamp(face.xy * vec2(0.5, -0.5) / face.z + 0.5, margin, 1.0 - margin);
    uv = (uv + vec2(float(slot % 3), float(slot / 3))) / vec2(3.0, 2.0);
    return vec3(uv, range / (range - near) * (1.0 - near / face.z));
}

void main() {
    if (dot(draw.clipPlane.xyz, worldPosition) + draw.clipPlane.w < 0.0) discard;
    vec3 point = vec3(texcoord, 1.0);
    vec2 uv = vec2(dot(draw.uvU.xyz, point), dot(draw.uvV.xyz, point));
    vec4 texel = texture(base, uv);
    float alpha = draw.tint.a * texel.a;
    if (draw.material.x == 1.0 && alpha < draw.material.y) discard;
    if (draw.shadow.z == 2.0) {
        pixel = vec4(draw.tint.rgb, 1.0);
        return;
    }
    if (draw.shadow.z == 1.0) {
        vec3 encoded = fract(clamp(gl_FragCoord.z, 0.0, 0.99999994) * vec3(1.0, 255.0, 65025.0));
        encoded.xy -= encoded.yz / 255.0;
        pixel = vec4(encoded, 1.0);
        return;
    }
    if (draw.material.x != 2.0) alpha = 1.0;
    if (draw.material.x == 2.0 && draw.sceneDepthParams.z > 0.0) {
        ivec2 dExtent = textureSize(sceneDepthImage, 0);
        float sceneD = texelFetch(sceneDepthImage, clamp(ivec2(floor(gl_FragCoord.xy)), ivec2(0), dExtent - 1), 0).r;
        if (sceneD < 1.0) {
            vec2 ndc = gl_FragCoord.xy * draw.sceneDepthParams.xy * 2.0 - 1.0;
            ndc.y *= draw.sceneDepthParams.w;
            vec4 sceneWorld = draw.inverseViewProjection * vec4(ndc, sceneD, 1.0);
            float delta = length(sceneWorld.xyz / sceneWorld.w - worldPosition);
            alpha *= smoothstep(0.0, draw.sceneDepthParams.z, delta);
        }
    }
    if (draw.attributes.z > 0.0) texel.rgb = texel.a > 0.0 ? texel.rgb / texel.a : vec3(0.0);
    vec3 normal = dot(worldNormal, worldNormal) > 0.0
        ? (gl_FrontFacing ? 1.0 : -1.0) * normalize(worldNormal)
        : normalize(cross(dFdy(worldPosition), dFdx(worldPosition)));
    vec3 mappedEmission = draw.emission.rgb;
    float metallic = draw.physical.y;
    float roughness = draw.physical.z;
    float ambientOcclusion = 1.0;
    if (draw.mapFlags.x > 0.0) {
        vec3 factors = texture(metallicRoughnessMap, texcoord).rgb;
        roughness *= factors.g;
        metallic *= factors.b;
    }
    if (draw.mapFlags.y > 0.0) {
        vec3 encoded = texture(normalMap, texcoord).rgb;
        normal = garnetMappedNormal(normal, dFdx(worldPosition), dFdy(worldPosition),
                                     dFdx(texcoord), dFdy(texcoord), encoded, draw.physical.w);
    }
    if (draw.mapFlags.z > 0.0)
        ambientOcclusion = mix(1.0, texture(occlusionMap, texcoord).r, draw.emission.w);
    if (draw.mapFlags.w > 0.0)
        mappedEmission *= texture(emissiveMap, texcoord).rgb;
    vec3 albedo = texel.rgb * draw.tint.rgb;
    vec3 toEye = draw.environment[2].xyz - worldPosition;
    vec3 eye = toEye * inversesqrt(max(dot(toEye, toEye), 0.000001));
    vec3 light = draw.environment[0].rgb;
    vec3 probe = garnetDiffuseProbe(normal, draw.diffuseProbe[0].rgb, draw.diffuseProbe[1].rgb,
        draw.diffuseProbe[2].rgb, draw.diffuseProbe[3].rgb, draw.diffuseProbe[4].rgb, draw.diffuseProbe[5].rgb);
    vec3 reflected = (light + probe) * albedo * (1.0 - metallic) * ambientOcclusion;
    if (draw.physical.x > 0.0 && draw.environment[21].z > 0.0)
        reflected += ambientOcclusion * garnetSpecularEnvironment(specularImage, normal, eye, albedo,
            metallic, roughness, draw.environment[21].z, 0.0);
    float visibility = 1.0;
    bool directionalShadow = draw.shadow.w == 1.0 || draw.shadow.w == 3.0 || draw.shadow.w == 4.0 || draw.shadow.w == 5.0;
    if (draw.shadow.w == 2.0) {
        vec3 q = cubeShadowCoordinates(worldPosition - draw.shadowView[3].xyz, draw.shadowView, vec2(textureSize(shadowImage, 0)));
        float depth = dot(texture(shadowImage, q.xy).rgb, vec3(1.0, 1.0/255.0, 1.0/65025.0));
        visibility = q.z - draw.shadow.x > depth ? 1.0 - draw.shadow.y : 1.0;
    } else if (draw.shadow.w == 4.0 || draw.shadow.w == 5.0) {
        mat4 cv0 = mat4(draw.cascadeShadow[0], draw.cascadeShadow[1], draw.cascadeShadow[2], draw.cascadeShadow[3]);
        mat4 cv1 = mat4(draw.cascadeShadow[4], draw.cascadeShadow[5], draw.cascadeShadow[6], draw.cascadeShadow[7]);
        mat4 cv2 = mat4(draw.cascadeShadow[8], draw.cascadeShadow[9], draw.cascadeShadow[10], draw.cascadeShadow[11]);
        visibility = garnetCascadeVisibility(shadowImage, worldPosition,
            cv0, cv1, cv2, draw.cascadeShadow[12], draw.cascadeShadow[13], draw.cascadeShadow[14],
            vec2(textureSize(shadowImage, 0)), 0.0);
    } else if (directionalShadow) {
        vec4 projected = draw.shadowView * vec4(worldPosition, 1.0);
        vec3 q = projected.xyz / projected.w;
        if (projected.w > 0.0 && all(lessThanEqual(abs(q.xy), vec2(1.0))) && q.z >= 0.0 && q.z <= 1.0) {
            vec2 uv = q.xy * vec2(0.5,-0.5) + 0.5;
            vec2 texelSize = 1.0 / vec2(textureSize(shadowImage, 0));
            int radius = draw.shadow.w == 3.0 ? 1 : 0;
            float blocked = 0.0;
            for (int y = -radius; y <= radius; y++) {
                for (int x = -radius; x <= radius; x++) {
                    float depth = dot(texture(shadowImage, uv + vec2(x, y) * texelSize).rgb, vec3(1.0, 1.0/255.0, 1.0/65025.0));
                    blocked += q.z - draw.shadow.x > depth ? 1.0 : 0.0;
                }
            }
            visibility = 1.0 - draw.shadow.y * blocked / (radius == 1 ? 9.0 : 1.0);
        }
    }
    for (int i = 0; i < int(draw.environment[0].w); i++) {
        vec4 source = draw.environment[4 + 2*i];
        vec3 toLight = source.w > 0.0 ? source.xyz - worldPosition : source.xyz;
        float distance = max(length(toLight), 1e-6);
        float gain = source.w > 0.0 ? max(1.0 - distance / source.w, 0.0) : 1.0;
        vec4 beam = draw.spotCones[i];
        gain *= garnetSpotGain(beam.xyz, draw.environment[5 + 2*i].w, beam.w, toLight / distance);
        bool caster = (directionalShadow && source.w == 0.0) ||
            (draw.shadow.w == 2.0 && source.w > 0.0 && length(source.xyz - draw.shadowView[3].xyz) < 1e-4);
        float occlusion = caster ? visibility : 1.0;
        if (caster) visibility = 1.0;
        int slot = i * 6;
        vec4 settings = draw.boundShadow[slot + 5];
        if (settings.z == 4.0 || settings.z == 5.0) {
            mat4 cv0 = mat4(draw.cascadeShadow[0], draw.cascadeShadow[1], draw.cascadeShadow[2], draw.cascadeShadow[3]);
            mat4 cv1 = mat4(draw.cascadeShadow[4], draw.cascadeShadow[5], draw.cascadeShadow[6], draw.cascadeShadow[7]);
            mat4 cv2 = mat4(draw.cascadeShadow[8], draw.cascadeShadow[9], draw.cascadeShadow[10], draw.cascadeShadow[11]);
            occlusion *= garnetCascadeVisibility(shadowImage, worldPosition,
                cv0, cv1, cv2, draw.cascadeShadow[12], draw.cascadeShadow[13], draw.cascadeShadow[14],
                vec2(textureSize(shadowImage, 0)), 0.0);
        } else if (settings.z > 0.0) {
            mat4 view = mat4(draw.boundShadow[slot], draw.boundShadow[slot+1], draw.boundShadow[slot+2], draw.boundShadow[slot+3]);
            occlusion *= garnetBoundVisibility(shadowImage, worldPosition, view, draw.boundShadow[slot+4], settings,
                vec2(textureSize(shadowImage, 0)), 0.0);
        }
        vec3 radiance = draw.environment[5 + 2*i].rgb * gain * gain * occlusion;
        vec3 direction = toLight / distance;
        if (draw.physical.x > 0.0)
            reflected += radiance * garnetPhysicalLight(albedo, normal, eye, direction, metallic, roughness);
        else
            light += radiance * max(dot(normal, direction), 0.0);
    }
    vec3 rgb = draw.material.z > 0.0 ? albedo : (draw.physical.x > 0.0 ? reflected + mappedEmission : albedo * light);
    float height = worldPosition.y - draw.environment[3].x;
    float fog = draw.environment[1].w * length(worldPosition - draw.environment[2].xyz) *
        exp(clamp(-height * draw.environment[2].w, -20.0, 20.0));
    // The fog lit by the first directional light, scattered toward the eye
    // (Henyey-Greenstein phase, scaled so even scattering is 1).
    vec3 fogOffset = worldPosition - draw.environment[2].xyz;
    vec3 fogView = fogOffset / max(length(fogOffset), 1e-6);
    vec3 fogColor = draw.environment[1].rgb;
    if (draw.environment[3].y > 0.0) {
        for (int i = 0; i < int(draw.environment[0].w); i++) {
            if (draw.environment[4 + 2*i].w != 0.0) continue;
            float g = draw.environment[3].z;
            float c = dot(fogView, normalize(length(draw.environment[22].xyz) > 0.0 ? draw.environment[22].xyz : draw.environment[4 + 2*i].xyz));
            fogColor += draw.environment[5 + 2*i].rgb * draw.environment[3].y * (1.0 - g*g) / pow(max(1.0 + g*g - 2.0*g*c, 1e-4), 1.5);
            break;
        }
    }
    rgb = mix(rgb, fogColor, 1.0 - exp(-fog * fog));
    float localFog = draw.environment[20].w * length(worldPosition - draw.environment[2].xyz) *
        exp(clamp(-(worldPosition.y - draw.environment[21].x) * draw.environment[21].y, -20.0, 20.0));
    rgb = mix(rgb, draw.environment[20].rgb, 1.0 - exp(-localFog * localFog));
    pixel = vec4(rgb * alpha, alpha);
}
