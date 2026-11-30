#version 450
layout(location=0) in vec2 texcoord;
layout(location=1) in vec2 maskcoord;
layout(location=2) in vec2 paintcoord;
layout(location=3) in vec4 lightColor;
layout(location=4) in vec3 darkColor;
layout(set=0,binding=2,std140) uniform Paint { vec4 g[35]; };
layout(set=0,binding=1) uniform sampler2D maskImage;
layout(location=0) out vec4 color;
layout(set=0,binding=0) uniform sampler2D image;
layout(push_constant) uniform Params {
  mat4 transform;
  vec4 region;
  vec4 tint;
  float rotated;
  float premultiplied;
  float maskMode;
  float maskPremultiplied;
} p;
      float gradientEncode(float c) { return c <= 0.0031308 ? 12.92*c : 1.055*pow(c,1.0/2.4)-0.055; }
      float gradientDecode(float c) { return c <= 0.04045 ? c/12.92 : pow((c+0.055)/1.055,2.4); }
      vec4 gradientStop(vec4 c, float mode) {
        if (mode == 0.0) c.rgb *= c.a;
        if (mode == 2.0) c.rgb = vec3(gradientEncode(c.r),gradientEncode(c.g),gradientEncode(c.b));
        return c;
      }
      vec4 gradientOutput(vec4 c, float mode) {
        if (mode == 2.0) c.rgb = vec3(gradientDecode(c.r),gradientDecode(c.g),gradientDecode(c.b));
        if (mode != 0.0) c.rgb *= c.a;
        return c;
      }

      vec4 gradientColor(vec2 local) {
        vec2 q = vec2(dot(g[2].xyz,vec3(local,1.0)),dot(g[3].xyz,vec3(local,1.0)));
        vec2 v = g[1].zw-g[1].xy;
        float t = g[0].x == 1.0 ? dot(q-g[1].xy,v)/dot(v,v) : length(q-g[1].xy)/g[1].z;
        if (g[0].x == 3.0) {
          vec2 origin = vec2(g[2].w,g[3].w);
          vec2 delta = g[1].xy-origin;
          vec2 p = q-origin;
          float r = g[1].w, dr = g[1].z-r;
          float scale = max(max(length(delta),length(p)),max(r,abs(dr)));
          delta /= scale; p /= scale; r /= scale; dr /= scale;
          float a = dot(delta,delta)-dr*dr;
          float b = -2.0*(dot(p,delta)+r*dr);
          float c0 = dot(p,p)-r*r;
          if (abs(a) < 0.000001) {
            if (abs(b) < 0.000001) {
              if (abs(c0) > 0.000001) return vec4(0.0);
              t = 0.0;
            } else t = -c0/b;
            if (r+t*dr < 0.0) return vec4(0.0);
          } else {
            float d = b*b-4.0*a*c0;
            if (d < 0.0) return vec4(0.0);
            float root = -0.5*(b+(b >= 0.0 ? sqrt(d) : -sqrt(d)));
            float t0 = root/a;
            float t1 = root == 0.0 ? t0 : c0/root;
            bool valid0 = r+t0*dr >= 0.0, valid1 = r+t1*dr >= 0.0;
            if (!valid0 && !valid1) return vec4(0.0);
            t = valid0 && valid1 ? max(t0,t1) : (valid0 ? t0 : t1);
          }
        }
        if (g[0].y == 1.0) t = t-floor(t);
        if (g[0].y == 2.0) { t = t-2.0*floor(t/2.0); t = 1.0-abs(t-1.0); }
        int count = int(g[0].z);
        vec4 previous = gradientStop(g[4],g[0].w);
        float start = g[20].x;
        if (t < start) return gradientOutput(previous,g[0].w);
        for (int i=1; i<16; i++) {
          if (i >= count) break;
          float end = g[20+i/4][i%4];
          vec4 nextColor = gradientStop(g[4+i],g[0].w);
          if (t < end) return gradientOutput(mix(previous,nextColor,(t-start)/(end-start)),g[0].w);
          previous = nextColor;
          start = end;
        }
        return gradientOutput(previous,g[0].w);
      }

float patternAddress(float index, float size, float mode) {
  if (mode == 1.0) return index-size*floor(index/size);
  if (mode == 2.0) {
    float r = index-2.0*size*floor(index/(2.0*size));
    return r < size ? r : 2.0*size-1.0-r;
  }
  return clamp(index,0.0,size-1.0);
}
vec4 patternTap(vec2 index) {
  vec2 size = g[27].xy;
  if ((g[24].z == 3.0 && (index.x < 0.0 || index.x >= size.x)) ||
      (g[24].w == 3.0 && (index.y < 0.0 || index.y >= size.y))) return vec4(0.0);
  index = vec2(patternAddress(index.x,size.x,g[24].z),patternAddress(index.y,size.y,g[24].w));
  index -= g[27].zw;
  vec2 packedSize = p.region.zw*g[28].xy;
  vec2 contentSize = (p.rotated != 0.0) ? packedSize.yx : packedSize;
  if (any(lessThan(index,vec2(0.0))) || any(greaterThanEqual(index,contentSize))) return vec4(0.0);
  if ((p.rotated != 0.0)) index = vec2(packedSize.x-1.0-index.y,index.x);
  index += p.region.xy*g[28].xy;
  vec4 value = texelFetch(image,ivec2(round(index)),0);
  if (!(p.premultiplied != 0.0)) value.rgb *= value.a;
  return value;
}
vec4 patternColor(vec2 local) {
  vec2 q = vec2(dot(g[25].xyz,vec3(local,1.0)),dot(g[26].xyz,vec3(local,1.0)));
  q = q/g[24].xy*g[27].xy;
  if (g[28].w == 0.0) return patternTap(floor(q));
  vec2 base = floor(q-0.5);
  vec2 f = q-0.5-base;
  return mix(mix(patternTap(base),patternTap(base+vec2(1.0,0.0)),f.x),
             mix(patternTap(base+vec2(0.0,1.0)),patternTap(base+vec2(1.0,1.0)),f.x),f.y);
}


float blendChannel(float b, float s, float mode) {
  if (mode == 1.0) return b*s;
  if (mode == 2.0) return b+s-b*s;
  if (mode == 3.0) return b <= 0.5 ? 2.0*b*s : 1.0-2.0*(1.0-b)*(1.0-s);
  if (mode == 4.0) return min(b,s);
  if (mode == 5.0) return max(b,s);
  if (mode == 6.0) return b == 0.0 ? 0.0 : (s == 1.0 ? 1.0 : min(1.0,b/(1.0-s)));
  if (mode == 7.0) return b == 1.0 ? 1.0 : (s == 0.0 ? 0.0 : 1.0-min(1.0,(1.0-b)/s));
  if (mode == 8.0) return s <= 0.5 ? 2.0*b*s : 1.0-2.0*(1.0-b)*(1.0-s);
  if (mode == 9.0) {
    float d = b <= 0.25 ? ((16.0*b-12.0)*b+4.0)*b : sqrt(b);
    return s <= 0.5 ? b-(1.0-2.0*s)*b*(1.0-b) : b+(2.0*s-1.0)*(d-b);
  }
  if (mode == 10.0) return abs(b-s);
  if (mode == 11.0) return b+s-2.0*b*s;
  return s;
}
float blendLum(vec3 c) { return dot(c,vec3(0.3,0.59,0.11)); }
float blendSat(vec3 c) { return max(c.r,max(c.g,c.b))-min(c.r,min(c.g,c.b)); }
vec3 blendSetLum(vec3 c, float l) {
  c += l-blendLum(c);
  float n = min(c.r,min(c.g,c.b)), x = max(c.r,max(c.g,c.b));
  if (n < 0.0) c = l+(c-l)*l/(l-n);
  if (x > 1.0) c = l+(c-l)*(1.0-l)/(x-l);
  return c;
}
vec3 blendSetSat(vec3 c, float s) {
  float n = min(c.r,min(c.g,c.b));
  float d = blendSat(c);
  return d > 0.0 ? (c-n)*s/d : vec3(0.0);
}
vec4 blendColors(vec4 source, vec4 backdrop, float mode) {
  if (mode == 16.0) return min(source+backdrop,vec4(1.0));
  vec3 s = source.a > 0.0 ? clamp(source.rgb/source.a,0.0,1.0) : vec3(0.0);
  vec3 b = backdrop.a > 0.0 ? clamp(backdrop.rgb/backdrop.a,0.0,1.0) : vec3(0.0);
  vec3 blended = vec3(blendChannel(b.r,s.r,mode),blendChannel(b.g,s.g,mode),blendChannel(b.b,s.b,mode));
  if (mode == 12.0) blended = blendSetLum(blendSetSat(s,blendSat(b)),blendLum(b));
  if (mode == 13.0) blended = blendSetLum(blendSetSat(b,blendSat(s)),blendLum(b));
  if (mode == 14.0) blended = blendSetLum(s,blendLum(b));
  if (mode == 15.0) blended = blendSetLum(b,blendLum(s));
  return vec4((1.0-source.a)*backdrop.rgb+(1.0-backdrop.a)*source.rgb+source.a*backdrop.a*blended,
    source.a+backdrop.a*(1.0-source.a));
}

vec4 effectColor(vec4 c, vec2 uv) {
  if (g[29].x == 3.0 || g[29].x == 4.0) {
    vec4 b = texture(maskImage,uv);
    if (p.maskPremultiplied == 0) b.rgb *= b.a;
    if (g[29].x == 3.0) return blendColors(c,b,g[29].y);
    if (c.a <= 0.0) return b;
    vec2 displacement = 2.0*c.rg/c.a-1.0;
    vec2 at = uv + displacement.x*g[29].yz + displacement.y*vec2(g[29].w,g[30].x);
    vec4 shifted = texture(maskImage,at);
    if (p.maskPremultiplied == 0) shifted.rgb *= shifted.a;
    return mix(b,shifted,c.a);
  }
  if (g[29].x == 1.0) {
    vec4 straight = vec4(c.a > 0.0 ? c.rgb/c.a : vec3(0.0),c.a);
    vec4 result = vec4(0.0);
    for (int row=0; row<4; row++) {
      for (int column=0; column<5; column++) {
        int index = row*5+column;
        result[row] += g[30+index/4][index%4]*(column == 4 ? 1.0 : straight[column]);
      }
    }
    result = clamp(result,0.0,1.0);
    return vec4(result.rgb*result.a,result.a);
  }
  if (g[29].x == 2.0 && g[29].y > 0.0) {
    float sigma = g[29].y;
    int radius = int(ceil(3.0*sigma));
    vec2 size = vec2(textureSize(image,0));
    vec2 direction = g[29].z == 1.0 ? vec2(1.0/size.x,0.0) : vec2(0.0,1.0/size.y);
    vec4 result = vec4(0.0);
    float total = 0.0;
    for (int i=-radius; i<=radius; i++) {
      float weight = exp(-0.5*(float(i)/sigma)*(float(i)/sigma));
      vec2 at = uv+direction*float(i);
      total += weight;
      if (at.x < 0.0 || at.y < 0.0 || at.x > 1.0 || at.y > 1.0) continue;
      vec4 tap = texture(image,at);
      if (p.premultiplied == 0) tap.rgb *= tap.a;
      result += tap*weight;
    }
    return result/total;
  }
  if (g[29].x == 5.0) {
    if (c.a <= 0.0) return vec4(0.0);
    vec3 exposed = max(c.rgb / c.a, vec3(0.0)) * g[29].y;
    vec3 mapped;
    if (g[29].z > 1.5) {
      mapped = clamp((exposed * (2.51 * exposed + 0.03)) / (exposed * (2.43 * exposed + 0.59) + 0.14), 0.0, 1.0);
    } else if (g[29].z > 0.5) {
      float luma = dot(exposed, vec3(0.2126, 0.7152, 0.0722));
      float mappedLuma = luma / (1.0 + luma * 0.55);
      mapped = clamp(exposed * (mappedLuma / max(luma, 1e-5)), 0.0, 1.0);
    } else {
      mapped = 1.0 - 1.0 / (1.0 + exposed);
    }
    return vec4(c.a * mapped, c.a);
  }
  if (g[29].x == 6.0) {
    vec2 px = 1.0/vec2(textureSize(image,0));
    vec3 weights = vec3(0.299,0.587,0.114);
    float nw = dot(texture(image,uv+vec2(-1.0,-1.0)*px).rgb,weights);
    float ne = dot(texture(image,uv+vec2(1.0,-1.0)*px).rgb,weights);
    float sw = dot(texture(image,uv+vec2(-1.0,1.0)*px).rgb,weights);
    float se = dot(texture(image,uv+vec2(1.0,1.0)*px).rgb,weights);
    float m = dot(c.rgb,weights);
    float low = min(m,min(min(nw,ne),min(sw,se)));
    float high = max(m,max(max(nw,ne),max(sw,se)));
    vec2 dir = vec2(-((nw+ne)-(sw+se)),(nw+sw)-(ne+se));
    float reduce = max((nw+ne+sw+se)*(0.25*0.125),1.0/128.0);
    float scale = 1.0/(min(abs(dir.x),abs(dir.y))+reduce);
    dir = clamp(dir*scale,vec2(-8.0),vec2(8.0))*px;
    vec4 a = 0.5*(texture(image,uv+dir*(1.0/3.0-0.5))+texture(image,uv+dir*(2.0/3.0-0.5)));
    vec4 b = a*0.5+0.25*(texture(image,uv-dir*0.5)+texture(image,uv+dir*0.5));
    float lb = dot(b.rgb,weights);
    return (lb < low || lb > high) ? a : b;
  }
  if (g[29].x == 7.0) {
    vec3 straight = c.a > 0.0 ? max(c.rgb / c.a, vec3(0.0)) : vec3(0.0);
    float luma = dot(straight, vec3(0.2126, 0.7152, 0.0722));
    float threshold = g[29].y;
    float knee = g[29].z;
    float soft = clamp(luma - threshold + knee, 0.0, 2.0 * knee);
    soft = knee > 0.0 ? (soft * soft) / (4.0 * knee + 1e-5) : 0.0;
    float contribution = max(soft, luma - threshold);
    float scale = luma > 1e-5 ? contribution / luma : 0.0;
    return vec4(straight * scale * c.a, c.a);
  }
  if (g[29].x == 8.0) {
    vec4 b = texture(maskImage, uv);
    if (p.maskPremultiplied == 0) b.rgb *= b.a;
    vec3 added = max(b.rgb, vec3(0.0)) * g[29].y;
    float peak = clamp(max(added.r, max(added.g, added.b)), 0.0, 1.0);
    return vec4(c.rgb + added, max(c.a, peak));
  }
  if (g[29].x == 9.0) {
    float focusDist = g[29].y, focusRange = g[29].z, nearP = g[29].w;
    float farP = g[30].x, nearRad = g[30].y, farRad = g[30].z, ortho = g[30].w;
    vec2 texSize = vec2(textureSize(image, 0));
    ivec2 dSize = textureSize(maskImage, 0);
    vec3 dEnc0 = texelFetch(maskImage, clamp(ivec2(floor(uv * vec2(dSize))), ivec2(0), dSize - 1), 0).rgb;
    float raw0 = dot(dEnc0, vec3(1.0, 1.0 / 255.0, 1.0 / 65025.0));
    float centerDepth = ortho > 0.5 ? (nearP + raw0 * (farP - nearP)) : (nearP * farP) / max(farP - raw0 * (farP - nearP), 1e-6);
    float delta0 = centerDepth - focusDist;
    float t0 = clamp(abs(delta0) / focusRange, 0.0, 1.0);
    float m0 = t0 * t0 * (3.0 - 2.0 * t0);
    float centerCoC = delta0 < 0.0 ? -m0 * nearRad : m0 * farRad;
    float centerRadius = abs(centerCoC);
    float gatherRadius = max(centerRadius, nearRad);
    if (gatherRadius < 0.25) return c;
    vec4 bgColor = c;
    float bgWeight = 1.0;
    vec4 fgColor = vec4(0.0);
    float fgWeight = 0.0;
    float fgCoverage = 0.0;
    float depthEps = max(0.01 * centerDepth, 0.001);
    for (int i = 0; i < 32; i++) {
      float dist = sqrt((float(i) + 0.5) / 32.0) * gatherRadius;
      float angle = float(i) * 2.39996323;
      vec2 sampleUV = clamp(uv + vec2(cos(angle), sin(angle)) * (dist / texSize), vec2(0.0), vec2(1.0));
      vec3 dEnc = texelFetch(maskImage, clamp(ivec2(floor(sampleUV * vec2(dSize))), ivec2(0), dSize - 1), 0).rgb;
      float raw = dot(dEnc, vec3(1.0, 1.0 / 255.0, 1.0 / 65025.0));
      float sampleDepth = ortho > 0.5 ? (nearP + raw * (farP - nearP)) : (nearP * farP) / max(farP - raw * (farP - nearP), 1e-6);
      float delta = sampleDepth - focusDist;
      float ts = clamp(abs(delta) / focusRange, 0.0, 1.0);
      float ms = ts * ts * (3.0 - 2.0 * ts);
      float sampleCoC = delta < 0.0 ? -ms * nearRad : ms * farRad;
      float sampleRadius = abs(sampleCoC);
      vec4 tap = texture(image, sampleUV);
      if (p.premultiplied == 0) tap.rgb *= tap.a;
      if (sampleDepth < centerDepth - depthEps) {
        if (sampleCoC < 0.0) {
          float fw = smoothstep(dist - 0.5, dist + 0.5, sampleRadius);
          if (fw > 0.0) {
            float norm = (gatherRadius * gatherRadius) / max(sampleRadius * sampleRadius, 1.0);
            fgColor += tap * fw;
            fgWeight += fw;
            fgCoverage += fw * norm / 32.0;
          }
        } else {
          float w = smoothstep(dist - 0.5, dist + 0.5, sampleRadius);
          bgColor += tap * w;
          bgWeight += w;
        }
      } else {
        float effective = min(sampleRadius, centerRadius);
        float w = smoothstep(dist - 0.5, dist + 0.5, effective);
        bgColor += tap * w;
        bgWeight += w;
      }
    }
    vec4 bg = bgColor / bgWeight;
    if (fgWeight > 0.0) {
      return mix(bg, fgColor / fgWeight, clamp(fgCoverage, 0.0, 1.0));
    }
    return bg;
  }
  if (g[29].x == 10.0) {
    float intensity = g[29].z;
    if (intensity <= 0.0 || c.a <= 0.0) return c;
    float size = g[29].y;
    vec3 straight = clamp(c.rgb / c.a, 0.0, 1.0);
    vec3 coord = g[29].w > 0.5
      ? vec3(gradientEncode(straight.r), gradientEncode(straight.g), gradientEncode(straight.b))
      : straight;
    float maxIdx = size - 1.0;
    float blue = coord.b * maxIdx;
    float slice0 = floor(blue);
    float slice1 = min(slice0 + 1.0, maxIdx);
    float frac = blue - slice0;
    float uBase = (0.5 + coord.r * maxIdx) / (size * size);
    float v = (0.5 + coord.g * maxIdx) / size;
    vec3 tap0 = texture(maskImage, vec2(slice0 / size + uBase, v)).rgb;
    vec3 tap1 = texture(maskImage, vec2(slice1 / size + uBase, v)).rgb;
    vec3 graded = mix(tap0, tap1, frac);
    return vec4(mix(straight, graded, intensity) * c.a, c.a);
  }
  if (g[29].x == 11.0) {
    if (c.a <= 0.0) return c;
    vec2 p = (uv - 0.5) * 2.0;
    p.x *= g[29].w;
    float vig = smoothstep(1.0 - g[29].z, 1.45, length(p)) * g[29].y;
    vec3 straight = c.rgb / c.a;
    return vec4(mix(straight, g[30].rgb, clamp(vig, 0.0, 1.0)) * c.a, c.a);
  }
  return c;
}

void main() {
  vec4 c = texture(image,texcoord);
  if (p.premultiplied == 0) c.rgb *= c.a;
  c = effectColor(c,texcoord);
  if (g[28].z != 0.0) c = patternColor(paintcoord);
  if (g[0].x != 0) c *= gradientColor(paintcoord);
  float coverage = 1;
  if (p.maskMode != 0) {
    vec4 m = texture(maskImage,maskcoord);
    if (p.maskPremultiplied == 0) m.rgb *= m.a;
    coverage = (p.maskMode == 2 || p.maskMode == 4) ? dot(m.rgb,vec3(0.2126,0.7152,0.0722)) : m.a;
    if (p.maskMode == 5 || p.maskMode == 6) {
          vec3 straight = m.a > 0.0 ? clamp(m.rgb/m.a,0.0,1.0) : vec3(0.0);
          vec3 encoded = vec3(gradientEncode(straight.r),gradientEncode(straight.g),gradientEncode(straight.b));
          coverage = dot(encoded,vec3(0.2126,0.7152,0.0722))*m.a;
        }
        if (p.maskMode == 3 || p.maskMode == 4 || p.maskMode == 6) coverage = 1-coverage;
  }
  c.rgb = c.rgb * lightColor.rgb + (c.a - c.rgb) * darkColor;
  c *= lightColor.a;
  color = coverage * c * vec4(p.tint.rgb*p.tint.a,p.tint.a);
}
