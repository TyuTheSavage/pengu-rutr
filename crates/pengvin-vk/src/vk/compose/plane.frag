#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_control_flow_attributes : require
#include "pq.glsl"
#include "colour.glsl"

layout(binding = 0) uniform sampler2D plane;
layout(push_constant) uniform Plane { vec4 rect; vec2 footprint; vec2 size; vec4 key; } pc;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 colour;

layout(constant_id = 0) const bool srgb_view = false;
layout(constant_id = 1) const bool over = false;
layout(constant_id = 2) const bool pq_input = false;
layout(constant_id = 3) const bool sdr_output = false;
layout(constant_id = 4) const bool aligned = false;
layout(constant_id = 5) const float ui_scale = 1.0;
layout(constant_id = 6) const float ui_unscale = 1.0;
layout(constant_id = 7) const bool graded = false;
layout(constant_id = 8) const float red = 1.0;
layout(constant_id = 9) const float green = 1.0;
layout(constant_id = 10) const float blue = 1.0;
layout(constant_id = 11) const float highlights = 0.0;
layout(constant_id = 12) const float saturation = 1.0;
layout(constant_id = 13) const float vibrance = 0.0;
layout(constant_id = 14) const float contrast = 1.0;

// BT.2020 light in units of 100 nits as BT.709 light relative to the UI white.
vec3 to_rec709(vec3 v) {
    return rec2020_to_rec709(v) * ui_unscale;
}

vec3 to_sdr(vec3 v) {
    return clamp(to_rec709(v), 0.0, 1.0);
}

vec3 to_hdr(vec3 v) {
    return rec709_to_rec2020(v) * ui_scale;
}

// The Colour Filter on linear light between black and the display's white; returns it sRGB-encoded.
vec3 correct(vec3 v) {
    const vec3 luma = vec3(0.2126, 0.7152, 0.0722);
    float energy = pow(max(dot(v, luma), 0.0), 1.0 / 2.2);
    float fade = clamp((energy - 0.6) * 2.5, 0.0, 1.0);
    v *= mix(vec3(1), vec3(red, green, blue), 1.0 - highlights * fade);
    float brightest = max(max(v.r, v.g), v.b);
    float darkest = min(min(v.r, v.g), v.b);
    float strength = (brightest - darkest) / max(brightest, 1e-6);
    float factor = saturation * (1.0 + vibrance * (1.0 - strength));
    float grey = dot(v, luma);
    vec3 encoded = clamp(encode(clamp(grey + (v - grey) * factor, 0.0, 1.0)), 0.0, 1.0);
    vec3 a = pow(encoded, vec3(contrast));
    return a / (a + pow(1.0 - encoded, vec3(contrast)));
}

// The same on the BT.2020 light of an HDR10 picture, which `correct` takes as Rec. 709 relative to the UI white. A
// pixel with a channel brighter than that white is corrected as the colour scaled down to it, then scaled back: it
// keeps its brightness, and no channel ends up above the brightest one the title drew.
vec3 correct_hdr(vec3 light) {
    vec3 v = max(to_rec709(light), 0.0);
    float scale = max(max(max(v.r, v.g), v.b), 1.0);
    return to_hdr(decode(correct(v / scale)) * scale);
}

vec4 keyed(vec3 shown, vec3 original, float alpha) {
    vec3 rgb = sdr_output ? original : encode(to_sdr(original));
    vec3 apart = abs(rgb - pc.key.rgb);
    float distance = max(max(apart.r, apart.g), apart.b);
    float tolerance = pc.key.a;
    float keep = tolerance > 0.0 ? clamp((distance - tolerance) / tolerance, 0.0, 1.0) : 1.0;
    if (over && pq_input) shown *= alpha;
    return vec4(shown, alpha) * keep;
}

#if TAPS == 0
void main() {
    vec4 value = textureLod(plane, uv, 0.0);
    vec3 shown = value.rgb;
    if (!sdr_output) {
        shown = encode_pq(shown);
        value.a = 1.0;
    } else if (pq_input) {
        shown = encode(to_sdr(decode_pq(shown)));
    } else if (srgb_view) {
        shown = encode(shown);
    }
    vec3 adjusted = graded && sdr_output ? correct(decode(clamp(shown, 0.0, 1.0))) : shown;
    colour = keyed(adjusted, shown, value.a);
}
#else
struct Average {
    vec3 light;
    vec3 excess;
    float cover;
    float alpha;
    float weight;
};

void sample_texel(inout Average sum, vec4 value, float weight) {
    float alpha = clamp(value.a, 0.0, 1.0);
    float cover = weight;
    vec3 light;
    if (pq_input) {
        light = decode_pq(value.rgb);
        if (sdr_output) light = to_sdr(light);
    } else if (over) {
        vec3 rgb = clamp(srgb_view ? encode(value.rgb) : value.rgb, 0.0, 1.0);
        vec3 covered = min(rgb, vec3(alpha));
        vec3 excess = rgb - covered;
        light = decode(alpha > 0.0 ? covered / alpha : vec3(0));
        if (!sdr_output) {
            light = to_hdr(light);
            excess = to_hdr(decode(excess));
        }
        sum.excess += excess * weight;
        cover *= alpha;
    } else {
        light = clamp(value.rgb, 0.0, 1.0);
        if (!srgb_view) light = decode(light);
        if (!sdr_output) light = to_hdr(light);
    }
    sum.light += light * cover;
    sum.cover += cover;
    sum.alpha += alpha * weight;
    sum.weight += weight;
}

vec2 coverage(ivec2 at, vec2 low, vec2 high) {
    return max(min(high, vec2(at) + 1.0) - max(low, vec2(at)), vec2(0));
}

vec4 read_texel(ivec2 at) {
    return texelFetch(plane, clamp(at, ivec2(0), ivec2(pc.size) - 1), 0);
}

#ifdef STACK
layout(binding = 1) uniform sampler2D hud;

vec3 half_grid(vec3 value) {
    return vec3(unpackHalf2x16(packHalf2x16(value.xy)), unpackHalf2x16(packHalf2x16(value.zz)).x);
}

void main() {
    ivec2 at = ivec2(gl_FragCoord.xy);
    vec3 scene = decode_pq(texelFetch(plane, at, 0).rgb);
    scene = half_grid(graded ? correct_hdr(scene) : scene);
    vec4 pixel = texelFetch(hud, at, 0);
    if (any(notEqual(pixel, vec4(0)))) {
        Average sum = Average(vec3(0), vec3(0), 0.0, 0.0, 0.0);
        sample_texel(sum, pixel, 1.0);
        vec3 linear = sum.light * (sum.cover > 0.0 ? 1.0 / sum.cover : 0.0);
        vec3 shown = linear * sum.alpha + sum.excess;
        vec4 top = keyed(shown, shown, sum.alpha);
        scene = half_grid(fma(scene, vec3(1.0 - top.a), top.rgb));
    }
    colour = vec4(encode_pq(scene), 1.0);
}
#else
#if TAPS == 2
// The scene shown smaller than it was drawn, 2560x1440 on a 1920x1080 screen: Catmull-Rom in linear light. The
// average below softens it. Unwidened, so only for reductions up to 4:3, where little is skipped. Held to the four
// nearest texels, it cannot ring.
vec4 catmull(float t) {
    float t2 = t * t;
    float t3 = t2 * t;
    return vec4(
        -0.5 * t3 + t2 - 0.5 * t,
         1.5 * t3 - 2.5 * t2 + 1.0,
        -1.5 * t3 + 2.0 * t2 + 0.5 * t,
         0.5 * t3 - 0.5 * t2
    );
}

vec3 crisp(vec2 centre) {
    ivec2 near = ivec2(floor(centre - 0.5));
    ivec2 first = near - 1;
    vec2 t = centre - 0.5 - vec2(near);
    vec4 wx = catmull(t.x);
    vec4 wy = catmull(t.y);
    vec3 sum = vec3(0), least = vec3(1e9), most = vec3(0);
    [[unroll]] for (int y = 0; y < 4; ++y) {
        vec3 row = vec3(0);
        [[unroll]] for (int x = 0; x < 4; ++x) {
            Average one = Average(vec3(0), vec3(0), 0.0, 0.0, 0.0);
            sample_texel(one, read_texel(first + ivec2(x, y)), 1.0);
            row += one.light * wx[x];
            if ((x == 1 || x == 2) && (y == 1 || y == 2)) {
                least = min(least, one.light);
                most = max(most, one.light);
            }
        }
        sum += row * wy[y];
    }
    return clamp(sum, least, most);
}
#endif

void main() {
#if TAPS == 2
    if (!over && aligned && all(lessThan(pc.footprint, vec2(1.34)))) {
        vec3 light = crisp(uv * pc.size);
        vec3 seen = sdr_output ? encode(light) : light;
        colour = keyed(!graded ? seen : sdr_output ? correct(light) : correct_hdr(light), seen, 1.0);
        return;
    }
#endif
    vec2 footprint = sdr_output && !pq_input ? pc.footprint : max(pc.footprint, vec2(1));
    vec2 centre = uv * pc.size;
    vec2 low = max(centre - footprint * 0.5, min(pc.rect.xy, pc.rect.zw) * pc.size);
    vec2 high = min(centre + footprint * 0.5, max(pc.rect.xy, pc.rect.zw) * pc.size);
    ivec2 first = ivec2(floor(low));
    Average sum = Average(vec3(0), vec3(0), 0.0, 0.0, 0.0);
#if TAPS < 0
    ivec2 past = ivec2(ceil(high));
    for (int y = first.y; y < past.y; y++) {
        for (int x = first.x; x < past.x; x++) {
            vec2 amount = coverage(ivec2(x, y), low, high);
            sample_texel(sum, read_texel(ivec2(x, y)), amount.x * amount.y);
        }
    }
#elif TAPS == 1
    sample_texel(sum, read_texel(ivec2(centre)), 1.0);
#else
    const float whole = float(TAPS - 1);
    vec2 extent = roundEven(pc.size / footprint);
    vec2 extra = pc.size - extent * whole;
    vec2 d = roundEven(extent / extra);
    vec2 pixel = floor(uv * extent);
    vec2 group = floor(uv * extra);
    vec2 phase = pixel - group * d;
    if (aligned) first = ivec2(pixel * whole + group);
    vec2 widths[TAPS];
    [[unroll]] for (int i = 0; i < TAPS; ++i) {
        vec2 span = i == 0 ? d - phase : i == TAPS - 1 ? phase + 1.0 : d;
        widths[i] = aligned ? span : coverage(first + i, low, high);
    }
    vec4 pixels[TAPS * TAPS];
    uvec4 bits = uvec4(0);
    [[unroll]] for (int i = 0; i < TAPS * TAPS; ++i) {
        pixels[i] = read_texel(first + ivec2(i % TAPS, i / TAPS));
        bits |= floatBitsToUint(pixels[i]);
    }
    if (over && !pq_input && aligned && all(equal(bits, uvec4(0)))) discard;
    [[unroll]] for (int i = 0; i < TAPS * TAPS; ++i) {
        sample_texel(sum, pixels[i], widths[i % TAPS].x * widths[i / TAPS].y);
    }
#endif
    float per_weight = sum.weight > 0.0 ? 1.0 / sum.weight : 0.0;
    vec3 linear = sum.light * (sum.cover > 0.0 ? 1.0 / sum.cover : 0.0);
    float alpha = sum.alpha * per_weight;
    vec3 shown = sdr_output ? encode(linear) : linear;
    if (over && !pq_input) shown = shown * alpha + sum.excess * per_weight;
    colour = keyed(!graded ? shown : sdr_output ? correct(linear) : correct_hdr(linear), shown, alpha);
}
#endif
#endif
