#extension GL_EXT_samplerless_texture_functions : require
#extension GL_EXT_shader_image_load_formatted : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_control_flow_attributes : require
// Steps of AMD's filter that give what its own give for less: theirs read texels one after another, decode parts of the
// network's maps they never use and copy whole pictures.
const vec3 LUMINANCE = vec3(0.2125999927520751953125, 0.715200006961822509765625, 0.072200000286102294921875);
const float LEAST = 1.1035200259357225149869918823242e-05, SOME = 9.9999999747524270787835121154785e-07;

bool skipped(uvec2 p) {
    uvec2 tile = tiles[floatBitsToUint(frame[58].z) * (p.y >> 3) + (p.x >> 3)];
    return (((p.y & 4u) == 0u ? tile.x : tile.y) >> ((p.y & 3u) << 3 | (p.x & 7u)) & 1u) != 0u;
}

// The picture of eight that this frame writes. The one it reads is four further.
uint current() {
    return floatBitsToUint(frame[58].x) << 2 & 4u;
}

bool restarted() {
    return floatBitsToUint(frame[57].z) == 1u || floatBitsToUint(frame[50].x) == 0u;
}

f16vec4 decode(uint word) {
    u16vec4 bytes = u16vec4(word & 0xffu, word >> 8 & 0xffu, word >> 16 & 0xffu, word >> 24);
    return uint16BitsToFloat16((bytes & uint16_t(0x80)) << uint16_t(8) | (bytes & uint16_t(0x7f)) << uint16_t(7)) * float16_t(256);
}

f16vec4 squash(f16vec4 v) {
    return v * inversesqrt(v * v + float16_t(1.0));
}

// Images of halves round towards zero, which darkens what is filtered again each frame.
vec4 nearest(vec4 v) {
    precise vec4 scaled = v * 8193.0, rest = scaled - v, rounded = scaled - rest;
    return rounded;
}
