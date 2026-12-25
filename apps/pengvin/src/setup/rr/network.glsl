#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_spirv_intrinsics : require
#extension GL_KHR_shader_subgroup_basic : require

spirv_instruction(extensions = ["SPV_VALVE_mixed_float_dot_product"], capabilities = [6912], id = 6916)
float dot2(f16vec2 a, f16vec2 b, float sum);

layout(local_size_x_id = 0) in;
layout(constant_id = 1) const uint INPUTS = 16;
layout(constant_id = 2) const uint OUTPUTS = 16;
layout(constant_id = 3) const uint ROWS = 1;
layout(constant_id = 4) const uint LINES = 1;
layout(constant_id = 5) const uint PARTS = 1;
layout(constant_id = 6) const uint BASE = 0;
layout(constant_id = 7) const uint SOURCE = 0;

const uint COLUMNS = 32, WORDS = INPUTS / 16, BATCH = 4;

layout(binding = 0) readonly buffer Biases { float biases[]; };
layout(binding = 1) buffer Maps { uvec4 maps[]; };
layout(binding = 2) uniform Shapes { uvec4 shapes[256]; };
layout(binding = 3) readonly buffer Weights { uint weights[]; };

float sums[LINES][48];
f16vec2 signal[LINES][8];

uint at(uvec4 shape, uvec2 pixel, uint channels) {
    return shape.z / 16 + ((pixel.y + 1) * (shape.x + 34) + pixel.x + 1) * (channels / 16);
}
uvec2 cell(uint line) {
    return uvec2(gl_SubgroupInvocationID, gl_SubgroupID / PARTS * LINES + line);
}
bool covered(uvec4 shape, uvec2 pixel, uint block) {
    return pixel.x < (shape.x + block - 1) / block * block && pixel.y < shape.y;
}

f16vec2 decode(u16vec2 bytes) {
    u16vec2 bits = u16vec2(i16vec2(bytes) >> int16_t(1)) & uint16_t(0xbfff);
    return uint16BitsToFloat16(bits) * float16_t(256);
}
u16vec2 encode(f16vec2 value) {
    u16vec2 sign = (float16BitsToUint16(value) >> uint16_t(8)) & uint16_t(0x80);
    u16vec2 bits = float16BitsToUint16(value * float16_t(0.00390625));
    bits += uint16_t(63) + ((bits >> uint16_t(7)) & uint16_t(1));
    return ((bits >> uint16_t(7)) & uint16_t(0x7f)) | sign;
}

void read(uint line, uint index) {
    uvec4 bytes = maps[index];
    [[unroll]] for (uint i = 0; i < 4; ++i) {
        u16vec2 half2 = unpack16(bytes[i]);
        signal[line][i * 2] = decode(half2 << uint16_t(8));
        signal[line][i * 2 + 1] = decode(half2 & uint16_t(0xff00));
    }
}
f16vec2[8] unpack(uvec4 low, uvec4 high) {
    f16vec2 values[8];
    [[unroll]] for (uint i = 0; i < 4; ++i) {
        values[i] = unpackFloat2x16(low[i]);
        values[i + 4] = unpackFloat2x16(high[i]);
    }
    return values;
}
uvec4 pack(f16vec2 values[8], uint first) {
    return uvec4(packFloat2x16(values[first]), packFloat2x16(values[first + 1]), packFloat2x16(values[first + 2]),
                 packFloat2x16(values[first + 3]));
}
f16vec2[8] narrow(uint line, uint word, float low) {
    f16vec2 values[8];
    [[unroll]] for (uint i = 0; i < 8; ++i) {
        uint first = word * 16 + i / 2 * 4 + i % 2;
        values[i] = f16vec2(clamp(vec2(sums[line][first], sums[line][first + 2]), low, 448.0));
    }
    return values;
}
void write(uint line, uint word, uint index) {
    f16vec2 values[8] = narrow(line, word, -448.0);
    uvec4 bytes;
    [[unroll]] for (uint i = 0; i < 4; ++i)
        bytes[i] = pack32(encode(values[i * 2]) | (encode(values[i * 2 + 1]) << uint16_t(8)));
    maps[index] = bytes;
}

void begin(uint count, uint index) {
    [[unroll]] for (uint i = 0; i < count; ++i)
        [[unroll]] for (uint line = 0; line < LINES; ++line)
            sums[line][i] = biases[index / 4 + i];
}
void multiply(uint count, uint index[LINES], uint stride) {
    const uint batch = min(count, BATCH);
    [[unroll]] for (uint first = 0; first < count; first += batch) {
        uint row[LINES][BATCH][8];
        [[unroll]] for (uint line = 0; line < LINES; ++line)
            [[unroll]] for (uint r = 0; r < batch; ++r)
                [[unroll]] for (uint i = 0; i < 8; ++i)
                    row[line][r][i] = weights[index[line] + (first + r) * stride / 2 + i];
        [[unroll]] for (uint i = 0; i < 8; ++i)
            [[unroll]] for (uint r = 0; r < batch; ++r)
                [[unroll]] for (uint line = 0; line < LINES; ++line) {
                    uint k = i ^ (r & 1);
                    sums[line][first + r] =
                        dot2(unpackFloat2x16(row[line][r][k]), signal[line][k], sums[line][first + r]);
                }
    }
}
void multiply(uint count, uint index, uint stride) {
    uint same[LINES];
    [[unroll]] for (uint line = 0; line < LINES; ++line)
        same[line] = index / 2;
    multiply(count, same, stride);
}
