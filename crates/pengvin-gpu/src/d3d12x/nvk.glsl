#ifndef PENGVIN_NVK_LAYER
#define PENGVIN_NVK_LAYER

#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_spirv_intrinsics : require

#define MODULE(n) spirv_instruction(set = "PengVIn.module", id = n)

MODULE(0x00) uint moduleConstants1(uint64_t base, uint lead, uint rows, uint at, uint unit, uint grain);
MODULE(0x00) uvec2 moduleConstants2(uint64_t base, uint lead, uint rows, uint at, uint unit, uint grain);
MODULE(0x00) uvec3 moduleConstants3(uint64_t base, uint lead, uint rows, uint at, uint unit, uint grain);
MODULE(0x00) uvec4 moduleConstants4(uint64_t base, uint lead, uint rows, uint at, uint unit, uint grain);

MODULE(0x01) uint moduleLoad1(uint64_t base, uint offset, bool live, uint at, uint unit, uint how);
MODULE(0x01) uvec2 moduleLoad2(uint64_t base, uint offset, bool live, uint at, uint unit, uint how);
MODULE(0x01) uvec3 moduleLoad3(uint64_t base, uint offset, bool live, uint at, uint unit, uint how);
MODULE(0x01) uvec4 moduleLoad4(uint64_t base, uint offset, bool live, uint at, uint unit, uint how);
MODULE(0x02) void moduleStore1(uint value, uint64_t base, uint offset, bool live, uint at, uint unit, uint how);
MODULE(0x02) void moduleStore2(uvec2 value, uint64_t base, uint offset, bool live, uint at, uint unit, uint how);
MODULE(0x02) void moduleStore3(uvec3 value, uint64_t base, uint offset, bool live, uint at, uint unit, uint how);
MODULE(0x02) void moduleStore4(uvec4 value, uint64_t base, uint offset, bool live, uint at, uint unit, uint how);

MODULE(0x04) vec4 moduleTexelF(uint how, uint cell, uint at);
MODULE(0x04) uvec4 moduleTexelU(uint how, uint cell, uint at);
MODULE(0x04) vec4 moduleFetch1F(uint how, uint image, int x);
MODULE(0x04) vec4 moduleFetch2F(uint how, uint image, int x, int y);
MODULE(0x04) uvec4 moduleFetch2U(uint how, uint image, int x, int y);
MODULE(0x04) vec4 moduleFetch3F(uint how, uint image, int x, int y, int z);
MODULE(0x04) uvec4 moduleFetch3U(uint how, uint image, int x, int y, int z);
MODULE(0x07) vec4 moduleRead2F(uint how, uint image, int x, int y);
MODULE(0x07) uvec4 moduleRead2U(uint how, uint image, int x, int y);
MODULE(0x07) vec4 moduleRead3F(uint how, uint image, int x, int y, int z);
MODULE(0x07) uvec4 moduleRead3U(uint how, uint image, int x, int y, int z);
MODULE(0x08) void moduleWrite2F(uint how, uint image, int x, int y, float r, float g, float b, float a);
MODULE(0x08) void moduleWrite2U(uint how, uint image, int x, int y, uint r, uint g, uint b, uint a);
MODULE(0x08) void moduleWrite3F(uint how, uint image, int x, int y, int z, float r, float g, float b, float a);
MODULE(0x08) void moduleWrite3U(uint how, uint image, int x, int y, int z, uint r, uint g, uint b, uint a);
MODULE(0x08) void moduleWriteTexel(uint how, uint cell, uint at, uint r, uint g, uint b, uint a);
MODULE(0x06) uvec4 moduleSize(uint how, uint image, int level);

MODULE(0x12) float recip(float x);
MODULE(0x13) float satFast(float x);
MODULE(0x14) uint mulHigh(uint a, uint b);
MODULE(0x16) uint packHalvesDown(float low, float high);
MODULE(0x17) uint add3(uint a, uint b, uint c);

const uint DIM_1D = 0u;
const uint DIM_2D = 1u;
const uint DIM_3D = 2u;
const uint DIM_2D_ARRAY = 5u;
const uint DIM_TEXELS = 9u;
const uint FIXED = 4u;

#ifdef PENGVIN_NVK_HEAP
const uint PLACED = 0x10000u;
#else
const uint PLACED = 0u;
#endif

#ifdef PENGVIN_NVK_HEAP
const uint PICKED = 0x30000u;
#define heapImage(table, id) heapNumber(table, id, moduleLoad1(titleTable(table), (id) << 5, true, 4u, 4u, FIXED))
uint heapNumber(uint table, uint id, uint mark) {
    return ((table >> 5) + (id & 0x7ffffffu)) & uint(int(mark) >> 31);
}
#else
const uint PICKED = 0u;
const uint IMAGE_STAMP = 0xe5a00000u;
const uint LAST_IMAGE = 0xfffffu;
uint imageNumber(uint word) {
    uint number = word ^ IMAGE_STAMP;
    return number <= LAST_IMAGE ? number : 0u;
}
#define heapImage(table, id) imageNumber(moduleLoad1(titleTable(table), (id) << 5, true, 20u, 4u, FIXED))
#endif

uint titleHigh(uint word) {
    uint high = word & 0xffffu;
#ifdef PENGVIN_NVK_HEAP
    return min(high, 0x20u);
#else
    return high < 0x20u ? high : 0x21u;
#endif
}

uint64_t titleTable(uint low) {
    return uint64_t(low & ~15u);
}

#define tableWord(table, at) moduleConstants1(titleTable(table), 0u, 4096u, at, 4u, 16u)
#define tableRow(table, at) moduleConstants4(titleTable(table), 0u, 4096u, at, 16u, 16u)

#ifdef PENGVIN_NVK_HEAP
uint heapPlace(uint table, uint at, uint mark) {
    return ((table >> 5) + (at >> 5)) & uint(int(mark) >> 31);
}
#define tableImage(table, at) heapPlace(table, at, tableWord(table, (at) + 4u))
#else
#define tableImage(table, at) imageNumber(tableWord(table, (at) + 20u))
#endif

#ifdef PENGVIN_NVK_HEAP
#define wideImage(table, at) (bitfieldExtract(tableWord(table, (at) + 12u), 12, 11) == 0x12u)
#else
#define wideImage(table, at) ((tableWord(table, (at) + 12u) >> 20 & 1u) != 0u)
#endif

#ifdef PENGVIN_NVK_HEAP
#define tableSampler(table, at) (((table) >> 4) + ((at) >> 4))
#else
#define tableSampler(table, at) (tableWord(table, (at) + 12u) << 4 & 0xfff00000u)
#endif

struct Constants {
    uint64_t base;
    uint rows;
};

Constants constantsOf(uvec4 view) {
    uint bytes = min(view.z, 65536u) * max(bitfieldExtract(view.y, 16, 14), 1u);
    return Constants(packUint2x32(uvec2(view.x & ~15u, titleHigh(view.y))), min((bytes + 15u) >> 4, 4096u));
}

Constants cbvOf(uvec4 view) {
    return Constants(packUint2x32(uvec2(view.x & ~15u, titleHigh(view.y))), min(view.z, 4096u));
}

Constants recordOf(uvec4 view) {
    return Constants(packUint2x32(uvec2(view.x & ~15u, titleHigh(view.y))), view.z != 0u ? 4096u : 0u);
}

#define constant1(c, at) moduleConstants1((c).base, 0u, (c).rows, at, 4u, 16u)
#define constant2(c, at) moduleConstants2((c).base, 0u, (c).rows, at, 4u, 16u)
#define constant3(c, at) moduleConstants3((c).base, 0u, (c).rows, at, 4u, 16u)
#define constant4(c, at) moduleConstants4((c).base, 0u, (c).rows, at, 4u, 16u)
#define constantRow(c, at) moduleConstants4((c).base, 0u, (c).rows, at, 16u, 16u)
#define constantRowAt(c, moving, at) moduleConstants4((c).base, moving, (c).rows, at, 16u, 16u)

struct Card {
    uint64_t base;
    uint lead;
    uint rows;
};

Card cardOf(uvec4 view, uint unit) {
    return Card(packUint2x32(uvec2(view.x & ~63u, titleHigh(view.y))), view.x & (64u - unit), view.z != 0u ? 4096u : 0u);
}

#define card1(c, at) moduleConstants1((c).base, (c).lead, (c).rows, at, 4u, 64u)
#define card2(c, at, unit) moduleConstants2((c).base, (c).lead, (c).rows, at, unit, 64u)
#define card4(c, at, unit) moduleConstants4((c).base, (c).lead, (c).rows, at, unit, 64u)

#ifdef PENGVIN_NVK_HEAP
const uint FLAWED = 0x80000000u;
#define seatFlaw(table, at) (~tableWord(table, (at) + 4u))
#define seatOf(table, at, flaw) (((table) >> 5) + ((at) >> 5))
#else
const uint FLAWED = 0xfff00000u;
#define seatFlaw(table, at) (tableWord(table, (at) + 20u) ^ IMAGE_STAMP)
#define seatOf(table, at, flaw) (flaw)
#endif
#define seat(name, table, at) const uint name##Flaw = seatFlaw(table, at); uint name = seatOf(table, at, name##Flaw)
#define mend(name) name = (name##Flaw & FLAWED) != 0u ? 0u : name

struct Bytes {
    uint64_t base;
    uint size;
};

Bytes bytesOf(uvec4 view, uint unit) {
    uint stride = max(bitfieldExtract(view.y, 16, 14), 1u);
    return Bytes(packUint2x32(uvec2(view.x & ~(unit - 1u), titleHigh(view.y))), view.z * stride);
}

Bytes rowsOf(uvec4 view, uint stride, uint unit) {
    return Bytes(packUint2x32(uvec2(view.x & ~(unit - 1u), titleHigh(view.y))), view.z * stride);
}

#define holds(b, offset, end) ((offset) < max((b).size, (end) - 1u) - ((end) - 1u))

#define load1(b, offset, at) moduleLoad1((b).base, offset, holds(b, offset, (at) + 4u), at, 4u, 0u)
#define load2(b, offset, at, unit) moduleLoad2((b).base, offset, holds(b, offset, (at) + 8u), at, unit, 0u)
#define load3(b, offset, at, unit) moduleLoad3((b).base, offset, holds(b, offset, (at) + 12u), at, unit, 0u)
#define load4(b, offset, at, unit) moduleLoad4((b).base, offset, holds(b, offset, (at) + 16u), at, unit, 0u)
#define fieldsOf(view) bytesOf(view, 4u)
#define field1(b, at) load1(b, 0u, at)
#define field2(b, at) load2(b, 0u, at, 4u)
#define field4(b, at) load4(b, 0u, at, 4u)
#define store1(b, offset, at, value) moduleStore1(value, (b).base, offset, holds(b, offset, (at) + 4u), at, 4u, 0u)
#define store2(b, offset, at, unit, value) moduleStore2(value, (b).base, offset, holds(b, offset, (at) + 8u), at, unit, 0u)
#define store3(b, offset, at, unit, value) moduleStore3(value, (b).base, offset, holds(b, offset, (at) + 12u), at, unit, 0u)
#define store4(b, offset, at, unit, value) moduleStore4(value, (b).base, offset, holds(b, offset, (at) + 16u), at, unit, 0u)

#define tableTexels(table, at) tableRow(table, (at) + 16u).xyz

uint texelAt(uvec3 cell, uint index) {
    return index < cell.z ? cell.y + index : ~0u;
}

vec4 texelF(uvec3 cell, uint index) { return moduleTexelF(DIM_TEXELS | PLACED, cell.x, texelAt(cell, index)); }
uvec4 texelU(uvec3 cell, uint index) { return moduleTexelU(DIM_TEXELS | PLACED, cell.x, texelAt(cell, index)); }
void writeTexel(uvec3 cell, uint index, uvec4 v) {
    moduleWriteTexel(DIM_TEXELS | PLACED, cell.x, texelAt(cell, index), v.x, v.y, v.z, v.w);
}

uvec4 cellU(uvec3 cell, uint index) { return moduleTexelU(DIM_TEXELS, cell.x, texelAt(cell, index)); }
vec4 cellF(uvec3 cell, uint index) { return moduleTexelF(DIM_TEXELS, cell.x, texelAt(cell, index)); }
void writeCell(uvec3 cell, uint index, uvec4 v) {
    moduleWriteTexel(DIM_TEXELS, cell.x, texelAt(cell, index), v.x, v.y, v.z, v.w);
}

vec4 fetch2F(uint image, ivec2 p) { return moduleFetch2F(DIM_2D | PLACED, image, p.x, p.y); }
uvec4 fetch2U(uint image, ivec2 p) { return moduleFetch2U(DIM_2D | PLACED, image, p.x, p.y); }
vec4 fetchLevel2F(uint image, ivec2 p, int level) { return moduleFetch3F(DIM_2D | 16u | PLACED, image, p.x, p.y, level); }
vec4 fetch3F(uint image, ivec3 p) { return moduleFetch3F(DIM_3D | PLACED, image, p.x, p.y, p.z); }
uvec4 fetch3U(uint image, ivec3 p) { return moduleFetch3U(DIM_3D | PLACED, image, p.x, p.y, p.z); }
vec4 fetchArrayF(uint image, ivec3 p) { return moduleFetch3F(DIM_2D_ARRAY | PLACED, image, p.x, p.y, p.z); }
uvec4 fetchArrayU(uint image, ivec3 p) { return moduleFetch3U(DIM_2D_ARRAY | PLACED, image, p.x, p.y, p.z); }
vec4 read2F(uint image, ivec2 p) { return moduleRead2F(DIM_2D | PLACED, image, p.x, p.y); }
uvec4 read2U(uint image, ivec2 p) { return moduleRead2U(DIM_2D | PLACED, image, p.x, p.y); }
vec4 read3F(uint image, ivec3 p) { return moduleRead3F(DIM_3D | PLACED, image, p.x, p.y, p.z); }
void write2F(uint image, ivec2 p, vec4 v) { moduleWrite2F(DIM_2D | PLACED, image, p.x, p.y, v.x, v.y, v.z, v.w); }
void write2U(uint image, ivec2 p, uvec4 v) { moduleWrite2U(DIM_2D | PLACED, image, p.x, p.y, v.x, v.y, v.z, v.w); }
void write3F(uint image, ivec3 p, vec4 v) { moduleWrite3F(DIM_3D | PLACED, image, p.x, p.y, p.z, v.x, v.y, v.z, v.w); }
void writeArrayF(uint image, ivec3 p, vec4 v) { moduleWrite3F(DIM_2D_ARRAY | PLACED, image, p.x, p.y, p.z, v.x, v.y, v.z, v.w); }

#ifdef PENGVIN_NVK_HEAP
MODULE(0x03) vec4 moduleSample1(uint how, uint image, uint state, float x);
MODULE(0x03) vec4 moduleSample2(uint how, uint image, uint state, float x, float y);
MODULE(0x03) vec4 moduleSample3(uint how, uint image, uint state, float x, float y, float z);
MODULE(0x03) vec4 moduleSample4(uint how, uint image, uint state, float x, float y, float z, float w);
#define sample1(how, image, state, x) moduleSample1((how) | PLACED, image, state, x)
#define sample2(how, image, state, x, y) moduleSample2((how) | PLACED, image, state, x, y)
#define sample3(how, image, state, x, y, z) moduleSample3((how) | PLACED, image, state, x, y, z)
#define sample4(how, image, state, x, y, z, w) moduleSample4((how) | PLACED, image, state, x, y, z, w)
#else
MODULE(0x03) vec4 moduleSample1(uint how, uint image, float x);
MODULE(0x03) vec4 moduleSample2(uint how, uint image, float x, float y);
MODULE(0x03) vec4 moduleSample3(uint how, uint image, float x, float y, float z);
MODULE(0x03) vec4 moduleSample4(uint how, uint image, float x, float y, float z, float w);
#define sample1(how, image, state, x) moduleSample1(how, (image) | (state), x)
#define sample2(how, image, state, x, y) moduleSample2(how, (image) | (state), x, y)
#define sample3(how, image, state, x, y, z) moduleSample3(how, (image) | (state), x, y, z)
#define sample4(how, image, state, x, y, z, w) moduleSample4(how, (image) | (state), x, y, z, w)
#endif

#ifdef PENGVIN_NVK_HEAP
MODULE(0x03) float moduleCompare3(uint how, uint image, uint state, float x, float y, float than);
MODULE(0x03) float moduleCompare4(uint how, uint image, uint state, float x, float y, float z, float than);
#else
MODULE(0x03) float moduleCompare3(uint how, uint image, float x, float y, float than);
MODULE(0x03) float moduleCompare4(uint how, uint image, float x, float y, float z, float than);
#endif

const uint AT_BASE = 3u << 4;
const uint AT_LEVEL = 2u << 4;
const uint GATHER = 1u << 8;
const uint COMPARE = 1u << 7;
const uint DIM_CUBE = 3u;

#ifdef PENGVIN_NVK_HEAP
#define imageAt2(how, HERE, image, state, at) moduleSample2((how) | HERE, image, state, (at).x, (at).y)
#define imageAt3(how, HERE, image, state, at) moduleSample3((how) | HERE, image, state, (at).x, (at).y, (at).z)
#define imageAt4(how, HERE, image, state, at) moduleSample4((how) | HERE, image, state, (at).x, (at).y, (at).z, (at).w)
#define compareAt2(how, HERE, image, state, at, than) moduleCompare3((how) | COMPARE | HERE, image, state, (at).x, (at).y, than)
#define compareAt3(how, HERE, image, state, at, than) moduleCompare4((how) | COMPARE | HERE, image, state, (at).x, (at).y, (at).z, than)
#else
#define imageAt2(how, HERE, image, state, at) moduleSample2(how, (image) | (state), (at).x, (at).y)
#define imageAt3(how, HERE, image, state, at) moduleSample3(how, (image) | (state), (at).x, (at).y, (at).z)
#define imageAt4(how, HERE, image, state, at) moduleSample4(how, (image) | (state), (at).x, (at).y, (at).z, (at).w)
#define compareAt2(how, HERE, image, state, at, than) moduleCompare3((how) | COMPARE, (image) | (state), (at).x, (at).y, than)
#define compareAt3(how, HERE, image, state, at, than) moduleCompare4((how) | COMPARE, (image) | (state), (at).x, (at).y, (at).z, than)
#endif
#define pickedLevel2(image, state, at, level) imageAt3(DIM_2D | AT_LEVEL, PICKED, image, state, vec3(at, level))
#define pickedBase2(image, state, at) imageAt2(DIM_2D | AT_BASE, PICKED, image, state, at)
vec4 sampleBase2(uint image, uint state, vec2 at) { return sample2(DIM_2D | AT_BASE, image, state, at.x, at.y); }
vec4 sampleLevel2(uint image, uint state, vec2 at, float level) { return sample3(DIM_2D | AT_LEVEL, image, state, at.x, at.y, level); }
vec4 sampleBase3(uint image, uint state, vec3 at) { return sample3(DIM_3D | AT_BASE, image, state, at.x, at.y, at.z); }
vec4 sampleLevel3(uint image, uint state, vec3 at, float level) { return sample4(DIM_3D | AT_LEVEL, image, state, at.x, at.y, at.z, level); }
vec4 sampleArrayBase(uint image, uint state, vec3 at) { return sample3(DIM_2D_ARRAY | AT_BASE, image, state, at.x, at.y, at.z); }
vec4 gather2(uint image, uint state, vec2 at) { return sample2(DIM_2D | GATHER, image, state, at.x, at.y); }

#ifdef PENGVIN_ROWS
layout(push_constant, std430) uniform Joined { layout(offset = 128) uvec2 table; } joined;

uint userWords[12];
uint dispatchGroup;

void takeRow(uint index) {
    uint low = joined.table.x & ~63u;
    uvec2 cell = moduleConstants2(packUint2x32(uvec2(low + (index & ~7u) * 8u, joined.table.y)), (index & 7u) * 8u, 4u, 0u, 8u, 16u);
    uint64_t row = packUint2x32(uvec2(low + cell.x, joined.table.y));
    uvec4 words0 = moduleConstants4(row, 0u, 4u, 0u, 16u, 16u);
    uvec4 words1 = moduleConstants4(row, 0u, 4u, 16u, 16u, 16u);
    uvec4 words2 = moduleConstants4(row, 0u, 4u, 32u, 16u, 16u);
    userWords = uint[12](words0.x, words0.y, words0.z, words0.w, words1.x, words1.y, words1.z, words1.w, words2.x, words2.y, words2.z, words2.w);
    dispatchGroup = cell.y & 0xffffu;
}
#endif

#endif
