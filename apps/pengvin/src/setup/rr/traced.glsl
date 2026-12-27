const int REACH = 6;

// Texels are read several at once, before any is looked at: one that waits for another costs far more than one too many.
bool inside(ivec2 q, ivec2 size) {
    return all(greaterThanEqual(q, ivec2(0))) && all(lessThan(q, size));
}

// The sum of all weights below.
const float ALL = 19.367347;

void tracedRow(ivec2 p, float z, int y, ivec2 size, inout float traced, inout float all) {
    uint ray[REACH + 1];
    float there[REACH + 1];
    [[unroll]] for (int i = 0; i <= REACH; ++i) {
        ivec2 q = p + ivec2(2 * i - REACH + (y >> 1 & 1), y);
        ray[i] = texelFetch(rays, q, 0).x;
        there[i] = texelFetch(depth, q, 0).x;
    }
    [[unroll]] for (int i = 0; i <= REACH; ++i) {
        int x = 2 * i - REACH;
        if (!inside(p + ivec2(x + (y >> 1 & 1), y), size)) continue;
        float weight = max(1.0 - float(x * x + y * y) / float((REACH + 1) * (REACH + 1)), 0.0);
        all += weight;
        if (ray[i] != NONE && (ray[i] & UNTRACED) == 0u && abs(there[i] - z) <= 0.02 * z) traced += weight;
    }
}

// How much of the surface around a pixel is traced, or 1 from `enough` on: its own row nearly always has that much.
// Whoever includes this says whether to unroll it.
float tracedAround(ivec2 p, float z, float enough) {
    ivec2 size = textureSize(rays, 0);
    float traced = 0.0, all = 0.0;
    tracedRow(p, z, 0, size, traced, all);
    if (traced > enough * ALL) return 1.0;
    [[TAPS]] for (int i = 0; i < REACH; ++i) tracedRow(p, z, i * 2 - REACH + (i < REACH / 2 ? 0 : 2), size, traced, all);
    return traced / max(all, 1e-3);
}
