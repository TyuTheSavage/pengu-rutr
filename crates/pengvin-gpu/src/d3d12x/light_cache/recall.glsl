const uint MANY = 512u;
const uint FAR = 0x20000000u;
const uint SPECIAL = 0x8000u;

uint unbroken;

void begin() {
    Region whole = frame.regions.at[frame.regionMask + 1u];
    unbroken = cut(whole) ? 0u : frame.now - whole.changed;
}

vec3 unproject(uvec2 pixel) {
    Floats v = frame.view;
    vec2 p = (vec2(pixel) + 0.5) * vec2(v.at[19], v.at[20]) * 2.0 - 1.0;
    vec3 across = vec3(v.at[4], v.at[7], v.at[10]);
    vec3 down = vec3(v.at[5], v.at[8], v.at[11]);
    vec3 ahead = vec3(v.at[6], v.at[9], v.at[12]);
    return across * p.x - down * p.y + ahead;
}

vec3 world() {
    return vec3(frame.world.at[0], frame.world.at[1], frame.world.at[2]);
}

bool landed(uint at, out uvec3 hit) {
    hit = uvec3(frame.hits.at[at * 3u], frame.hits.at[at * 3u + 1u], frame.hits.at[at * 3u + 2u]);
    return int(hit.z) < 0 && (hit.y & 1023u) != 1023u && (hit.x & 0x7c00u) != 0x7c00u;
}

float distanceTo(uvec3 hit) {
    return unpackHalf2x16(hit.x & 0x7fffu).x;
}

uint solid(Floats o, uint object) {
    uint at = object * 16u;
    ivec3 place = ivec3(floor((vec3(o.at[at + 3u], o.at[at + 7u], o.at[at + 11u]) - world()) * 4.0));
    ivec3 facing = ivec3(round(vec3(o.at[at], o.at[at + 4u], o.at[at + 8u]) * 8.0));
    return scramble(uvec4(place, facing.x * 961 + facing.y * 31 + facing.z)).x;
}

uvec2 spot(ivec3 cell, uint surface) {
    uvec4 mixed = scramble(uvec4(cell, surface));
    return uvec2(mixed.x & frame.slotMask & ~(WAYS - 1u), max(mixed.y, 1u));
}

uint known(uvec2 spot, uint region, out uint state) {
    state = 0u;
    uint foundSlot = ~0u;
    for (uint way = 0u; way < WAYS; ++way) {
        uint slot = spot.x + way;
        if (frame.slots.at[slot].x != spot.y) continue;
        foundSlot = slot;
        break;
    }
    if (foundSlot == ~0u) return ~0u;
    uint mark = region << 16u | (frame.now & 0xffffu);
    for (;;) {
        uint first = subgroupBroadcastFirst(foundSlot);
        if (first == foundSlot) {
            if (subgroupElect()) frame.slots.at[foundSlot].y = mark;
            break;
        }
    }
    state = frame.cells.at[foundSlot].state;
    uint age = (frame.now - (state >> 16u)) & 0xffffu;
    uint quiet = min(frame.now - frame.regions.at[region].changed, unbroken);
    bool trusted = (state & SAMPLES) >= TRUSTED && (state & DOUBTED) == 0u;
    return trusted && age <= EXPIRES && age < quiet ? foundSlot : ~0u;
}

uint recall(uvec2 objects, uvec3 hit, vec3 place, vec3 d, float reach, bool allowCoarse, inout Learnt found, out uint turns) {
    int level = clamp(findMSB(uint(reach)), 0, 10);
    float size = exp2(float(level));
    ivec3 coarse = ivec3(floor(place / size));
    ivec3 fine = ivec3(floor(place * 4.0 / size));
    uint object = (hit.z & FAR) != 0u ? ~0u : hit.y >> 17u;
    uint identity = object >= objects.y >> 16u ? 0u : solid(Floats(uvec2(objects.x, objects.y & 0xffffu)), object);
    uint octant = uint(d.x < 0.0) | uint(d.y < 0.0) << 1u | uint(d.z < 0.0) << 2u;
    uint surface = uint(level) | octant << 4u | hit.x >> 27u << 7u | frame.kind << 16u;
    uint region = scramble(uvec4(coarse >> 1, level)).x & frame.regionMask;
    found.region = region;
    found.fine = spot(fine, surface + identity);
    found.coarse = allowCoarse ? spot(coarse, (surface | 0x1000u) + identity) : uvec2(0u);
    uint state;
    uint slot = known(found.fine, region, state);
    if (slot != ~0u) {
        bool steady = (state & SAMPLES) >= 24u && frame.pasts.at[slot].spread < 0.35;
        turns = steady ? 15u : 7u;
        return slot;
    }
    if ((state & DOUBTED) != 0u || found.coarse.y == 0u) {
        turns = 7u;
        return ~0u;
    }
    slot = known(found.coarse, region, state);
    bool steady = slot != ~0u && (state & SAMPLES) >= 24u && frame.pasts.at[slot].spread < 0.35;
    turns = steady ? 7u : 3u;
    return slot;
}

void enqueue(uint at, Learnt found) {
    if (at >= frame.queueLength) return;
    uint state;
    if (found.coarse.y != 0u) known(found.coarse, found.region, state);
    frame.queue.at[at] = found;
}

bool skips(uint ray, uint material, uint many, uint turns) {
    uint who = many < MANY ? material : ray;
    return (((scramble(uvec4(who, 0u, 0u, 0u)).x >> 16u) + frame.now) & turns) != 0u;
}

void uncount(uint material) {
    for (;;) {
        uint first = subgroupBroadcastFirst(material);
        if (first == material) {
            uint fewer = uint(-int(subgroupBallotBitCount(subgroupBallot(true))));
            if (!subgroupElect()) return;
            if ((material & SPECIAL) != 0u) atomicAdd(frame.special.at[material & ~SPECIAL], fewer);
            else atomicAdd(frame.bins.at[material], fewer);
            return;
        }
    }
}
