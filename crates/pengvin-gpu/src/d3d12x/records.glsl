struct Record {
    uint64_t source;
    uint64_t destination;
    uint64_t count;
    uint64_t stats;
    uint stride;
    uint maxDraws;
    uint most;
    uint gridRows;
};

layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer Table { Record entry[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer Pairs { u64vec2 pair[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Words { uint word[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer Stats { uint word[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) writeonly buffer Result { uint word[]; };

bool counted(uint64_t source, uint64_t address, uint i) {
    uint limit = Words(address == 0ul ? source : address).word[0];
    return address == 0ul || i < limit;
}

void measure(uint64_t stats, uint64_t source, uvec4 record, uint last, bool wide, bool refused) {
    if (!wide && !refused) return;
    Stats s = Stats(stats);
    atomicAdd(s.word[WIDE], uint(wide));
    if (refused) atomicAdd(s.word[REFUSED], 1u);
    uvec2 address = unpackUint2x32(source);
    atomicExchange(s.word[ODD_AT], address.x);
    atomicExchange(s.word[ODD_AT + 1], address.y);
    atomicExchange(s.word[ODD], record.x);
    atomicExchange(s.word[ODD + 1], record.y);
    atomicExchange(s.word[ODD + 2], record.z);
    atomicExchange(s.word[ODD + 3], record.w);
    atomicExchange(s.word[ODD + 4], last);
}

uvec3 work(uint64_t source, uint64_t stats, uint limit) {
    Words src = Words(source);
    uvec3 xyz = uvec3(src.word[0], src.word[1], src.word[2]);
    bool refused = xyz.x > limit;
#ifdef DISPATCH
    const uint side = 65535u;
    refused = refused || xyz.y > side || xyz.z > side;
#endif
    measure(stats, source, uvec4(xyz, 0), 0, xyz.y != 1u || xyz.z != 1u, refused);
    return refused ? uvec3(0) : xyz;
}

uint groups(u64vec2 pair, uint i, Record draw) {
    if (!counted(pair.x, pair.y, i)) return 0u;
    return work(pair.x, draw.stats, draw.most).x;
}

void indexedStream(uint64_t address, uint n, uint vertices, uint first, uint base, uint vertexWords) {
    Result dst = Result(address);
    dst.word[0] = vertices * n;
    dst.word[1] = 1u;
    dst.word[2] = base + n * vertexWords;
    dst.word[3] = 0u;
    dst.word[4] = first;
}

void stream(uint64_t address, uint n, uint vertices, uint first) {
    Result dst = Result(address);
    dst.word[0] = n;
    dst.word[1] = 1;
    dst.word[2] = 1;
    dst.word[3] = vertices;
    dst.word[4] = n;
    dst.word[5] = 0;
    dst.word[6] = first;
}
