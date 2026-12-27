layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Grid {
    uint x;
    uint y;
    uint z;
};

struct Job {
    uint64_t grid;
    uint rowsAndShader;
    uint destination;
    uvec4 root[10];
};

layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Jobs {
    Job job[];
};

struct Command {
    uvec4 shader;
    uvec4 root[16];
    uvec4 groups;
};

layout(buffer_reference, std430, buffer_reference_align = 16) writeonly buffer Commands {
    uvec4 count;
    Command command[];
};

void enqueue(Jobs jobs, Commands commands, uint i, uint at, uvec3 groups) {
    commands.command[at].shader = uvec4(jobs.job[i].rowsAndShader >> 16, 0, 0, 0);
    for (uint k = 0; k < 10; ++k) commands.command[at].root[k] = jobs.job[i].root[k];
    commands.command[at].groups = uvec4(groups, 0);
}
