// shim_vk.c - multi frame generation for the FSR 4.0.2 ML frame generation provider, Vulkan.
//
// Built by `pengvin setup fsr-mfg` as amd_fidelityfx_framegeneration_vk_mfg.dll beside AMD's DLL; forwards the
// FFX API to AMD's DLL, and adds:
//
//   ffxDispatch(ffxDispatchDescFrameGeneration{ numGeneratedFrames = N (2..4), outputs[0..N-1] })
//     -> outputs[k] = generated frame at time (k+1)/(N+1) between the previous and the current frame
//
// The ML network runs once per real frame (t = 1/2, as AMD's provider does). Only the final compositor
// (mlfi_*_pass190) runs again per extra frame, as a SPIR-V variant that reads the network's outputs where
// each pixel's point is at t = 1/2, follows its flows to time t, and tilts the blend weights toward the
// nearer frame (variants_vk.h, build_variants_vk.py, make_pass190_spv.py).
// AMD's VK backend loads its device functions through the vkGetDeviceProcAddr of the backend
// description; the shim hands it its own, which wraps vkCreateShaderModule, vkDestroyShaderModule,
// vkCreateComputePipelines, vkDestroyPipeline, vkCmdBindPipeline and vkCmdDispatch. The variants are
// re-dispatched right after the provider's own pass190 dispatch, with its descriptor sets and push
// constants still bound (same pipeline layout). pass190 writes outputs[0]; each extra frame is made there
// and copied to its output.
//
// The host loads the real DLL itself and binds it with ffxMfgBind: PengVIn's PE loader answers few
// kernel32 calls, so this DLL has no CRT and imports only OutputDebugStringA and GetCurrentThreadId.
// Lean (1|2|3|4|6|12) and decisive (1|2|3) change live (ffxMfgSetLean, ffxMfgSetDecisive); variant
// pipelines are made on first use.
//
// N == 1, other dispatch types, and unknown providers pass straight through.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdint.h>
#include <stdarg.h>
#include <vulkan/vulkan.h>
#include "variants_vk.h"

#define EXPORT __declspec(dllexport)

// ------------------------------------------------------------------------------------------- freestanding
void* memcpy(void* d, const void* s, size_t n) { char* a = d; const char* b = s; while (n--) *a++ = *b++; return d; }
void* memset(void* d, int c, size_t n) { char* a = d; while (n--) *a++ = (char)c; return d; }
BOOL WINAPI DllMain(HINSTANCE h, DWORD r, LPVOID p) { (void)h; (void)r; (void)p; return TRUE; }

static int streq(const char* a, const char* b) { while (*a && *a == *b) a++, b++; return *a == *b; }

static void mfg_log(const char* fmt, ...)
{
    // %d %u %p %s only
    char buf[256]; int n = 0;
    va_list a; va_start(a, fmt);
    for (const char* f = fmt; *f && n < 220; f++) {
        if (*f != '%') { buf[n++] = *f; continue; }
        char t = *++f;
        if (t == 's') { const char* s = va_arg(a, const char*); while (s && *s && n < 220) buf[n++] = *s++; continue; }
        unsigned long long v; int neg = 0, base = 10;
        if (t == 'd') { long long x = va_arg(a, int); neg = x < 0; v = neg ? -x : x; }
        else if (t == 'p') { v = (unsigned long long)va_arg(a, void*); base = 16; buf[n++] = '0'; buf[n++] = 'x'; }
        else v = va_arg(a, unsigned);
        char d[24]; int k = 0;
        do { d[k++] = "0123456789abcdef"[v % base]; v /= base; } while (v);
        if (neg) buf[n++] = '-';
        while (k) buf[n++] = d[--k];
    }
    va_end(a);
    buf[n] = 0;
    OutputDebugStringA(buf);
}

typedef struct { volatile long v; } Lock;
static void lock(Lock* l) { while (__atomic_exchange_n(&l->v, 1, __ATOMIC_ACQUIRE)) __builtin_ia32_pause(); }
static void unlock(Lock* l) { __atomic_store_n(&l->v, 0, __ATOMIC_RELEASE); }

// ------------------------------------------------------------------------------------------- FFX API
typedef struct Header { uint64_t type; struct Header* next; } Header;
typedef struct { void* resource; uint32_t description[8]; uint32_t state; } Resource;   // FfxApiResource
typedef struct { Header header; VkDevice device; VkPhysicalDevice physical; PFN_vkGetDeviceProcAddr gdpa; } BackendVk;
typedef struct {
    Header header;
    VkCommandBuffer cmd;
    Resource present_color;
    Resource outputs[4];
    uint32_t count;
} DispatchFg;   // ffxDispatchDescFrameGeneration, as far as the shim reads it
_Static_assert(sizeof(Resource) == 0x30, "FfxApiResource");
_Static_assert(__builtin_offsetof(DispatchFg, outputs) == 72 && __builtin_offsetof(DispatchFg, count) == 264, "dispatch");

#define BACKEND_VK 0x01000003ull
#define DISPATCH_FG 0x00020003ull
#define ERROR_RUNTIME 1u

typedef uint32_t (*PfnCreate)(void**, Header*, const void*);
typedef uint32_t (*PfnDestroy)(void**, const void*);
typedef uint32_t (*PfnCall)(void**, Header*);
static PfnCreate r_create;
static PfnDestroy r_destroy;
static PfnCall r_configure, r_query, r_dispatch;

// ------------------------------------------------------------------------------------------- Vulkan hooks
static VkDevice g_dev;
static PFN_vkGetDeviceProcAddr o_gdpa;
static PFN_vkCreateShaderModule o_CSM;
static PFN_vkCreateComputePipelines o_CCP;
static PFN_vkCmdBindPipeline o_Bind;
static PFN_vkCmdDispatch o_Disp;
static PFN_vkCmdPipelineBarrier o_Barrier;
static PFN_vkCmdCopyImage o_Copy;
static PFN_vkDestroyShaderModule o_DSM;
static PFN_vkDestroyPipeline o_DP;
static PFN_vkCmdBindDescriptorSets o_Sets;
static PFN_vkCmdClearColorImage o_Clear;

static int built(int lean, int q)
{
    for (unsigned i = 0; i < sizeof(PASS190_VARIANTS) / sizeof(PASS190_VARIANTS[0]); i++)
        if ((lean < 0 || PASS190_VARIANTS[i].lean == lean) && (q < 0 || PASS190_VARIANTS[i].decisive == q))
            return 1;
    return 0;
}
static volatile int g_lean = 1, g_decisive = 1;

#define VARIANTS (sizeof(PASS190_VARIANTS) / sizeof(PASS190_VARIANTS[0]))
#define SLOTS 32
static Lock g_mx;
static struct { VkShaderModule module; int model; } g_modules[SLOTS];
typedef struct {
    VkPipeline amd;
    int model;
    VkComputePipelineCreateInfo info;   // AMD's, with stage.module replaced per variant
    char name[64];
    VkSpecializationInfo spec;
    VkSpecializationMapEntry entries[16];
    uint8_t data[256];
    VkPipeline variant[VARIANTS];
    uint8_t failed[VARIANTS];
} Pass190;
static Pass190 g_pass190[SLOTS];

static uint64_t fnv(const void* p, size_t n)
{
    const uint8_t* b = p; uint64_t h = 0xcbf29ce484222325ull;
    while (n--) h = (h ^ *b++) * 0x100000001b3ull;
    return h;
}

static VkResult VKAPI_CALL h_CSM(VkDevice d, const VkShaderModuleCreateInfo* ci, const VkAllocationCallbacks* a, VkShaderModule* m)
{
    VkResult r = o_CSM(d, ci, a, m);
    if (r != VK_SUCCESS || !ci)
        return r;
    lock(&g_mx);
    for (int i = 0; i < SLOTS; i++)
        if (g_modules[i].module == *m) g_modules[i].module = VK_NULL_HANDLE;
    unlock(&g_mx);
    for (int model = 0; model < MODELS; model++) {
        if (ci->codeSize != PASS190_SIZE[model] || fnv(ci->pCode, ci->codeSize) != PASS190_FNV[model])
            continue;
        lock(&g_mx);
        for (int i = 0; i < SLOTS; i++)
            if (!g_modules[i].module) { g_modules[i].module = *m; g_modules[i].model = model; break; }
        unlock(&g_mx);
    }
    return r;
}

static void VKAPI_CALL h_DSM(VkDevice d, VkShaderModule m, const VkAllocationCallbacks* a)
{
    lock(&g_mx);
    for (int i = 0; i < SLOTS; i++)
        if (m && g_modules[i].module == m) g_modules[i].module = VK_NULL_HANDLE;
    unlock(&g_mx);
    o_DSM(d, m, a);
}

static void VKAPI_CALL h_DP(VkDevice d, VkPipeline p, const VkAllocationCallbacks* a)
{
    VkPipeline variants[VARIANTS];
    unsigned n = 0;
    lock(&g_mx);
    for (int i = 0; i < SLOTS; i++) {
        if (!p || g_pass190[i].amd != p)
            continue;
        for (unsigned v = 0; v < VARIANTS; v++)
            if (g_pass190[i].variant[v] && n < VARIANTS) variants[n++] = g_pass190[i].variant[v];
        g_pass190[i].amd = VK_NULL_HANDLE;
        break;
    }
    unlock(&g_mx);
    while (n)
        o_DP(d, variants[--n], 0);
    o_DP(d, p, a);
}

static VkResult VKAPI_CALL h_CCP(VkDevice d, VkPipelineCache c, uint32_t n, const VkComputePipelineCreateInfo* ci,
                                 const VkAllocationCallbacks* a, VkPipeline* out)
{
    VkResult r = o_CCP(d, c, n, ci, a, out);
    if (r != VK_SUCCESS)
        return r;
    for (uint32_t k = 0; k < n; k++) {
        int model = -1;
        lock(&g_mx);
        for (int i = 0; i < SLOTS; i++)
            if (g_modules[i].module && g_modules[i].module == ci[k].stage.module) model = g_modules[i].model;
        Pass190* p = 0;
        if (model >= 0)
            for (int i = 0; i < SLOTS; i++)
                if (!g_pass190[i].amd) { p = &g_pass190[i]; break; }
        if (p) {
            memset(p, 0, sizeof(*p));
            p->model = model;
            p->info = ci[k];
            p->info.pNext = 0;
            p->info.flags &= ~VK_PIPELINE_CREATE_DERIVATIVE_BIT;
            p->info.basePipelineHandle = VK_NULL_HANDLE;
            p->info.basePipelineIndex = -1;
            p->info.stage.pNext = 0;
            const char* s = ci[k].stage.pName; int j = 0;
            while (s && s[j] && j < 63) p->name[j] = s[j], j++;
            p->info.stage.pName = p->name;
            const VkSpecializationInfo* sp = ci[k].stage.pSpecializationInfo;
            if (sp && sp->mapEntryCount <= 16 && sp->dataSize <= sizeof(p->data)) {
                p->spec = *sp;
                memcpy(p->entries, sp->pMapEntries, sp->mapEntryCount * sizeof(*sp->pMapEntries));
                memcpy(p->data, sp->pData, sp->dataSize);
                p->spec.pMapEntries = p->entries;
                p->spec.pData = p->data;
                p->info.stage.pSpecializationInfo = &p->spec;
            } else if (sp) {
                p->info.stage.pSpecializationInfo = 0;
                model = -2;
            }
            if (model >= 0)
                p->amd = out[k];
        }
        unlock(&g_mx);
        if (model == MODEL_INPAINT)
            mfg_log("[ffx-mfg-vk] FSR 3 frame interpolation: its passes at any time, lean %d\n", g_lean);
        else if (model >= 0 && model < MODEL_FI)
            mfg_log("[ffx-mfg-vk] pass190 (%s) pipeline %p: variants made on use, lean %d, decisive %d\n",
                 model ? "8k" : "4k", (void*)out[k], g_lean, g_decisive);
        else if (model == -2)
            mfg_log("[ffx-mfg-vk] pass190 has specialization data past the shim's room: no extra frames\n");
    }
    return r;
}

// The current request: set by ffxDispatch on this thread while the provider records.
static struct {
    DWORD thread;
    uint32_t n;
    uint32_t num[4], den;
    Resource outputs[4];
    int done;
    VkPipeline pipe;
    VkCommandBuffer cmd;
    int taping;
    int model;
} g_req;

enum { TAPE_BIND, TAPE_SETS, TAPE_DISPATCH, TAPE_CLEAR, TAPE_BARRIER };
#define TAPE_OPS 96
#define TAPE_IMAGES 256
typedef struct {
    int kind;
    union {
        struct { VkPipeline amd; Pass190* pass; } bind;
        struct { VkPipelineLayout layout; uint32_t first, count; VkDescriptorSet sets[4]; } sets;
        uint32_t groups[3];
        struct { VkImage image; VkImageLayout layout; VkClearColorValue value; VkImageSubresourceRange range; } clear;
        struct { VkPipelineStageFlags from, to; VkDependencyFlags flags; VkMemoryBarrier memory; uint32_t memories, images, first, buffers; VkBufferMemoryBarrier buffer[2]; } barrier;
    };
} TapeOp;
static struct { TapeOp op[TAPE_OPS]; uint32_t ops; VkImageMemoryBarrier image[TAPE_IMAGES]; uint32_t images; int full; } g_tape;

static int taping(VkCommandBuffer cb)
{
    return g_req.thread && g_req.taping && g_req.cmd == cb && g_req.thread == GetCurrentThreadId();
}

static TapeOp* tape(int kind)
{
    if (g_tape.ops == TAPE_OPS) {
        g_tape.full = 1;
        return 0;
    }
    TapeOp* op = &g_tape.op[g_tape.ops++];
    op->kind = kind;
    return op;
}

static VkPipeline variant_for(Pass190* p, uint32_t num, uint32_t den);

static void VKAPI_CALL h_Bind(VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipeline p)
{
    if (g_req.thread && g_req.thread == GetCurrentThreadId() && bp == VK_PIPELINE_BIND_POINT_COMPUTE)
    {
        g_req.pipe = p, g_req.cmd = cb, g_req.model = -1;
        Pass190* pass = 0;
        lock(&g_mx);
        for (int i = 0; i < SLOTS; i++)
            if (g_pass190[i].amd && g_pass190[i].amd == p) pass = &g_pass190[i];
        unlock(&g_mx);
        if (pass)
            g_req.model = pass->model;
        if (g_req.taping) {
            TapeOp* op = tape(TAPE_BIND);
            if (op)
                op->bind.amd = p, op->bind.pass = pass;
        }
        VkPipeline v = pass && pass->model >= MODEL_FI ? variant_for(pass, g_req.num[g_req.n - 1], g_req.den) : VK_NULL_HANDLE;
        if (v)
            p = v;
    }
    o_Bind(cb, bp, p);
}

static void VKAPI_CALL h_Sets(VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipelineLayout layout, uint32_t first, uint32_t n,
                              const VkDescriptorSet* sets, uint32_t dynamic, const uint32_t* offsets)
{
    TapeOp* op;
    if (taping(cb) && (op = tape(TAPE_SETS))) {
        if (n > 4 || dynamic) g_tape.full = 1;
        op->sets.layout = layout, op->sets.first = first, op->sets.count = n;
        for (uint32_t i = 0; i < n && i < 4; i++) op->sets.sets[i] = sets[i];
    }
    o_Sets(cb, bp, layout, first, n, sets, dynamic, offsets);
}

static void VKAPI_CALL h_Clear(VkCommandBuffer cb, VkImage image, VkImageLayout layout, const VkClearColorValue* value, uint32_t n,
                               const VkImageSubresourceRange* ranges)
{
    TapeOp* op;
    if (taping(cb) && (op = tape(TAPE_CLEAR))) {
        if (n != 1) g_tape.full = 1;
        op->clear.image = image, op->clear.layout = layout, op->clear.value = *value, op->clear.range = ranges[0];
    }
    o_Clear(cb, image, layout, value, n, ranges);
}

static void VKAPI_CALL h_Barrier(VkCommandBuffer cb, VkPipelineStageFlags from, VkPipelineStageFlags to, VkDependencyFlags flags,
                                 uint32_t mn, const VkMemoryBarrier* m, uint32_t bn, const VkBufferMemoryBarrier* b, uint32_t in,
                                 const VkImageMemoryBarrier* im)
{
    TapeOp* op;
    if (taping(cb) && (op = tape(TAPE_BARRIER))) {
        if (mn > 1 || bn > 2 || g_tape.images + in > TAPE_IMAGES)
            g_tape.full = 1;
        else {
            op->barrier.from = from, op->barrier.to = to, op->barrier.flags = flags;
            op->barrier.memories = mn, op->barrier.buffers = bn, op->barrier.images = in, op->barrier.first = g_tape.images;
            if (mn) op->barrier.memory = *m;
            for (uint32_t i = 0; i < bn; i++) op->barrier.buffer[i] = b[i];
            for (uint32_t i = 0; i < in; i++) g_tape.image[g_tape.images++] = im[i];
        }
    }
    o_Barrier(cb, from, to, flags, mn, m, bn, b, in, im);
}

// The layout AMD's Vulkan backend gives an image in a FidelityFX resource state (PengVIn's layout_of).
static VkImageLayout layout_of(uint32_t s)
{
    switch (s) {
    case 16: return VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    case 32: return VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    case 128: return VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    case 256: return VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    default: return (s && (s & 12) == s) ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL;
    }
}

#define ALL_STAGES (VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT)
#define ALL_ACCESS (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT)

// A full compute/transfer barrier, moving up to two images between layouts.
static void barrier(VkCommandBuffer cb, VkImage a, VkImageLayout a0, VkImageLayout a1, VkImage b, VkImageLayout b0, VkImageLayout b1)
{
    VkMemoryBarrier m = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, 0, ALL_ACCESS, ALL_ACCESS};
    VkImageMemoryBarrier im[2];
    uint32_t n = 0;
    VkImage img[2] = {a, b};
    VkImageLayout from[2] = {a0, b0}, to[2] = {a1, b1};
    for (int i = 0; i < 2; i++) {
        if (!img[i] || from[i] == to[i])
            continue;
        VkImageMemoryBarrier x = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, 0, ALL_ACCESS, ALL_ACCESS, from[i], to[i],
                                  VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img[i],
                                  {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        im[n++] = x;
    }
    o_Barrier(cb, ALL_STAGES | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, ALL_STAGES | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &m, 0, 0, n, im);
}

// outputs[0] (src0, just written) -> outputs[k] (in its caller-declared state)
static void copy_out(VkCommandBuffer cb, VkImageLayout src0, int k)
{
    VkImage src = (VkImage)g_req.outputs[0].resource, dst = (VkImage)g_req.outputs[k].resource;
    VkImageLayout d0 = layout_of(g_req.outputs[k].state);
    barrier(cb, src, src0, VK_IMAGE_LAYOUT_GENERAL, dst, d0, VK_IMAGE_LAYOUT_GENERAL);
    uint32_t w = g_req.outputs[0].description[2] < g_req.outputs[k].description[2] ? g_req.outputs[0].description[2] : g_req.outputs[k].description[2];
    uint32_t h = g_req.outputs[0].description[3] < g_req.outputs[k].description[3] ? g_req.outputs[0].description[3] : g_req.outputs[k].description[3];
    VkImageCopy r = {{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {w, h, 1}};
    o_Copy(cb, src, VK_IMAGE_LAYOUT_GENERAL, dst, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
    barrier(cb, src, VK_IMAGE_LAYOUT_GENERAL, src0, dst, VK_IMAGE_LAYOUT_GENERAL, d0);
}

// The variant at time num/den for the current lean and decisive, made now on first use; null when there
// is none (t = 1/2 at decisive 1: AMD's own frame) or it failed.
static VkPipeline variant_for(Pass190* p, uint32_t num, uint32_t den)
{
    const int lean = g_lean, q = g_decisive;
    for (unsigned i = 0; i < VARIANTS; i++) {
        const Pass190Variant* v = &PASS190_VARIANTS[i];
        if (v->model != p->model || (v->decisive != q && v->decisive != 0) || (v->lean != lean && v->lean != 0) || (uint32_t)v->num * den != num * (uint32_t)v->den)
            continue;
        if (!p->variant[i] && !p->failed[i]) {
            VkShaderModuleCreateInfo sm = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, 0, 0, v->size, v->code};
            VkShaderModule m = VK_NULL_HANDLE;
            VkComputePipelineCreateInfo ci = p->info;
            p->failed[i] = 1;
            if (o_CSM(g_dev, &sm, 0, &m) == VK_SUCCESS) {
                ci.stage.module = m;
                p->failed[i] = o_CCP(g_dev, VK_NULL_HANDLE, 1, &ci, 0, &p->variant[i]) != VK_SUCCESS;
                o_DSM(g_dev, m, 0);
            }
            if (p->failed[i])
                mfg_log("[ffx-mfg-vk] variant t=%d/%d lean %d decisive %d: FAILED\n", v->num, v->den, v->lean, v->decisive);
        }
        return p->variant[i];
    }
    return VK_NULL_HANDLE;
}

static void replay(VkCommandBuffer cb, uint32_t num, uint32_t den)
{
    VkImageMemoryBarrier back[32];
    uint32_t n = 0;
    for (uint32_t i = 0; i < g_tape.images; i++) {
        const VkImageMemoryBarrier* first = &g_tape.image[i];
        uint32_t seen = 0;
        while (seen < i && g_tape.image[seen].image != first->image) seen++;
        if (seen < i || n == 32)
            continue;
        VkImageLayout last = first->newLayout;
        for (uint32_t j = i; j < g_tape.images; j++)
            if (g_tape.image[j].image == first->image) last = g_tape.image[j].newLayout;
        if (last == first->oldLayout || first->oldLayout == VK_IMAGE_LAYOUT_UNDEFINED)
            continue;
        VkImageMemoryBarrier b = *first;
        b.oldLayout = last, b.newLayout = first->oldLayout, b.srcAccessMask = b.dstAccessMask = ALL_ACCESS;
        b.subresourceRange.baseMipLevel = b.subresourceRange.baseArrayLayer = 0;
        b.subresourceRange.levelCount = b.subresourceRange.layerCount = VK_REMAINING_MIP_LEVELS;
        back[n++] = b;
    }
    VkMemoryBarrier m = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, 0, ALL_ACCESS, ALL_ACCESS};
    o_Barrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &m, 0, 0, n, back);
    for (uint32_t i = 0; i < g_tape.ops; i++) {
        const TapeOp* op = &g_tape.op[i];
        VkPipeline v;
        switch (op->kind) {
        case TAPE_BIND:
            v = op->bind.pass ? variant_for(op->bind.pass, num, den) : VK_NULL_HANDLE;
            o_Bind(cb, VK_PIPELINE_BIND_POINT_COMPUTE, v ? v : op->bind.amd);
            break;
        case TAPE_SETS:
            o_Sets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, op->sets.layout, op->sets.first, op->sets.count, op->sets.sets, 0, 0);
            break;
        case TAPE_DISPATCH:
            o_Disp(cb, op->groups[0], op->groups[1], op->groups[2]);
            break;
        case TAPE_CLEAR:
            o_Clear(cb, op->clear.image, op->clear.layout, &op->clear.value, 1, &op->clear.range);
            break;
        default:
            o_Barrier(cb, op->barrier.from, op->barrier.to, op->barrier.flags, op->barrier.memories, &op->barrier.memory,
                      op->barrier.buffers, op->barrier.buffer, op->barrier.images, &g_tape.image[op->barrier.first]);
        }
    }
}

static void VKAPI_CALL h_Disp(VkCommandBuffer cb, uint32_t x, uint32_t y, uint32_t z)
{
    if (g_req.thread && g_req.thread == GetCurrentThreadId() && !g_req.done && g_req.cmd == cb && g_req.model >= MODEL_FI) {
        if (g_req.model != MODEL_FLOW && g_req.model != MODEL_PYRAMID && g_req.model != MODEL_INPAINT) {
            TapeOp* op = g_req.taping ? tape(TAPE_DISPATCH) : 0;
            if (op) op->groups[0] = x, op->groups[1] = y, op->groups[2] = z;
            o_Disp(cb, x, y, z);
        }
        if (g_req.model == MODEL_SETUP) {
            g_req.taping = 1;
            g_tape.ops = g_tape.images = 0, g_tape.full = 0;
        } else if (g_req.model == MODEL_INPAINT && g_req.taping) {
            g_req.taping = 0;
            g_req.done = g_tape.full ? -1 : 1;
            for (int k = (int)g_req.n - 1; k > 0 && !g_tape.full; k--) {
                copy_out(cb, VK_IMAGE_LAYOUT_GENERAL, k);
                replay(cb, g_req.num[k - 1], g_req.den);
            }
        }
        return;
    }
    if (taping(cb)) {
        TapeOp* op = tape(TAPE_DISPATCH);
        if (op) op->groups[0] = x, op->groups[1] = y, op->groups[2] = z;
    }
    Pass190* p = 0;
    if (g_req.thread && g_req.thread == GetCurrentThreadId() && !g_req.done && g_req.cmd == cb && g_req.pipe) {
        lock(&g_mx);
        for (int i = 0; i < SLOTS; i++)
            if (g_pass190[i].amd && g_pass190[i].amd == g_req.pipe) p = &g_pass190[i];
        unlock(&g_mx);
    }
    if (!p) {
        o_Disp(cb, x, y, z);
        return;
    }
    const uint32_t n = g_req.n;
    VkPipeline v[4] = {0};
    for (uint32_t k = 0; k < n; k++) {
        v[k] = variant_for(p, g_req.num[k], g_req.den);
        if (!v[k] && g_req.num[k] * 2 == g_req.den)
            v[k] = p->amd;
        if (!v[k]) {
            o_Disp(cb, x, y, z);
            g_req.done = -1;
            return;
        }
    }
    for (int k = (int)n - 1; k >= 0; k--) {
        barrier(cb, 0, 0, 0, 0, 0, 0);
        o_Bind(cb, VK_PIPELINE_BIND_POINT_COMPUTE, v[k]);
        o_Disp(cb, x, y, z);
        if (k)
            copy_out(cb, VK_IMAGE_LAYOUT_GENERAL, k);
    }
    o_Bind(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->amd);
    g_req.done = 1;
}

static PFN_vkVoidFunction VKAPI_CALL h_gdpa(VkDevice d, const char* name)
{
    PFN_vkVoidFunction f = o_gdpa(d, name);
    if (!f || !name)
        return f;
    if (streq(name, "vkCreateShaderModule")) return o_CSM = (PFN_vkCreateShaderModule)f, (PFN_vkVoidFunction)h_CSM;
    if (streq(name, "vkCreateComputePipelines")) return o_CCP = (PFN_vkCreateComputePipelines)f, (PFN_vkVoidFunction)h_CCP;
    if (streq(name, "vkDestroyShaderModule")) return o_DSM = (PFN_vkDestroyShaderModule)f, (PFN_vkVoidFunction)h_DSM;
    if (streq(name, "vkDestroyPipeline")) return o_DP = (PFN_vkDestroyPipeline)f, (PFN_vkVoidFunction)h_DP;
    if (streq(name, "vkCmdBindPipeline")) return o_Bind = (PFN_vkCmdBindPipeline)f, (PFN_vkVoidFunction)h_Bind;
    if (streq(name, "vkCmdBindDescriptorSets")) return o_Sets = (PFN_vkCmdBindDescriptorSets)f, (PFN_vkVoidFunction)h_Sets;
    if (streq(name, "vkCmdClearColorImage")) return o_Clear = (PFN_vkCmdClearColorImage)f, (PFN_vkVoidFunction)h_Clear;
    if (streq(name, "vkCmdPipelineBarrier")) return o_Barrier = (PFN_vkCmdPipelineBarrier)f, (PFN_vkVoidFunction)h_Barrier;
    if (streq(name, "vkCmdDispatch")) return o_Disp = (PFN_vkCmdDispatch)f, (PFN_vkVoidFunction)h_Disp;
    return f;
}

static int hooks_ready(void)
{
    return o_CSM && o_CCP && o_Bind && o_Disp && o_Barrier && o_Copy && o_DSM && o_DP && o_Sets && o_Clear;
}

// ------------------------------------------------------------------------------------------- exports
EXPORT uint32_t ffxCreateContext(void** ctx, Header* desc, const void* mem)
{
    if (!r_create)
        return ERROR_RUNTIME;
    for (Header* h = desc; h; h = h->next) {
        if (h->type != BACKEND_VK)
            continue;
        BackendVk* be = (BackendVk*)h;
        if (be->gdpa && be->gdpa != h_gdpa && be->device) {
            g_dev = be->device;
            o_gdpa = be->gdpa;
            o_Barrier = (PFN_vkCmdPipelineBarrier)o_gdpa(g_dev, "vkCmdPipelineBarrier");
            o_Copy = (PFN_vkCmdCopyImage)o_gdpa(g_dev, "vkCmdCopyImage");
            o_DSM = (PFN_vkDestroyShaderModule)o_gdpa(g_dev, "vkDestroyShaderModule");
            o_DP = (PFN_vkDestroyPipeline)o_gdpa(g_dev, "vkDestroyPipeline");
            be->gdpa = h_gdpa;
        }
    }
    uint32_t rc = r_create(ctx, desc, mem);
    static int said;
    if (rc == 0 && g_dev && !said++)
        mfg_log("[ffx-mfg-vk] context made; device functions wrapped: %s\n", hooks_ready() ? "all" : "NOT ALL (no extra frames)");
    return rc;
}

EXPORT uint32_t ffxDestroyContext(void** ctx, const void* mem) { return r_destroy ? r_destroy(ctx, mem) : ERROR_RUNTIME; }
EXPORT uint32_t ffxConfigure(void** ctx, Header* desc) { return r_configure ? r_configure(ctx, desc) : ERROR_RUNTIME; }
EXPORT uint32_t ffxQuery(void** ctx, Header* desc) { return r_query ? r_query(ctx, desc) : ERROR_RUNTIME; }

EXPORT uint32_t ffxDispatch(void** ctx, Header* desc)
{
    if (!r_dispatch)
        return ERROR_RUNTIME;
    if (!desc || desc->type != DISPATCH_FG)
        return r_dispatch(ctx, desc);
    DispatchFg* fg = (DispatchFg*)desc;
    if (fg->count <= 1)
        return r_dispatch(ctx, desc);
    if (fg->count > 4 || !fg->cmd || !hooks_ready())
        return ERROR_RUNTIME;
    const uint32_t n = fg->count;
    memset(&g_req, 0, sizeof(g_req));
    g_req.n = n;
    g_req.den = n + 1;
    for (uint32_t k = 0; k < n && k < 4; k++)
        g_req.num[k] = k + 1;
    memcpy(g_req.outputs, fg->outputs, sizeof(g_req.outputs));
    g_req.thread = GetCurrentThreadId();
    fg->count = 1;
    uint32_t rc = r_dispatch(ctx, desc);
    fg->count = n;
    int done = g_req.done;
    g_req.thread = 0;
    if (rc == 0 && done < 0)
        return ERROR_RUNTIME;
    if (rc == 0 && !done && n > 1) {
        // not the ML provider (or it skipped generation): duplicate the one frame it made
        static int warned;
        if (!warned++)
            mfg_log("[ffx-mfg-vk] provider ran no pass the shim knows (or skipped generation); duplicating its frame\n");
        VkImageLayout s0 = layout_of(fg->outputs[0].state);
        for (uint32_t k = 1; k < n; k++)
            copy_out(fg->cmd, s0, (int)k);
    }
    return rc;
}

// The host hands over AMD's real DLL, loaded beside this one as amd_fidelityfx_framegeneration_vk_ml.dll.
EXPORT void ffxMfgBind(PfnCreate c, PfnDestroy d, PfnCall configure, PfnCall query, PfnCall dispatch)
{
    r_create = c, r_destroy = d, r_configure = configure, r_query = query, r_dispatch = dispatch;
    mfg_log("[ffx-mfg-vk] bound to AMD's DLL: up to 4 generated frames, lean %d, decisive %d\n", g_lean, g_decisive);
}
// Capability probe for callers: frames one ffxDispatch can generate.
EXPORT uint32_t ffxMfgMaxGeneratedFrames(void) { return 4; }
// Live change of the decisive power (a built value); the next dispatch uses it.
EXPORT void ffxMfgSetDecisive(uint32_t q)
{
    if (q <= 16 && built(-1, (int)q))
        g_decisive = (int)q;
}
// Live change of the lean power (a built value); the next dispatch uses it.
EXPORT void ffxMfgSetLean(uint32_t lean)
{
    if (lean <= 64 && built((int)lean, -1))
        g_lean = (int)lean;
}
