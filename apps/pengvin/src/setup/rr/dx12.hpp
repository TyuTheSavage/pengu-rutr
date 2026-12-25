#pragma once
#include "nearest.hpp"
#include "resources.hpp"
#include "steps.hpp"
#include <cstdio>
#include <optional>

#define WIN __attribute__((ms_abi))

namespace rr {
using Method = void(WIN *)();
constexpr u32 unsupported = 0x80004002;
constexpr u32 failed = 0x80004005;

struct Methods {
    std::array<Method, 44> slots;

    template <class F> void set(size_t slot, F function) { slots[slot] = reinterpret_cast<Method>(+function); }
    Methods() {
        slots.fill(reinterpret_cast<Method>(+[] WIN() { return unsupported; }));
        set(0, [] WIN(void *, const void *, void **out) {
            *out = nullptr;
            return unsupported;
        });
        set(1, [] WIN(void *) { return 1u; });
        slots[2] = slots[1];
        set(6, [] WIN(void *, const uint16_t *) { return 0u; });
    }
};

struct Guid {
    u32 a;
    uint16_t b, c;
    uint8_t d[8];
    bool operator==(const Guid &) const = default;
};
struct Matrix {
    u64 m, n, k;
    u32 a, b, c, d;
    u64 flags;
};

inline u32 WIN amdInterface(void *, const Guid *iid, const Methods ***out) {
    constexpr Guid factory{0x014937ec, 0x9288, 0x446f, {0xa9, 0xac, 0xd7, 0x5a, 0x8e, 0x3a, 0x98, 0x4f}};
    static const Methods queries = [] {
        Methods m;
        m.set(3, [] WIN(void *, void *, const Guid *id, const Methods ***result) {
            constexpr Guid matrix{0xf714e11a, 0xb54e, 0x4e0f, {0xab, 0xc5, 0xdf, 0x58, 0xb1, 0x81, 0x33, 0xd1}};
            constexpr Guid intrinsics{0xba019d53, 0xccab, 0x4cbd, {0xb5, 0x6a, 0x72, 0x30, 0xed, 0x43, 0x30, 0xad}};
            static const Methods api = [] {
                Methods ops;
                ops.set(4, [] WIN(void *, u32 op) { return op == 31 || op == 32 ? 0u : unsupported; });
                ops.set(5, [] WIN(void *) { return 0u; });
                ops.set(16, [] WIN(void *, u64 *count, Matrix *shapes) {
                    if (*count && shapes) shapes[0] = {16, 16, 16, 11, 11, 1, 1, 0};
                    *count = 1;
                    return 0u;
                });
                return ops;
            }();
            static const Methods *object = &api;
            *result = *id == matrix || *id == intrinsics ? &object : nullptr;
            return *result ? 0u : unsupported;
        });
        return m;
    }();
    static const Methods *object = &queries;
    *out = *iid == factory ? &object : nullptr;
    return *out ? 0u : unsupported;
}

inline u32 WIN factory(u32, const Guid *, const Methods ***out) {
    static const Methods methods;
    static const Methods *object = &methods;
    *out = &object;
    return 0;
}

struct Range {
    u32 type, count, base, space, offset;
};
struct Parameter {
    u32 type;
    alignas(8) u32 count;
    const Range *ranges;
    u32 visibility;
};
static_assert(sizeof(Parameter) == 32);
struct StaticSampler {
    u32 filter, addressU;
};
struct RootDesc {
    u32 count;
    const Parameter *parameters;
    u32 samplers;
    const StaticSampler *sampler;
};
struct Root {
    const Methods *methods;
    u32 tables;
    u32 counts[2];
};
struct Blob {
    const Methods *methods;
    Root root;
};

inline u32 WIN serialize(const RootDesc *desc, u32, Blob **out, void **error) {
    if (error) *error = nullptr;
    if (!out) return failed;
    static const Methods methods = [] {
        Methods m;
        m.set(2, [] WIN(Blob *b) {
            delete b;
            return 0u;
        });
        m.set(3, [] WIN(Blob *b) { return &b->root; });
        m.set(4, [] WIN(Blob *) { return sizeof(Root); });
        return m;
    }();
    *out = nullptr;
    Root root{};
    if (!desc || !desc->count || !desc->parameters || desc->samplers > 1) return failed;
    if (desc->samplers && (!desc->sampler || desc->sampler->filter != 21 || desc->sampler->addressU != 4))
        return failed;
    for (u32 i = 0; i < desc->count; ++i) {
        auto &param = desc->parameters[i];
        if (param.type == 0) {
            if (i != root.tables || i > 1 || param.count != 1 || !param.ranges) return failed;
            auto &r = *param.ranges;
            if (r.type != 1 - i || r.base || r.space) return failed;
            root.counts[i] = r.count;
            ++root.tables;
        } else if (param.type != 2 && param.type != 4)
            return failed;
    }
    *out = new (std::nothrow) Blob{&methods, root};
    return *out ? 0u : failed;
}

struct HeapDesc {
    u32 type, count, flags, mask;
};
struct Heap {
    const Methods *methods;
    HeapDesc desc;
    std::vector<Resource *> slots;
};
struct Allocation {
    u64 size, alignment;
};
struct Footprint {
    u64 offset;
    u32 format, width, height, depth, pitch;
};
struct Location {
    Resource *resource;
    u32 type;
    Footprint footprint;
};
struct State {
    const Methods *methods;
    Pipeline pipeline;
    Network network;
    const Layer *layer{};
    const Step *step{};
    std::vector<u32> code;
    u32 wave{};
    State(const Methods *m, VkDevice d) : methods(m), pipeline(d) {}

    void finish(const std::array<Resource *, 32> &resources) {
        u32 halves = 0;
        for (u32 i = 0; i < pipeline.bindings.size(); ++i) {
            const auto &b = pipeline.bindings[i];
            if (b.type != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) continue;
            const bool half = isHalf(resources[b.first]->desc.format);
            for (u32 at = b.first; at < b.first + b.count; ++at)
                if (isHalf(resources[at]->desc.format) != half) throw std::runtime_error("Mixed denoiser formats");
            halves |= u32(half) << i;
        }
        const auto rounded = Nearest::round(code, halves);
        pipeline.init(rounded.data(), rounded.size() * sizeof(u32), wave);
        code.clear();
    }
};
struct ComputeDesc {
    Root *root;
    const void *code;
    size_t size;
};

struct List {
    const Methods *methods;
    Device *device;
    Commands commands;
    State *state{};
    Pipeline *pass{};
    const Network *network{};
    const Layer *layer{};
    std::optional<Dispatch> held;
    Root *root{};
    Resource **tables[2]{};
    u64 constants[2]{};
};

struct Error {
    char text[256]{};
    bool empty() const noexcept { return !text[0]; }
    void operator=(const char *message) noexcept {
        if (empty()) std::snprintf(text, sizeof(text), "%s", message);
    }
};

struct Pool {
    using Digest = std::array<u64, 2>;

    std::deque<Resource> resources;
    std::deque<State> states;
    std::vector<std::pair<Digest, State *>> programs;
    bool ready{};

    State *find(const Digest &digest) {
        for (auto &[known, state] : programs)
            if (known == digest) return state;
        return nullptr;
    }
};

struct Device {
    const Methods *methods;
    VkDevice vk;
    bool matrices;
    VkPhysicalDeviceMemoryProperties memory;
    PFN_vkCmdPushDescriptorSetKHR push;
    VkSampler sampler{};
    std::deque<Heap> heaps;
    std::deque<Root> roots;
    std::shared_ptr<Pool> pool;
    bool sparse;
    static constexpr u64 mapBytes = 4 << 20;
    Resource *mask{}, *maps{};
    std::deque<Resource> resources;
    List list;
    Error error;
    size_t initialized{};
    std::vector<VkImageMemoryBarrier> transitions;

    Device(VkPhysicalDevice gpu, VkDevice vk, bool matrices, bool sparse, std::shared_ptr<Pool> pool);
    ~Device() { vkDestroySampler(vk, sampler, nullptr); }
    template <class F> u32 create(F body) noexcept {
        try {
            body();
            return 0;
        } catch (const std::exception &e) {
            error = e.what();
        } catch (...) {
            error = "Denoiser operation failed";
        }
        return failed;
    }
    bool contains(Resource **table, u32 count) const noexcept {
        if (!table || !count) return false;
        for (const auto &heap : heaps) {
            auto bytes = Address(table) - Address(heap.slots.data());
            auto offset = bytes / sizeof(Resource *);
            if (!(bytes % sizeof(Resource *)) && offset < heap.slots.size() && count <= heap.slots.size() - offset)
                return true;
        }
        return false;
    }
    Resource *allocate(ResourceDesc desc, bool upload = false);
    Resource &lend(ResourceDesc desc);
    Resource *share(ResourceDesc desc, size_t index);
    void planTransitions();
    void prepare(VkCommandBuffer cmd);
};

static_assert(offsetof(Device, methods) == 0);
static_assert(offsetof(List, methods) == 0);
static_assert(offsetof(Resource, methods) == 0);
static_assert(sizeof(Methods) == 44 * sizeof(Method));

inline const Methods *resourceMethods() {
    static const Methods ops = [] {
        Methods m;
        m.set(7, [] WIN(Resource *r, const Guid *, Device **out) {
            *out = r->owner;
            return 0u;
        });
        m.set(8, [] WIN(Resource *r, u32, void *, void **out) {
            *out = r->upload.data();
            return *out ? 0u : failed;
        });
        m.set(9, [] WIN(Resource *, u32, void *) {});
        m.set(10, [] WIN(Resource *r, ResourceDesc *out) {
            *out = r->desc;
            return out;
        });
        m.set(11, [] WIN(Resource *r) { return Address(r->upload.data()); });
        return m;
    }();
    return &ops;
}

inline Resource *Device::allocate(ResourceDesc desc, bool upload) {
    auto &r = resources.emplace_back(resourceMethods(), this, vk, desc);
    r.allocate(memory, upload);
    // Where a filter does not run, its network reads what is left there. That of another filter smears its picture.
    if (sparse && desc.dimension == 1 && !upload && desc.width >= mapBytes) maps = &r;
    return &r;
}

inline Resource &Device::lend(ResourceDesc desc) {
    auto &r = pool->resources.emplace_back(resourceMethods(), nullptr, vk, desc);
    r.allocate(memory, false);
    return r;
}

inline Resource *Device::share(ResourceDesc desc, size_t index) {
    if (!sparse) return allocate(desc);
    return &resources.emplace_back(this, index < pool->resources.size() ? pool->resources[index] : lend(desc));
}

inline void Device::planTransitions() {
    transitions.clear();
    const auto prepare = [&](const Resource &r) {
        if (!r.image || r.borrowed) return;
        VkImageMemoryBarrier init{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        init.image = r.image;
        init.subresourceRange = Resource::color;
        init.srcQueueFamilyIndex = init.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        init.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        init.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        transitions.push_back(init);
    };
    for (; initialized < resources.size(); ++initialized) prepare(resources[initialized]);
    if (!pool->ready)
        for (const auto &r : pool->resources) prepare(r);
}

inline void Device::prepare(VkCommandBuffer cmd) {
    if (!transitions.empty())
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0,
                             nullptr, transitions.size(), transitions.data());
}

inline Methods deviceMethods() {
    static const Methods object;
    static const Methods heapMethods = [] {
        Methods m;
        m.set(8, [] WIN(Heap *h, HeapDesc *out) {
            *out = h->desc;
            return out;
        });
        m.set(9, [] WIN(Heap *h, Address *out) {
            *out = Address(h->slots.data());
            return out;
        });
        m.slots[10] = m.slots[9];
        return m;
    }();
    Methods m;
    m.set(0, [] WIN(Device *d, const Guid *id, Device **out) {
        *out = id->a == 0x189819f1 ? d : nullptr;
        return *out ? 0u : unsupported;
    });
    m.set(11, [] WIN(Device *d, const ComputeDesc *desc, const Guid *, State **out) {
        return d->create([&] {
            Pool::Digest digest{};
            if (desc->size >= 20) std::memcpy(digest.data(), static_cast<const char *>(desc->code) + 4, sizeof(digest));
            if (auto *known = d->pool->find(digest)) {
                *out = known;
                return;
            }
            State &state = d->pool->states.emplace_back(&object, d->vk);
            state.pipeline.gated = d->sparse;
            state.layer = layer(desc->code, desc->size);
            if (state.layer && (!d->matrices || matrix(*state.layer))) {
                state.network.init(state.pipeline, *state.layer, d->matrices);
                d->pool->programs.emplace_back(digest, &state);
                *out = &state;
                return;
            }
            if (d->sparse && (state.step = step(desc->code, desc->size))) {
                state.step->init(state.pipeline);
                d->pool->programs.emplace_back(digest, &state);
                *out = &state;
                return;
            }
            Translation translator;
            u32 wave{};
            auto spv = translator.compile(desc->code, desc->size, wave, d->matrices);
            state.pipeline.bindings = std::move(translator.bindings);
            if (Nearest::writes(spv)) {
                state.code = std::move(spv);
                state.wave = wave;
            } else {
                state.pipeline.init(spv.data(), spv.size() * sizeof(u32), wave);
            }
            d->pool->programs.emplace_back(digest, &state);
            *out = &state;
        });
    });
    m.set(13, [] WIN(Device *, u32 feature, u32 *data, u32 size) {
        if (feature || size != 60) return unsupported;
        std::memset(data, 0, size);
        data[14] = 2;
        return 0u;
    });
    m.set(14, [] WIN(Device *d, const HeapDesc *desc, const Guid *, Heap **out) {
        return d->create([&] {
            auto &heap = d->heaps.emplace_back();
            heap.methods = &heapMethods;
            heap.desc = *desc;
            heap.slots.resize(desc->count);
            *out = &heap;
        });
    });
    m.set(15, [] WIN(Device *, u32) { return u32(sizeof(Resource *)); });
    m.set(16, [] WIN(Device *d, u32, const Root *root, size_t bytes, const Guid *, Root **out) {
        if (!root || !out || bytes != sizeof(Root)) return failed;
        return d->create([&] {
            *out = &d->roots.emplace_back(*root);
            (*out)->methods = &object;
        });
    });
    m.set(18, [] WIN(Device *d, Resource *r, const void *, Resource **slot) {
        if (d->contains(slot, 1)) *slot = r;
        else d->error = "Invalid sampled image slot";
    });
    m.set(19, [] WIN(Device *d, Resource *r, void *, const void *, Resource **slot) {
        if (d->contains(slot, 1)) *slot = r;
        else d->error = "Invalid storage slot";
    });
    m.set(24, [] WIN(Device *d, u32 count, Resource **dst, Resource **src, u32) {
        if (!count) return;
        if (d->contains(src, count) && d->contains(dst, count)) std::memmove(dst, src, count * sizeof(Resource *));
        else d->error = "Invalid descriptor copy";
    });
    m.set(25, [] WIN(Device *, Allocation *out, u32, u32, const ResourceDesc *r) {
        u64 bytes = r->dimension == 1 ? r->width : r->width * r->height * 8;
        *out = {(bytes + 65535) & ~u64(65535), 65536};
        return out;
    });
    m.set(27, [] WIN(Device *d, const u32 *heap, u32, const ResourceDesc *desc, u32, void *, const Guid *,
                     Resource **out) { return d->create([&] { *out = d->allocate(*desc, *heap == 2); }); });
    m.set(28, [] WIN(Device *, void *, const Guid *, const Methods ***out) {
        static const Methods *heap = &object;
        *out = &heap;
        return 0u;
    });
    m.set(29, [] WIN(Device *d, void *, u64, const ResourceDesc *desc, u32, void *, const Guid *, Resource **out) {
        return d->create([&] { *out = d->allocate(*desc); });
    });
    m.set(38, [] WIN(Device *, const ResourceDesc *d, u32, u32, u64 offset, Footprint *layout, u32 *rows, u64 *rowSize,
                     u64 *total) {
        const u64 bytes = d->width * (d->dimension == 1 ? 1 : 8);
        const u32 pitch = (bytes + 255) & ~255u;
        if (layout) *layout = {offset, d->format, u32(d->width), d->height, 1, pitch};
        if (rows) *rows = d->height;
        if (rowSize) *rowSize = bytes;
        if (total) *total = u64(pitch) * d->height;
    });
    return m;
}
}
