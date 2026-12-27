#include "commands.hpp"
#include <cstddef>
#define __declspec(x)
#include "denoisers/include/ffx_denoiser.h"
#undef __declspec
#include "pick.h"
#include "halved.h"
#include "enlarge.h"
#include "whole.h"
#include "part.h"
#include "partpick.h"
#include "stretch.h"
#include "panes.h"
#include "unveil.h"
#include "rays.h"
#include "water.h"
#include "glass.h"
#include "reflection.h"
#include "mark.h"
#include "dull.h"
#include "wavy.h"
#include "spread.h"
#include "list.h"
#include "diffuse.h"
#include "relight.h"
#include "shadow.h"
#include "visibility.h"
#include "frost.h"
#include "haze.h"
#include "glazing.h"
#include "window.h"
#include "bare.h"
#include "paint.h"

namespace rr {
struct Api {
    u32(WIN *create)(ffxContext *, ffxApiHeader *, void *);
    u32(WIN *destroy)(ffxContext *, void *);
    u32(WIN *dispatch)(ffxContext *, ffxApiHeader *);
    u32(WIN *configure)(ffxContext *, const ffxApiHeader *);
};
struct Backend {
    ffxApiHeader header;
    Device *device;
};
struct Frame {
    VkImageView inputs[8];
    VkImageView output;
    float view[16], projection[16], cameraDelta[3], jitter[2], previousX[4], previousY[4], previousZ[4];
    u32 reset, pattern;
    u64 exposure;
    VkImageView glare;
    u64 weight;
    // What bringing half size reflections to full size reads besides: the depth, and the title's own light. For indirect
    // light the last is that in thin surfaces, if the title has it.
    VkImageView sceneDepth, title;
    // How strong the look of real glass is, 0 for none, and from how many meters on what it shows gets all of it.
    float strength, meters;
    // Where the camera is, or NaN.
    float camera[3];
    // How strong the look of real clear coat is, 0 for none.
    float painted;
};
static_assert(sizeof(Api) == 32 && sizeof(Frame) == 344);
static_assert(offsetof(Frame, output) == 64);
static_assert(offsetof(Frame, view) == 72);
static_assert(offsetof(Frame, projection) == 136);
static_assert(offsetof(Frame, cameraDelta) == 200);
static_assert(offsetof(Frame, jitter) == 212);
static_assert(offsetof(Frame, previousX) == 220);
static_assert(offsetof(Frame, reset) == 268);
static_assert(offsetof(Frame, pattern) == 272);
static_assert(offsetof(Frame, exposure) == 280);
static_assert(offsetof(Frame, glare) == 288);
static_assert(offsetof(Frame, sceneDepth) == 304);
static_assert(offsetof(Frame, strength) == 320);

struct Geometry {
    float projection[4], previousX[4], previousY[4], previousZ[4], right[4], up[4], forward[4];
    u32 pattern, restarted;

    explicit Geometry(const Frame &frame) : pattern(frame.pattern), restarted(frame.reset) {
        const float scale[] = {1.0f / frame.projection[0], 1.0f / frame.projection[5]};
        projection[0] = scale[0];
        projection[1] = scale[1];
        projection[2] = frame.projection[10];
        projection[3] = frame.projection[14];
        std::copy_n(frame.previousX, 4, previousX);
        std::copy_n(frame.previousY, 4, previousY);
        std::copy_n(frame.previousZ, 4, previousZ);
        for (u32 axis = 0; axis < 3; ++axis) {
            right[axis] = frame.view[axis * 4] * scale[0];
            up[axis] = frame.view[axis * 4 + 1] * scale[1];
            forward[axis] = frame.view[axis * 4 + 2];
        }
        right[3] = up[3] = forward[3] = 0;
    }
};
static_assert(sizeof(Geometry) == 120);
struct Traced {
    Geometry geometry;
    u64 exposure;
};
static_assert(sizeof(Traced) == 128);

// `Picked` is `Rays`, filtered at less than full size.
enum class Signal : u32 { Reflections, Diffuse, Shadows, Rays, Water, Glass, Panes, Picked };

struct Context {
    Signal signal;
    FfxApiDimensions2D size;
    // The rays of opaque surfaces, one for each pixel or one for four.
    bool opaque() const { return signal == Signal::Rays || enlarged(); }
    // Those of them the network filters at less than full size.
    bool enlarged() const { return signal == Signal::Reflections || signal == Signal::Picked; }
    static bool sparse(Signal signal) { return signal >= Signal::Rays || signal == Signal::Reflections; }
    bool half() const { return enlarged() || signal == Signal::Panes; }
    bool layered() const { return signal == Signal::Water || signal == Signal::Glass; }
    bool panes() const { return signal == Signal::Glass || signal == Signal::Panes; }
    FfxApiDimensions2D pane() const { return signal == Signal::Panes ? full : size; }
    static FfxApiDimensions2D filteredSize(Signal signal, u32 width, u32 height, float scale) {
        if (signal != Signal::Diffuse && signal != Signal::Picked) return {width, height};
        if (signal == Signal::Diffuse || scale == HALF) return {(width + 1) / 2, (height + 1) / 2};
        // In whole groups, or the filter's smaller maps would be cut off at the edges.
        const auto part = [&](u32 full) { return std::min((u32(std::ceil(float(full) * scale)) + 7) / 8 * 8, full); };
        return {part(width), part(height)};
    }
    static constexpr float HALF = 0.5f;
    // Its pixels are not the squares of four that the title's are taken by at half size. The filter's picture is stretched.
    bool parted() const { return signal == Signal::Picked && scale != HALF; }
    float scale;
    Device device;
    Api api;
    ffxContext context{};
    FfxApiDimensions2D full;
    Pipeline prepare, compose, mark, spread, list, pick, frost, haze, glazing, window, bare, paint;
    Resource *depths[2]{}, *lights[2]{}, *pictures[2]{}, *depth{}, *motion{}, *normals{}, *albedo{}, *noisy{}, *filtered{}, *facings[2]{}, *squares{}, *lit{};
    // The ray, depth, distance and light of one pixel of each four.
    Resource *picked[4]{};
    // What glass shows at an eighth of the size, and two to spread it with.
    Resource *hazes[3]{};
    // What the glass itself is like, at the same size.
    Resource *panels[2]{};
    // The reflections as car paint reads them, where neither of `pictures` holds them.
    Resource *bared{};
    u32 index{}, stride, rows;

    Context(VkPhysicalDevice gpu, VkDevice vk, Api api, u32 width, u32 height, Signal signal, float scale, bool matrices, const Context *sibling)
        : signal(signal), size(filteredSize(signal, width, height, scale)), scale(scale),
          device(gpu, vk, matrices, sparse(signal),
                 sibling && sparse(signal) && sparse(sibling->signal) && sibling->device.matrices == matrices &&
                         sibling->size.width == size.width && sibling->size.height == size.height
                     ? sibling->device.pool
                     : std::make_shared<Pool>()),
          api(api), full{width * 2, height * 2}, prepare(vk), compose(vk), mark(vk), spread(vk), list(vk), pick(vk), frost(vk), haze(vk), glazing(vk), window(vk), bare(vk), paint(vk),
          stride((size.width + 511) / 512), rows((size.height + 7) / 8) {
        if (signal == Signal::Picked) full = {width, height};
    }
    ~Context() {
        if (context) api.destroy(&context, nullptr);
    }
    void init() {
        size_t shared = 0;
        auto image = [&](u32 format) {
            return device.share({3, 0, size.width, size.height, 1, 1, format, 1, 0, 0, 4}, shared++);
        };
        for (auto &history : depths)
            history = device.allocate({3, 0, size.width, size.height, 1, 1, 41, 1, 0, 0, 4});
        motion = image(10);
        bool shadows = signal == Signal::Shadows;
        bool diffuse = signal == Signal::Diffuse;
        const bool sparse = device.sparse;
        if (sparse) {
            for (auto &history : facings) history = device.allocate({3, 0, size.width, size.height, 1, 1, 24, 1, 0, 0, 4});
            squares = device.allocate({3, 0, (size.width + 7) / 8 * 2, (size.height + 7) / 8 * 2, 1, 1, 10, 1, 0, 0, 4});
        } else
            normals = image(24);
        albedo = shadows ? normals : image(diffuse ? 10 : 26);
        noisy = image(shadows ? 54 : sparse ? 26 : 10);
        // The last step of the filter writes its picture once, into its history.
        filtered = sparse ? noisy : image(shadows ? 54 : 10);
        for (u32 i = 0; i < 13; ++i)
            prepare.bindings.push_back({i < 7 || i == 12 ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE});
        compose.bindings.resize(diffuse ? 3 : shadows ? 4 : 5, {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE});
        compose.bindings.push_back({VK_DESCRIPTOR_TYPE_STORAGE_IMAGE});
        if (diffuse) {
            for (auto type : {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE})
                compose.bindings.push_back({type});
            lit = image(57);
            for (auto &picture : pictures) picture = device.allocate({3, 0, full.width, full.height, 1, 1, 54, 1, 0, 0, 4});
        }
        if (sparse) {
            device.mask = device.allocate({1, 0, u64(listed() + listWords()) * sizeof(u32), 1, 1, 1, 0, 1, 0, 0, 4});
            prepare.bindings.push_back({VK_DESCRIPTOR_TYPE_STORAGE_BUFFER});
            prepare.bindings.push_back({VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE});
            for (auto type : {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE})
                compose.bindings.push_back({type});
            if (opaque() || half())
                // What is kept for the next frame is not shared.
                for (auto &light : lights) light = device.allocate({3, 0, size.width, size.height, 1, 1, 10, 1, 0, 0, 4});
            compose.bindings.push_back({VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE});
            compose.bindings.push_back({enlarged() ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER});
            prepare.bindings.push_back({VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE});
            for (u32 i = 0; i < 6; ++i) prepare.bindings.push_back({i != 4 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER});
            if (half()) {
                if (!parted())
                    for (auto &picture : pictures) picture = device.allocate({3, 0, full.width, full.height, 1, 1, 10, 1, 0, 0, 4});
                for (u32 i = 0; i < 2; ++i) compose.bindings.push_back({VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE});
                if (enlarged()) compose.bindings.push_back({VK_DESCRIPTOR_TYPE_STORAGE_BUFFER});
                compose.bindings.push_back({VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE});
                if (signal == Signal::Picked) compose.bindings.push_back({VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE});
                for (auto type : {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE}) prepare.bindings.push_back({type});
            }
            mark.bindings = {{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}};
            spread.bindings = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}};
            const auto marked = [&](const auto &code) { mark.init(code, sizeof(code), 0, 2 * sizeof(u32)); };
            if (layered()) mark.bindings.push_back({VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE});
            if (signal == Signal::Water) marked(wavy_spv);
            else if (signal == Signal::Glass) marked(dull_spv);
            else marked(mark_spv);
            spread.init(spread_spv, sizeof(spread_spv), 0, 7 * sizeof(u32));
            list.bindings = spread.bindings;
            list.init(list_spv, sizeof(list_spv), 0, sizeof(Listing));
            if (signal == Signal::Picked) {
                const u32 formats[] = {42, 41, 54, 26};
                for (u32 i = 0; i < 4; ++i) picked[i] = device.allocate({3, 0, size.width, size.height, 1, 1, formats[i], 1, 0, 0, 4});
                for (u32 i = 0; i < 9; ++i) pick.bindings.push_back({i < 4 || i == 8 ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE});
                if (parted()) pick.init(partpick_spv, sizeof(partpick_spv), 0, sizeof(Picking));
                else pick.init(pick_spv, sizeof(pick_spv), 0, sizeof(Picking));
            }
            if (panes()) {
                const auto whole = pane();
                for (auto &image : hazes) image = device.allocate({3, 0, (whole.width + 7) / 8, (whole.height + 7) / 8, 1, 1, 10, 1, 0, 0, 4});
                for (u32 i = 0; i < 2; ++i) panels[i] = device.allocate({3, 0, (whole.width + 7) / 8, (whole.height + 7) / 8, 1, 1, i ? 2u : 10u, 1, 0, 0, 4});
                glazing.bindings = {{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE}, {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE}, {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE}};
                frost.bindings = haze.bindings = {{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE}};
                for (u32 i = 0; i < 10; ++i)
                    window.bindings.push_back({i < 5 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : i == 5 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE});
                frost.init(frost_spv, sizeof(frost_spv), 0, sizeof(u64));
                haze.init(haze_spv, sizeof(haze_spv), 0, 2 * sizeof(u32));
                glazing.init(glazing_spv, sizeof(glazing_spv), 0, sizeof(Traced));
                window.init(window_spv, sizeof(window_spv), 0, sizeof(Traced));
            }
            if (opaque()) {
                bared = parted() ? device.allocate({3, 0, full.width, full.height, 1, 1, 10, 1, 0, 0, 4}) : motion;
                bare.bindings = {{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE}, {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE}};
                for (u32 i = 0; i < 7; ++i)
                    paint.bindings.push_back({i == 0 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : i == 6 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE});
                bare.init(bare_spv, sizeof(bare_spv), 0, sizeof(Traced));
                paint.init(paint_spv, sizeof(paint_spv), 0, sizeof(Traced));
            }
        } else if (shadows || diffuse) {
            for (auto &light : lights) light = device.allocate({3, 0, size.width, size.height, 1, 1, 10, 1, 0, 0, 4});
            prepare.bindings.push_back({VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE});
            prepare.bindings.push_back({VK_DESCRIPTOR_TYPE_STORAGE_IMAGE});
            if (diffuse)
                for (auto type : {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE}) prepare.bindings.push_back({type});
        }
        if (diffuse) {
            prepare.init(diffuse_spv, sizeof(diffuse_spv), 32, sizeof(Geometry));
            compose.init(relight_spv, sizeof(relight_spv), 32, sizeof(Geometry));
        } else if (shadows) {
            prepare.init(shadow_spv, sizeof(shadow_spv), 0, sizeof(Geometry));
            compose.init(visibility_spv, sizeof(visibility_spv), 0);
        } else if (sparse) {
            const auto build = [&](const auto &code) { prepare.init(code, sizeof(code), 0, sizeof(Geometry)); };
            if (signal == Signal::Water) build(water_spv);
            else if (signal == Signal::Glass) build(glass_spv);
            // They hold much for each pixel: with half as many a wave, more waves fit.
            else if (parted()) prepare.init(part_spv, sizeof(part_spv), 32, sizeof(Traced));
            else if (enlarged()) prepare.init(halved_spv, sizeof(halved_spv), 32, sizeof(Traced));
            else if (signal == Signal::Panes) prepare.init(panes_spv, sizeof(panes_spv), 32, sizeof(Traced));
            else prepare.init(rays_spv, sizeof(rays_spv), 0, sizeof(Traced));
            if (signal == Signal::Reflections) compose.init(enlarge_spv, sizeof(enlarge_spv), 32, sizeof(Traced));
            else if (parted()) compose.init(stretch_spv, sizeof(stretch_spv), 0, sizeof(Traced));
            else if (signal == Signal::Picked) compose.init(whole_spv, sizeof(whole_spv), 32, sizeof(Traced));
            else if (signal == Signal::Panes) compose.init(unveil_spv, sizeof(unveil_spv), 32, sizeof(Traced));
            else compose.init(reflection_spv, sizeof(reflection_spv), 0, sizeof(Compose));
        }
        Backend backend{{2, nullptr}, &device};
        ffxCreateContextDescDenoiser desc{{FFX_API_CREATE_CONTEXT_DESC_TYPE_DENOISER, &backend.header},
                                          FFX_DENOISER_VERSION,
                                          size,
                                          shadows   ? FFX_DENOISER_SIGNAL_AMBIENT_OCCLUSION
                                          : diffuse ? FFX_DENOISER_SIGNAL_INDIRECT_DIFFUSE
                                                    : FFX_DENOISER_SIGNAL_INDIRECT_SPECULAR,
                                          0,
                                          0};
        u32 result = api.create(&context, &desc.header, nullptr);
        if (!device.error.empty()) throw std::runtime_error(device.error.text);
        if (result) throw std::runtime_error("ffxCreateContext: " + std::to_string(result));
        if (!context) throw std::runtime_error("Missing denoiser context");
        const auto tune = [&](FfxApiConfigureDenoiserKey key, float value) {
            const ffxConfigureDescDenoiserKeyValue desc{{FFX_API_CONFIGURE_DESC_TYPE_DENOISER_KEYVALUE, nullptr}, key, 1, &value};
            if (u32 status = api.configure(&context, &desc.header)) throw std::runtime_error("ffxConfigure: " + std::to_string(status));
        };
        if (sparse) {
            tune(FFX_API_CONFIGURE_DENOISER_KEY_STABILITY_BIAS, 0.0f);
            // A few rays carry most of a small lamp's light: clipping them darkens what they light.
            tune(FFX_API_CONFIGURE_DENOISER_KEY_RADIANCE_CLIP_STD_K, 65504.0f);
        }
        if (diffuse) tune(FFX_API_CONFIGURE_DENOISER_KEY_DISOCCLUSION_THRESHOLD, 0.02f);
    }
    struct Compose {
        u64 exposure, weight;
        u32 layered, unused;
    };
    struct Picking {
        float offset, scale;
        u32 turn, unused;
        u64 exposure, weight;
    };
    // How far around the traced pixels a pass runs, each with its own section of the mask.
    enum Reach : u32 { NETWORK, LAST, GATHERED, SECTIONS };
    // The group counts of up to 128 passes, before the ones they are dispatched with.
    static constexpr u32 COUNTS = 3 * 128;
    // The lengths of the lists, after both.
    static constexpr u32 SIZES = 3 * 384;
    u32 sizes() const { return maskWords(SECTIONS + 3) + 2 * COUNTS; }
    u32 listed() const { return sizes() + SIZES; }
    u32 listWords() const { return ((size.width + 7) / 8) * rows * (opaque() ? 18 : 4); }
    u32 maskWords(u32 sections) const { return stride * (1 + rows * sections); }
    Cells cells(const Dispatch &job, u32 section) const {
        const auto over = [](u32 value, u32 step) { return (value + step - 1) / step; };
        u32 width = 8, height = 8, x = job.x, y = job.y;
        if (job.layer && job.network) {
            const auto groups = job.network->groups(device.list.commands.uniforms->upload.data() + job.constants[0]);
            const u32 level = job.layer->level() + (job.layer->kind == Shrink);
            x = groups.x, y = groups.y;
            width = job.network->across() << level;
            height = job.network->rows << level;
        } else if (job.layer) {
            width = (job.layer->kind == Shrink ? 32 : 16) << job.layer->level();
            height = job.layer->rows << job.layer->level();
        }
        const bool turned = job.layer && !job.network && job.layer->kind != Grow;
        if (turned) std::swap(x, y);
        if (width > 512 || x != over(size.width, width) || y != over(size.height, height))
            return {};
        const u32 columns = std::max(width / 16, 1u);
        return {width, height, height - 1, columns == 32 ? ~0u : (1u << columns) - 1, turned, maskWords(section), stride, rows};
    }
    // From the pass that fills the first map to the first smaller one, and from the one that leads back to full size to
    // the two passes that read the last map.
    void chain(Commands &commands) const {
        // The rows around a pixel that the steps after the last map read. Those after them have no large map to find.
        static constexpr u32 REACHES[] = {0, 1, 4, 52, 2};
        auto &jobs = commands.dispatches;
        const auto find = [&](u32 map) {
            return std::ranges::find_if(jobs, [&](const Dispatch &job) { return job.layer && job.layer->map == map; });
        };
        const auto works = [](const Dispatch &job) { return !job.clears; };
        const auto join = [&](u32 number, auto first, auto last) {
            if (std::all_of(first, last, [](const Dispatch &job) { return job.clears || job.cells.height; }))
                std::for_each(first, last, [&](Dispatch &job) { job.chain = number, job.reach = 16; });
        };
        const auto first = find(62), shrunk = find(66), decoded = find(84), full = find(85);
        if (first == jobs.end() || shrunk == jobs.end() || decoded == jobs.end() || jobs.end() - full <= std::ssize(REACHES)) return;
        const auto fills = std::find_if(std::reverse_iterator(first), jobs.rend(), works);
        if (fills != jobs.rend()) join(1, fills.base() - 1, shrunk + 1);
        join(2, decoded, full + 1 + std::size(REACHES));
        for (u32 i = 0; i < std::size(REACHES); ++i) full[1 + i].reach = REACHES[i];
        // Two of the largest maps, of 16 bytes a pixel each, for the 32 MB of the smaller cards.
        commands.band = std::max((30u << 20) / (size.width * 32) / 16 * 16, 128u);
        commands.bands = (size.height + commands.band - 1) / commands.band;
    }
    // The largest maps do not fit the card's cache together. In bands, each pass finds there what the ones before it
    // wrote. It stays behind the last one by the rows the two read around a pixel, so every row is written and read in the
    // same order as without bands.
    void enlist(Commands &commands) const {
        u32 behind = 0, reach = 0, chain = 0, sized = sizes(), end = listed();
        for (auto &job : commands.dispatches) {
            if (!job.cells.height) continue;
            if (job.chain != chain) behind = 0;
            else if (chain) behind += (std::max(reach, job.reach) + 7) / 8 * 8;
            chain = job.chain, reach = job.reach;
            const auto over = [](u32 value, u32 step) { return (value + step - 1) / step; };
            const u32 columns = over(size.width, job.cells.width);
            const Listing own{job.cells, columns, columns * over(size.height, job.cells.height), behind,
                           chain ? commands.band : ~0u, chain ? commands.bands : 1, end, sized};
            const auto same = std::ranges::find_if(commands.lists, [&](const Listing &list) {
                return std::memcmp(&list, &own, offsetof(Listing, to)) == 0;
            });
            job.list = same - commands.lists.begin() + 1;
            if (same != commands.lists.end()) continue;
            commands.lists.push_back(own);
            sized += own.bands * 3;
            end += own.count;
        }
        if (sized > listed() || end > listed() + listWords()) throw std::runtime_error("Too many denoiser groups");
    }
    // Each map's edges are cleared after the pass that fills it. One that writes whole blocks inside the map leaves them
    // alone, and the pass and the clears need not wait for each other.
    void pair(Commands &commands) const {
        auto &jobs = commands.dispatches;
        const Layer *writer{};
        for (auto job = jobs.begin(); job != jobs.end(); ++job) {
            if (job->layer) writer = job->layer;
            if (!job->clears) continue;
            const auto reader = std::find_if(job, jobs.end(), [](const Dispatch &next) { return next.layer; });
            if (reader == jobs.end() || job == jobs.begin()) continue;
            u32 width{};
            std::memcpy(&width, commands.uniforms->upload.data() + reader->constants[0] + reader->layer->map * 16, sizeof(width));
            job->beside = width && width % (writer && writer->kind == Grow ? 32 : 16) == 0;
        }
    }
    FfxApiResource texture(Resource *r, bool write = false) const {
        FfxApiResource t{};
        t.resource = r;
        t.description.type = FFX_API_RESOURCE_TYPE_TEXTURE2D;
        t.description.format =
            r->desc.format == 41 ? FFX_API_SURFACE_FORMAT_R32_FLOAT
            : r->desc.format == 54 ? FFX_API_SURFACE_FORMAT_R16_FLOAT
            : r->desc.format == 24 ? FFX_API_SURFACE_FORMAT_R10G10B10A2_UNORM
            : r->desc.format == 26 ? FFX_API_SURFACE_FORMAT_R11G11B10_FLOAT
                                   : FFX_API_SURFACE_FORMAT_R16G16B16A16_FLOAT;
        t.description.width = size.width;
        t.description.height = size.height;
        t.description.depth = t.description.mipCount = 1;
        t.description.usage = FFX_API_RESOURCE_USAGE_UAV;
        t.state = write ? FFX_API_RESOURCE_STATE_UNORDERED_ACCESS : FFX_API_RESOURCE_STATE_COMPUTE_READ;
        return t;
    }
    // The filter keeps copies of the last depth and normals, which are here already, and its picture beside its history.
    void remember(Commands &commands) {
        Resource *const last[] = {depths[index % 2], facings[index % 2]};
        const auto srv = DXIL_SPV_RESOURCE_CLASS_SRV;
        for (auto &job : commands.dispatches)
            for (u32 i = 0; i < 2; ++i)
                if (auto **r = job.find(srv, 46 + i)) {
                    (*r)->release();
                    *r = last[i];
                }
        if (!commands.first) throw std::runtime_error("Unknown first denoiser pass");
        u32 tiles{};
        std::memcpy(&tiles, commands.uniforms->upload.data() + commands.first->constants[0] + (58 * 4 + 2) * sizeof(u32), sizeof(tiles));
        if (tiles != (size.width + 7) / 8) throw std::runtime_error("Unexpected denoiser tiles");
        commands.first->resources[5]->release();
        for (auto &job : commands.dispatches)
            if (auto **r = job.find(DXIL_SPV_RESOURCE_CLASS_UAV, 49)) *r = squares;
        auto &job = commands.dispatches.back();
        auto **pictures = job.find(DXIL_SPV_RESOURCE_CLASS_UAV, 8);
        if (!pictures) throw std::runtime_error("Unknown denoiser output");
        filtered = pictures[index % 2 ? 4 : 0];
    }
    u32 plan(const Frame &frame) {
        auto &commands = device.list.commands;
        device.list.pass = nullptr;
        device.list.root = nullptr;
        device.list.held.reset();
        commands.first.reset();
        commands.uniforms = nullptr;
        commands.copies.clear();
        commands.dispatches.clear();
        commands.lists.clear();
        commands.begin = UINT64_MAX;
        commands.end = 0;
        depth = depths[index % 2];
        if (device.sparse) normals = facings[index % 2];
        const bool shadows = signal == Signal::Shadows;
        bool diffuse = signal == Signal::Diffuse;
        FfxApiDenoiserSignal images{texture(noisy), texture(filtered, true), 0};
        ffxDispatchDescDenoiserIndirectSpecular reflections{
            {FFX_API_DISPATCH_DESC_TYPE_DENOISER_INDIRECT_SPECULAR, nullptr}, images};
        ffxDispatchDescDenoiserIndirectDiffuse lighting{{FFX_API_DISPATCH_DESC_TYPE_DENOISER_INDIRECT_DIFFUSE, nullptr},
                                                        images};
        ffxDispatchDescDenoiserAmbientOcclusion visibility{
            {FFX_API_DISPATCH_DESC_TYPE_DENOISER_AMBIENT_OCCLUSION, nullptr}, images};
        ffxDispatchDescDenoiser desc{};
        desc.header = {FFX_API_DISPATCH_DESC_TYPE_DENOISER, shadows   ? &visibility.header
                                                            : diffuse ? &lighting.header
                                                                      : &reflections.header};
        desc.commandList = &device.list;
        desc.linearDepth = texture(depth);
        desc.motionVectors = texture(motion);
        desc.normals = texture(normals);
        if (diffuse)
            desc.diffuseAlbedo = texture(albedo);
        else if (!shadows)
            desc.specularAlbedo = texture(albedo);
        desc.motionVectorScale = {1, 1, 1};
        const bool part = parted();
        const float half = diffuse || signal == Signal::Picked ? 0.5f : 1.0f;
        desc.jitterOffsets = {frame.jitter[0] * (part ? float(size.width) / full.width : half),
                              frame.jitter[1] * (part ? float(size.height) / full.height : half)};
        std::memcpy(&desc.cameraPositionDelta, frame.cameraDelta, sizeof(frame.cameraDelta));
        std::memcpy(&desc.view, frame.view, sizeof(frame.view));
        std::memcpy(&desc.projection, frame.projection, sizeof(frame.projection));
        desc.linearDepthBounds = {0.01f, 5000.0f};
        desc.renderSize = size;
        desc.frameIndex = index++;
        desc.flags = FFX_DENOISER_DISPATCH_NON_ENCODED_ALBEDO;
        if (frame.reset || !desc.frameIndex) desc.flags |= FFX_DENOISER_DISPATCH_RESET;
        u32 result = api.dispatch(&context, &desc.header);
        if (!device.error.empty()) throw std::runtime_error(device.error.text);
        if (result) throw std::runtime_error("ffxDispatch: " + std::to_string(result));
        if (commands.dispatches.empty()) throw std::runtime_error("Missing denoiser dispatches");
        if (!commands.uniforms || commands.end <= commands.begin)
            throw std::runtime_error("Missing denoiser constants");
        if (device.sparse) {
            remember(commands);
            if (commands.dispatches.size() * 3 > COUNTS) throw std::runtime_error("Too many denoiser passes");
            // The last passes gather over long distances, from the half size color of the first pass and the half size
            // maps of the decoder. They themselves only matter close to a traced pixel.
            bool last = false;
            for (auto &job : commands.dispatches) {
                const u32 map = job.layer ? job.layer->map : 0;
                const bool gathered = map == 83 || map == 84;
                last |= map == 85;
                job.cells = cells(job, !opaque() ? NETWORK : gathered ? GATHERED : last ? LAST : NETWORK);
            }
            if (opaque()) chain(commands);
            enlist(commands);
        }
        pair(commands);
        device.planTransitions();
        return commands.dispatches.size();
    }
    // From here on the frame is one of reflections of the size the filter works at.
    void choose(VkCommandBuffer cmd, Frame &frame) noexcept {
        Descriptors images;
        const u32 slots[] = {0, 2, 5, 6};
        frame.sceneDepth = frame.inputs[2];
        frame.title = frame.inputs[6];
        for (u32 i = 0; i < 4; ++i) {
            images.images[i] = {nullptr, frame.inputs[slots[i]], VK_IMAGE_LAYOUT_GENERAL};
            images.images[4 + i] = {nullptr, picked[i]->view, VK_IMAGE_LAYOUT_GENERAL};
            frame.inputs[slots[i]] = picked[i]->view;
        }
        images.images[8] = {nullptr, frame.glare, VK_IMAGE_LAYOUT_GENERAL};
        images.bind(cmd, device.push, pick);
        const Picking constants{frame.projection[10], frame.projection[14], index, 0, frame.exposure, frame.weight};
        vkCmdPushConstants(cmd, pick.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(constants), &constants);
        vkCmdDispatch(cmd, (size.width + 7) / 8, (size.height + 7) / 8, 1);
        passBarrier(cmd);
    }
    void open(VkCommandBuffer cmd, Frame &frame, const Commands &commands) noexcept {
        device.pool->ready = true;
        const VkBuffer mask = device.mask->buffer;
        const u32 words = rows * stride, first = maskWords(SECTIONS + index % 3), counts = maskWords(SECTIONS + 3);
        if (frame.reset) {
            const VkClearColorValue nothing{};
            for (const auto &r : device.resources)
                if (r.image && !r.borrowed && !r.seeded)
                    vkCmdClearColorImage(cmd, r.image, VK_IMAGE_LAYOUT_GENERAL, &nothing, 1, &Resource::color);
            vkCmdFillBuffer(cmd, mask, 0, counts * sizeof(u32), 0);
            if (device.maps) vkCmdFillBuffer(cmd, device.maps->buffer, 0, VK_WHOLE_SIZE, 0);
        } else {
            vkCmdFillBuffer(cmd, mask, 0, stride * sizeof(u32), 0);
            vkCmdFillBuffer(cmd, mask, first * sizeof(u32), words * sizeof(u32), 0);
        }
        std::array<u32, 2 * COUNTS> groups{};
        for (u32 i = 0; i < commands.dispatches.size(); ++i) std::ranges::copy(commands.groups(commands.dispatches[i]), &groups[i * 3]);
        vkCmdUpdateBuffer(cmd, mask, counts * sizeof(u32), sizeof(groups), groups.data());
        std::array<u32, SIZES> lengths;
        for (u32 i = 0; i < SIZES; ++i) lengths[i] = i % 3 != 0;
        vkCmdUpdateBuffer(cmd, mask, sizes() * sizeof(u32), sizeof(lengths), lengths.data());
        barrier(cmd);
        if (signal == Signal::Picked) choose(cmd, frame);
        Descriptors traced, all;
        traced.images[0] = {nullptr, frame.inputs[0], VK_IMAGE_LAYOUT_GENERAL};
        traced.buffers[1] = all.buffers[0] = {mask, 0, VK_WHOLE_SIZE};
        if (layered()) traced.images[2] = {nullptr, frame.inputs[1], VK_IMAGE_LAYOUT_GENERAL};
        traced.bind(cmd, device.push, mark);
        const u32 place[] = {stride, first};
        vkCmdPushConstants(cmd, mark.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(place), place);
        vkCmdDispatch(cmd, (size.width + 7) / 8, rows, 1);
        passBarrier(cmd);
        all.bind(cmd, device.push, spread);
        // The network needs some 96 pixels around a pixel, and with less leaves blocks and haze on a floor. Water and
        // glass are often scattered over the whole picture, where that much would double what they cost.
        const std::array<u32, SECTIONS> reaches = opaque() ? std::array<u32, SECTIONS>{6, 2, 24} : std::array<u32, SECTIONS>{2};
        const auto spreads = [&](u32 reach, u32 section, u32 groups) {
            const u32 shape[] = {stride, rows, reach, maskWords(section), maskWords(SECTIONS), counts, COUNTS};
            vkCmdPushConstants(cmd, spread.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(shape), shape);
            vkCmdDispatch(cmd, groups, 1, 1);
        };
        for (u32 section = 0; section < SECTIONS && reaches[section]; ++section) spreads(reaches[section], section, (words + 63) / 64);
        passBarrier(cmd);
        spreads(0, 0, COUNTS / 64);
        // They are ready before the filter, with what comes before it running beside them.
        all.bind(cmd, device.push, list);
        for (const Listing &shape : commands.lists) {
            vkCmdPushConstants(cmd, list.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(shape), &shape);
            vkCmdDispatch(cmd, (shape.count + 63) / 64, 1, 1);
        }
    }
    void recordValidated(VkCommandBuffer cmd, Frame frame, const Commands &commands) noexcept {
        const VkImageView whole = frame.inputs[0];
        device.prepare(cmd);
        barrier(cmd);
        if (device.sparse) open(cmd, frame, commands);
        const bool shadows = signal == Signal::Shadows;
        const u32 now = depth == depths[1];
        Descriptors guides;
        for (u32 i = 0; i < 7; ++i)
            guides.images[i] = {nullptr, frame.inputs[i], VK_IMAGE_LAYOUT_GENERAL};
        u32 at = 7;
        for (auto *r : {depth, motion, normals, albedo, noisy})
            guides.images[at++] = {nullptr, r->view, VK_IMAGE_LAYOUT_GENERAL};
        guides.images[at++] = {nullptr, depths[!now]->view, VK_IMAGE_LAYOUT_GENERAL};
        if (device.sparse) guides.buffers[at++] = {device.mask->buffer, 0, VK_WHOLE_SIZE};
        const bool kept = shadows || signal == Signal::Diffuse;
        guides.images[at] = {nullptr, kept ? lights[!now]->view : frame.inputs[7], VK_IMAGE_LAYOUT_GENERAL};
        if (kept) guides.images[++at] = {nullptr, lights[now]->view, VK_IMAGE_LAYOUT_GENERAL};
        if (lit)
            for (auto *r : {lit, filtered}) guides.images[++at] = {nullptr, r->view, VK_IMAGE_LAYOUT_GENERAL};
        if (device.sparse) {
            guides.images[++at] = {nullptr, frame.glare, VK_IMAGE_LAYOUT_GENERAL};
            for (u32 i = 0; i < 4; ++i) guides.images[++at] = {nullptr, commands.first->resources[i]->view, VK_IMAGE_LAYOUT_GENERAL};
            guides.buffers[++at] = {commands.first->resources[4]->buffer, 0, VK_WHOLE_SIZE};
            guides.images[++at] = {nullptr, squares->view, VK_IMAGE_LAYOUT_GENERAL};
            if (half())
                for (auto view : {lights[!now]->view, lights[now]->view, frame.title, frame.sceneDepth}) guides.images[++at] = {nullptr, view, VK_IMAGE_LAYOUT_GENERAL};
        }
        guides.bind(cmd, device.push, prepare);
        Traced traced{Geometry(frame), frame.exposure};
        if (opaque() || half()) {
            std::memcpy(&traced.geometry.right[3], &frame.weight, sizeof(u32));
            std::memcpy(&traced.geometry.up[3], reinterpret_cast<const char *>(&frame.weight) + sizeof(u32), sizeof(u32));
        }
        const Geometry &geometry = traced.geometry;
        const bool diffuse = signal == Signal::Diffuse;
        if (diffuse) traced.geometry.right[3] = frame.title ? 1.0f : 0.0f;
        vkCmdPushConstants(cmd, prepare.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, opaque() || half() ? sizeof(traced) : sizeof(geometry), &traced);
        vkCmdDispatch(cmd, (size.width + 7) / 8, (size.height + 7) / 8, 1);
        commands.record(cmd, device.push, device.sampler, device.sparse ? device.mask->buffer : VK_NULL_HANDLE,
                        maskWords(SECTIONS + 3) + COUNTS);
        Descriptors result;
        at = 0;
        auto show = [&](VkImageView view) { result.images[at++] = {nullptr, view, VK_IMAGE_LAYOUT_GENERAL}; };
        show(filtered->view);
        if (diffuse) {
            show(frame.inputs[2]);
            show(frame.inputs[4]);
        } else if (device.sparse) {
            show(normals->view);
            show(depth->view);
            show(frame.inputs[0]);
            show(half() && !parted() ? pictures[!now]->view : frame.inputs[opaque() ? 6 : 4]);
        } else {
            show(lights[now]->view);
            show(depth->view);
            show(noisy->view);
        }
        show(frame.output);
        if (diffuse) {
            show(frame.title ? frame.title : noisy->view);
            show(lights[now]->view);
            show(pictures[!now]->view);
            show(pictures[now]->view);
            show(frame.inputs[3]);
            show(lit->view);
        }
        if (device.sparse) {
            const bool kept = signal == Signal::Rays;
            // Glass keeps nothing: what it reads and writes in `motion` it reads there alone.
            show(half() ? frame.inputs[7] : (kept ? lights[!now] : depth)->view);
            show((half() && !parted() ? pictures[now] : kept ? lights[now] : motion)->view);
            show(half() ? frame.sceneDepth : (kept ? motion : depth)->view);
            show((half() ? noisy : depths[!now])->view);
            show(frame.glare);
            if (enlarged()) show(frame.inputs[2]);
            else result.buffers[at++] = {device.mask->buffer, 0, VK_WHOLE_SIZE};
            if (half())
                for (auto view : {signal == Signal::Panes ? frame.inputs[5] : frame.title, frame.inputs[3]}) show(view);
            if (enlarged()) result.buffers[at++] = {device.mask->buffer, 0, VK_WHOLE_SIZE};
            if (half()) show(motion->view);
            if (signal == Signal::Picked) show(whole);
        }
        result.bind(cmd, device.push, compose);
        if (half()) {
            vkCmdPushConstants(cmd, compose.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(traced), &traced);
        } else if (device.sparse) {
            const Compose constants{frame.exposure, frame.weight, opaque() ? 0u : panes() && frame.strength > 0 ? 2u : 1u, 0};
            vkCmdPushConstants(cmd, compose.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(constants), &constants);
        } else if (diffuse)
            vkCmdPushConstants(cmd, compose.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(geometry), &geometry);
        const u32 width = diffuse || parted() ? full.width : size.width;
        const u32 height = diffuse ? full.height >> frame.pattern : parted() ? full.height : size.height;
        vkCmdDispatch(cmd, (width + 7) / 8, (height + 7) / 8, 1);
        if (panes() && frame.strength > 0) glaze(cmd, frame, traced, (signal == Signal::Panes ? pictures[now] : motion)->view);
        if (opaque() && frame.painted > 0) coat(cmd, frame, traced, half() && !parted() ? pictures[now] : nullptr);
        barrier(cmd);
    }
    void over(VkCommandBuffer cmd, FfxApiDimensions2D whole, const Pipeline &pass, std::initializer_list<VkImageView> views, const void *constants, u32 bytes, u32 step) noexcept {
        Descriptors images;
        u32 at = 0;
        for (auto view : views) {
            images.images[at] = {pass.bindings[at].type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ? device.sampler : nullptr, view, VK_IMAGE_LAYOUT_GENERAL};
            ++at;
        }
        images.bind(cmd, device.push, pass);
        vkCmdPushConstants(cmd, pass.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, bytes, constants);
        vkCmdDispatch(cmd, (whole.width + step - 1) / step, (whole.height + step - 1) / step, 1);
    }
    static void place(Geometry &geometry, const Frame &frame) {
        geometry.right[3] = frame.camera[0], geometry.up[3] = frame.camera[1], geometry.forward[3] = frame.camera[2];
    }
    // Real glass is not flat, and not clean.
    void glaze(VkCommandBuffer cmd, const Frame &frame, Traced traced, VkImageView shown) noexcept {
        const auto whole = pane();
        auto &geometry = traced.geometry;
        place(geometry, frame);
        std::memcpy(&geometry.pattern, &frame.strength, sizeof(u32));
        std::memcpy(&geometry.restarted, &frame.meters, sizeof(u32));
        passBarrier(cmd);
        over(cmd, whole, frost, {shown, hazes[0]->view}, &frame.exposure, sizeof(u64), 16);
        const bool half = signal == Signal::Panes;
        over(cmd, whole, glazing, {shown, panels[0]->view, panels[1]->view, frame.inputs[2], frame.inputs[half ? 3 : 5]}, &traced, sizeof(traced), 64);
        const u32 across[] = {1, 0}, down[] = {0, 1};
        passBarrier(cmd);
        over(cmd, whole, haze, {hazes[0]->view, hazes[1]->view}, across, sizeof(across), 64);
        passBarrier(cmd);
        over(cmd, whole, haze, {hazes[1]->view, hazes[2]->view}, down, sizeof(down), 64);
        passBarrier(cmd);
        over(cmd, whole, window, {shown, hazes[0]->view, hazes[2]->view, panels[0]->view, panels[1]->view, frame.output, frame.inputs[half ? 5 : 3], frame.inputs[2], frame.inputs[half ? 3 : 5], frame.inputs[0]}, &traced, sizeof(traced), 8);
    }
    // The clear coat of paint is bumpy and scatters a little.
    void coat(VkCommandBuffer cmd, const Frame &frame, Traced traced, const Resource *shown) noexcept {
        const auto whole = enlarged() ? full : size;
        place(traced.geometry, frame);
        std::memcpy(&traced.geometry.pattern, &frame.painted, sizeof(u32));
        passBarrier(cmd);
        if (!shown) {
            shown = bared;
            over(cmd, whole, bare, {frame.output, parted() ? frame.sceneDepth : frame.inputs[2], shown->view}, &traced, sizeof(traced), 8);
            passBarrier(cmd);
        }
        over(cmd, whole, paint, {shown->view, frame.inputs[7], frame.inputs[4], frame.inputs[5], frame.inputs[0], frame.inputs[3], frame.output}, &traced, sizeof(traced), 8);
    }
};

template <class F> const char *run(F body) noexcept {
    try {
        body();
        return nullptr;
    } catch (const std::exception &e) {
        thread_local char message[256];
        std::snprintf(message, sizeof(message), "%s", e.what());
        return message;
    } catch (...) {
        return "Denoiser operation failed";
    }
}

extern "C" const char *rr_create(VkPhysicalDevice gpu, VkDevice vk, const Api *api, u32 width, u32 height,
                                 Signal signal, float scale, u32 matrices, const Context *sibling, Context **out) {
    if (out) *out = nullptr;
    if (!gpu || !vk || !api || !api->create || !api->destroy || !api->dispatch || !api->configure || !width || !height || !out ||
        signal > Signal::Picked || !(scale >= 0.33f && scale <= 1.0f))
        return "Invalid denoiser context parameters";
    return run([&] {
        auto ctx = std::make_unique<Context>(gpu, vk, *api, width, height, signal, scale, matrices != 0, sibling);
        ctx->init();
        *out = ctx.release();
    });
}
extern "C" const char *rr_plan(Context *ctx, const Frame *frame, u32 *count) {
    if (count) *count = 0;
    if (!ctx || !frame || !frame->output || !count || frame->pattern > (ctx->signal == Signal::Shadows ? 3u : 1u) ||
        (ctx->device.sparse && !frame->exposure) ||
        (ctx->half() && ctx->signal != Signal::Picked && !(frame->sceneDepth && frame->title)))
        return "Missing denoiser frame";
    for (auto view : frame->inputs)
        if (!view) return "Missing denoiser input";
    return run([&] { *count = ctx->plan(*frame); });
}
extern "C" void rr_record(Context *ctx, VkCommandBuffer cmd, const Frame *frame) {
    ctx->recordValidated(cmd, *frame, ctx->device.list.commands);
}
extern "C" void rr_destroy(Context *ctx) {
    delete ctx;
}
extern "C" Method rr_import(u32 index) {
    const Method functions[] = {reinterpret_cast<Method>(factory), reinterpret_cast<Method>(amdInterface),
                                reinterpret_cast<Method>(serialize)};
    return index < std::size(functions) ? functions[index] : nullptr;
}
}
