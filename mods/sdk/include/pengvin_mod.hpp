// SPDX-License-Identifier: MIT
// Copyright (c) 2026 PengVIn contributors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//
// pengvin_mod.hpp: C++ helpers over pengvin_mod.h, and two ready entry points. Define exactly one
// of them, in one translation unit:
//
//   PENGVIN_SCRIPT(f)  runs void f() as a script on the title's script thread. f loops and gives
//                      each frame back with pengvin::wait.
//   PENGVIN_TICK(f)    calls uint32_t f() on the script thread on the first frame, then again
//                      once the milliseconds it returned have passed (0: every frame).
//
// Both export pengvin_mod_entry and refuse a host whose ABI differs from this header's. A mod
// that registers actions, settings or hooks defines pengvin_mod_entry itself with
// PENGVIN_MOD_EXPORT and ends it with pengvin::start_script or pengvin::start_tick. Use the
// helpers after the entry point ran, never from a static constructor. Everything else the host
// offers is in *pengvin::host.
#pragma once

#include "pengvin_mod.h"

#include <initializer_list>
#include <math.h>
#include <mutex>
#include <stdint.h>
#include <string.h>
#include <string>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>
#include <vector>

#ifndef PENGVIN_MOD_EXPORT
#define PENGVIN_MOD_EXPORT __attribute__((visibility("default")))
#endif

// Hidden whatever the build flags: two mods must never share these variables.
#pragma GCC visibility push(hidden)
namespace pengvin {

// The host's table, valid until the mod shuts down. Set by the entry point.
inline const pengvin_host_api_t *host = nullptr;
// <mod_dir>/<mod id>.ini: beside a loose library, or in its package folder. Empty if too long.
inline char ini_path[4096]{};

inline pengvin_utf8_t utf8(const char *text) {
    return {reinterpret_cast<const uint8_t *>(text), strlen(text)};
}

// One line in the mod's log (.pengvin/logs/<mod id>.log). Any thread.
inline void log(const char *line) {
    host->log(host->ctx, PENGVIN_LOG_INFO, utf8(line));
}

// A toast in the corner of the screen, for duration_ms (0: five seconds). Any thread.
inline void notify(const char *text, uint32_t duration_ms = 0) {
    host->toast(host->ctx, utf8(text), duration_ms);
}

namespace detail {

struct shape {
    float x, y, w, h;
    uint32_t rgba;
    int32_t align;
    bool is_text;
    std::string text;
};

// Drawn on the script thread into pending, shown on the HUD thread from shown.
inline std::vector<shape> pending, shown;
inline std::mutex shown_lock;

}  // namespace detail

// Drawing lasts one frame: draw on every frame, from a script or PENGVIN_TICK's function.
// Coordinates are fractions of the view (0..1), colours 0xRRGGBBAA.
inline void rect(float x, float y, float w, float h, uint32_t rgba) {
    detail::pending.push_back({x, y, w, h, rgba, 0, false, {}});
}

// align: 0 left, 1 centre, 2 right. size is a fraction of the view's height.
inline void text(const char *line, float x, float y, float size, uint32_t rgba, int align = 0) {
    detail::pending.push_back({x, y, 0, size, rgba, align, true, line});
}

namespace detail {

inline ucontext_t host_context, script_context;
inline void (*script)() = nullptr;
inline void *stack = nullptr;
inline size_t stack_len = 0;
inline bool started = false, in_script = false, ended = false;
inline double script_due = 0;

}  // namespace detail

// In a script: give the frame back to the title and resume after at least ms milliseconds
// (0: next frame, at most 60000). False if the call cannot wait, as outside a script.
inline bool wait(uint32_t ms) {
    if (!detail::in_script)
        return false;
    detail::script_due = (ms < 60000 ? ms : 60000) / 1000.0;
    detail::in_script = false;
    swapcontext(&detail::script_context, &detail::host_context);
    detail::in_script = true;
    return true;
}

// A native's hash from its "NAMESPACE::NAME", 0 if this build of the title has none.
inline uint64_t native(const char *name) {
    return host->natives.resolve(utf8(name));
}

// A float argument cell: its bits in the low half.
inline uint64_t cell(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof bits);
    return bits;
}

// Calls a native from a script or PENGVIN_TICK's function with up to 32 argument cells; the
// first four result cells land in out. False if the call could not be made.
inline bool invoke(uint64_t hash, std::initializer_list<uint64_t> args, uint64_t (&out)[4]) {
    return hash != 0 && host->natives.invoke(hash, args.begin(), args.size(), out, 4);
}

namespace detail {

inline uint32_t (*update)() = nullptr;
inline double due = 0;

inline void script_main() {
    try {
        script();
    } catch (...) {
        log("the script ended with an uncaught C++ exception");
    }
    ended = true;
}

inline void run_script(double elapsed) {
    if (!script || ended || (script_due -= elapsed) > 0)
        return;
    if (!started) {
        // Here rather than in the entry point: the context keeps the script thread's signal mask.
        getcontext(&script_context);
        script_context.uc_stack.ss_sp = stack;
        script_context.uc_stack.ss_size = stack_len;
        script_context.uc_link = &host_context;
        makecontext(&script_context, script_main, 0);
        started = true;
    }
    in_script = true;
    swapcontext(&host_context, &script_context);
    in_script = false;
    if (ended)
        munmap(static_cast<char *>(stack) - sysconf(_SC_PAGESIZE),
               stack_len + sysconf(_SC_PAGESIZE));
}

inline void run_update(double elapsed) {
    if (!update || (due -= elapsed) > 0)
        return;
    try {
        due = update() / 1000.0;
    } catch (...) {
        update = nullptr;
        log("the tick function threw a C++ exception and is no longer called");
    }
}

inline void on_tick(uintptr_t, uint32_t, double elapsed, bool) {
    run_script(elapsed);
    run_update(elapsed);
    std::lock_guard<std::mutex> lock(shown_lock);
    shown.swap(pending);
    pending.clear();
}

inline float clamp_scale(float scale) {
    return scale < .25f ? .25f : scale > 16.f ? 16.f : scale;
}

// The overlay scale that draws text of size as wide as the host's text_scale does.
inline float text_scale(const pengvin_overlay_t *surface, float size) {
    static const char sample[] = "The quick brown fox jumps over the lazy dog";
    const float want = 20.764f * size * surface->height;
    float scale = clamp_scale(size * surface->height / 16.f), best = scale, miss = INFINITY;
    for (int step = 0; step < 4; ++step) {
        float width = 0;
        surface->measure(surface->ctx, PENGVIN_UTF8_LIT(sample), scale, &width, nullptr);
        if (!isfinite(width) || width <= 0)
            break;
        if (fabsf(width - want) < miss) {
            miss = fabsf(width - want);
            best = scale;
        }
        scale = clamp_scale(scale * want / width);
    }
    return best;
}

inline void on_overlay(uintptr_t, const pengvin_overlay_t *surface);

inline bool adopt(const pengvin_host_api_t *from, pengvin_mod_callbacks_t *callbacks) {
    if (!from || !callbacks || from->abi_version != PENGVIN_MOD_ABI_VERSION ||
        from->size < sizeof *from || callbacks->size < sizeof *callbacks || script || update)
        return false;
    host = from;
    size_t dir = from->mod_dir.len, id = from->mod_id.len;
    if (dir + id + 5 < sizeof ini_path) {
        memcpy(ini_path, from->mod_dir.data, dir);
        ini_path[dir] = '/';
        memcpy(ini_path + dir + 1, from->mod_id.data, id);
        memcpy(ini_path + dir + 1 + id, ".ini", 5);
    }
    callbacks->tick = on_tick;
    if (!callbacks->overlay)
        callbacks->overlay = on_overlay;
    return true;
}

}  // namespace detail

// Draws this frame's rect and text calls on surface. The entry points do it on their own;
// call it from an overlay callback of your own pengvin_mod_entry.
inline void draw(const pengvin_overlay_t *surface) {
    const float vw = surface->width, vh = surface->height;
    if (!isfinite(vw) || !isfinite(vh) || vw <= 0 || vh <= 0)
        return;
    std::lock_guard<std::mutex> lock(detail::shown_lock);
    float sizes[8], scales[8];
    int known = 0;
    for (const detail::shape &s : detail::shown) {
        float r = (s.rgba >> 24) / 255.f, g = (s.rgba >> 16 & 0xFF) / 255.f,
              b = (s.rgba >> 8 & 0xFF) / 255.f, a = (s.rgba & 0xFF) / 255.f;
        if (!s.is_text) {
            surface->rect(surface->ctx, s.x * vw, s.y * vh, s.w * vw, s.h * vh, r, g, b, a, 0);
            continue;
        }
        int at = 0;
        while (at < known && sizes[at] != s.h)
            ++at;
        float scale = at < known ? scales[at] : detail::text_scale(surface, s.h);
        if (at == known && known < 8) {
            sizes[known] = s.h;
            scales[known++] = scale;
        }
        pengvin_utf8_t line{reinterpret_cast<const uint8_t *>(s.text.data()), s.text.size()};
        surface->text(surface->ctx, s.x * vw, s.y * vh, line, scale, r, g, b, a, s.align);
    }
}

inline void detail::on_overlay(uintptr_t, const pengvin_overlay_t *surface) {
    draw(surface);
}

// Starts f as the script, from pengvin_mod_entry. False if the host or the call is refused.
inline bool start_script(const pengvin_host_api_t *from, pengvin_mod_callbacks_t *callbacks,
                         void (*f)()) {
    const size_t page = sysconf(_SC_PAGESIZE), len = 1 << 20;
    if (!f)
        return false;
    void *map = mmap(nullptr, page + len, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_STACK, -1, 0);
    if (map == MAP_FAILED)
        return false;
    // The page below the stack faults on overflow instead of writing past it.
    if (mprotect(map, page, PROT_NONE) != 0 || !detail::adopt(from, callbacks)) {
        munmap(map, page + len);
        return false;
    }
    detail::stack = static_cast<char *>(map) + page;
    detail::stack_len = len;
    detail::script = f;
    return true;
}

// Calls f as PENGVIN_TICK does, from pengvin_mod_entry. False if the host or the call is refused.
inline bool start_tick(const pengvin_host_api_t *from, pengvin_mod_callbacks_t *callbacks,
                       uint32_t (*f)()) {
    if (!f || !detail::adopt(from, callbacks))
        return false;
    detail::update = f;
    return true;
}

}  // namespace pengvin
#pragma GCC visibility pop

#define PENGVIN_SCRIPT(entry)                                                                     \
    extern "C" PENGVIN_MOD_EXPORT bool pengvin_mod_entry(const pengvin_host_api_t *pengvin_host,  \
                                                         pengvin_mod_callbacks_t *pengvin_cb) {    \
        return ::pengvin::start_script(pengvin_host, pengvin_cb, entry);                          \
    }

#define PENGVIN_TICK(function)                                                                    \
    extern "C" PENGVIN_MOD_EXPORT bool pengvin_mod_entry(const pengvin_host_api_t *pengvin_host,  \
                                                         pengvin_mod_callbacks_t *pengvin_cb) {    \
        return ::pengvin::start_tick(pengvin_host, pengvin_cb, function);                         \
    }
