#pragma once

/*
 * VISE native migration helper for ViceHook and ScriptHook-VI mod authors.
 *
 * Include this header alongside <vise.hpp> to compile a native VISE ABI 1.4
 * plugin using familiar fiber, native, keyboard, and 2D HUD helpers without
 * needing a separate ViceHook.dll import at runtime.
 */

#include <vise.hpp>

#include <cstdint>
#include <cstring>
#include <string_view>
#include <type_traits>

namespace vise::compat {

struct alignas(8) EntityRef {
    uint64_t a = 0;
    uint64_t b = 0;

    constexpr bool valid() const noexcept { return a != 0 || b != 0; }
    constexpr bool operator==(const EntityRef&) const noexcept = default;
};

struct alignas(8) Vec3Cell {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float w = 0.0f;
};

static_assert(sizeof(EntityRef) == 16);
static_assert(sizeof(Vec3Cell) == 16);

inline constexpr uint64_t shvi_engine_hash_tag = 0x5649000000000000ull;

constexpr uint32_t at_string_hash(std::string_view text) noexcept
{
    uint32_t hash = 0;
    std::size_t idx = 0;
    const bool quoted = !text.empty() && text[0] == '"';
    if (quoted)
        ++idx;
    for (; idx < text.size() && !(quoted && text[idx] == '"'); ++idx) {
        char ch = text[idx];
        if (ch >= 'A' && ch <= 'Z')
            ch = static_cast<char>(ch - 'A' + 'a');
        else if (ch == '\\')
            ch = '/';
        hash += static_cast<uint8_t>(ch);
        hash += (hash << 10u);
        hash ^= (hash >> 6u);
    }
    hash += (hash << 3u);
    hash ^= (hash >> 11u);
    hash += (hash << 15u);
    return hash;
}

constexpr uint64_t engine_hash(std::string_view name) noexcept
{
    return shvi_engine_hash_tag | static_cast<uint64_t>(at_string_hash(name));
}

inline void unpack_rgba_u32(uint32_t rgba, float& r, float& g, float& b, float& a) noexcept
{
    r = static_cast<float>((rgba >> 24u) & 0xFFu) / 255.0f;
    g = static_cast<float>((rgba >> 16u) & 0xFFu) / 255.0f;
    b = static_cast<float>((rgba >> 8u) & 0xFFu) / 255.0f;
    a = static_cast<float>(rgba & 0xFFu) / 255.0f;
}

inline void wait_ms(const vise_host_api_v1* host, uint32_t ms) noexcept
{
    if (!host || !host->script_wait)
        return;
    if (ms == 0u) {
        (void)host->script_wait(host->ctx, 0.0);
        return;
    }
    uint32_t remaining = ms;
    while (remaining > 0u) {
        const uint32_t slice = remaining > 60000u ? 60000u : remaining;
        if (host->script_wait(host->ctx, static_cast<double>(slice)) != VISE_OK)
            break;
        remaining -= slice;
    }
}

template <typename T>
inline void push_cell(vise_native_ctx_v1& ctx, const T& value) noexcept
{
    static_assert(sizeof(T) <= 16, "Native argument must fit in one or two 8-byte cells");
    if constexpr (std::is_same_v<T, bool>) {
        if (ctx.arg_count < VISE_NATIVE_MAX_ARGS)
            ctx.args[ctx.arg_count++] = value ? 1ull : 0ull;
    } else if constexpr (sizeof(T) <= 8) {
        if (ctx.arg_count < VISE_NATIVE_MAX_ARGS) {
            uint64_t cell = 0;
            std::memcpy(&cell, &value, sizeof(T));
            ctx.args[ctx.arg_count++] = cell;
        }
    } else {
        if (ctx.arg_count + 1u < VISE_NATIVE_MAX_ARGS) {
            uint64_t cells[2] = {0, 0};
            std::memcpy(cells, &value, sizeof(T));
            ctx.args[ctx.arg_count++] = cells[0];
            ctx.args[ctx.arg_count++] = cells[1];
        }
    }
}

template <typename R = void, typename... Args>
inline R invoke_hash(const vise_host_api_v1* host, uint64_t hash, Args&&... args) noexcept
{
    vise_native_ctx_v1 call{};
    call.size = sizeof(call);
    (push_cell(call, args), ...);
    if (host && host->invoke_native)
        (void)host->invoke_native(host->ctx, hash, &call);
    if constexpr (!std::is_void_v<R>) {
        R out{};
        if constexpr (std::is_same_v<R, bool>) {
            out = (call.returns[0] & 0xFFu) != 0u;
        } else {
            static_assert(std::is_trivially_copyable_v<R> && sizeof(R) <= sizeof(call.returns));
            std::memcpy(&out, call.returns, sizeof(R));
        }
        return out;
    }
}

} // namespace vise::compat
