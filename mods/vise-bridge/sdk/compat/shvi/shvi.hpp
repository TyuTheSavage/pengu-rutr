#pragma once

/*
 * VISE clean-room MIT compatibility header: ScriptHook-VI C++20 convenience layer.
 */

#include "shvi.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <type_traits>

namespace shvi {

struct Vector3 {
    float x = 0.0f;
    std::uint32_t _px = 0;
    float y = 0.0f;
    std::uint32_t _py = 0;
    float z = 0.0f;
    std::uint32_t _pz = 0;
};
static_assert(sizeof(Vector3) == 24);

namespace sdk {

constexpr std::uint64_t EngineHash(std::string_view name) noexcept
{
    std::uint32_t hash = 0;
    std::size_t idx = 0;
    const bool quoted = !name.empty() && name[0] == '"';
    if (quoted)
        ++idx;
    for (; idx < name.size() && !(quoted && name[idx] == '"'); ++idx) {
        char ch = name[idx];
        if (ch >= 'A' && ch <= 'Z')
            ch = static_cast<char>(ch - 'A' + 'a');
        else if (ch == '\\')
            ch = '/';
        hash += static_cast<std::uint8_t>(ch);
        hash += (hash << 10u);
        hash ^= (hash >> 6u);
    }
    hash += (hash << 3u);
    hash ^= (hash >> 11u);
    hash += (hash << 15u);
    return SHVI_ENGINE_HASH_TAG | static_cast<std::uint64_t>(hash);
}

} // namespace sdk

inline const shvi_api*& api() noexcept
{
    static const shvi_api* table = nullptr;
    return table;
}

template <typename T>
inline std::uint64_t to_slot(T value) noexcept
{
    static_assert(sizeof(T) <= 8, "ScriptHook-VI scalar argument must fit in 8 bytes");
    if constexpr (std::is_same_v<T, float>) {
        return shvi_f2u(value);
    } else if constexpr (std::is_same_v<T, bool>) {
        return value ? 1ull : 0ull;
    } else if constexpr (std::is_pointer_v<T>) {
        return reinterpret_cast<std::uintptr_t>(value);
    } else if constexpr (std::is_enum_v<T>) {
        return static_cast<std::uint64_t>(static_cast<std::underlying_type_t<T>>(value));
    } else if constexpr (std::is_signed_v<T>) {
        return static_cast<std::uint64_t>(static_cast<std::int64_t>(value));
    } else {
        return static_cast<std::uint64_t>(value);
    }
}

template <typename R>
inline R from_slots(const std::uint64_t* slots) noexcept
{
    if constexpr (std::is_void_v<R>) {
        return;
    } else if constexpr (std::is_same_v<R, bool>) {
        return slots != nullptr && (slots[0] & 0xFFu) != 0u;
    } else {
        static_assert(std::is_trivially_copyable_v<R> && sizeof(R) <= 32);
        R out{};
        if (slots)
            std::memcpy(&out, slots, sizeof(R));
        return out;
    }
}

template <typename R = void, typename... Args>
inline R invoke(std::uint64_t hash, Args... args)
{
    const shvi_api* a = api();
    a->native_init(hash);
    (a->native_push64(to_slot(args)), ...);
    return from_slots<R>(a->native_call());
}

inline void wait(std::uint32_t ms = 0)
{
    api()->script_wait(ms);
}

inline bool native_exists(std::uint64_t hash)
{
    const shvi_api* a = api();
    return SHVI_API_HAS(a, native_exists) && a->native_exists && a->native_exists(hash) != 0;
}

inline bool native_exists(std::string_view name)
{
    return native_exists(sdk::EngineHash(name));
}

inline int world_get_all(std::uint32_t kind, shvi_entity_ref* out, int max)
{
    const shvi_api* a = api();
    return SHVI_API_HAS(a, world_get_all) && a->world_get_all ? a->world_get_all(kind, out, max)
                                                               : SHVI_E_UNSUPPORTED;
}

inline void* entity_ptr(const shvi_entity_ref& ref)
{
    const shvi_api* a = api();
    return SHVI_API_HAS(a, entity_ptr) && a->entity_ptr ? a->entity_ptr(&ref) : nullptr;
}

template <typename T = void>
inline T* static_ptr(std::uint32_t program, std::uint32_t module, std::uint32_t field)
{
    const shvi_api* a = api();
    return SHVI_API_HAS(a, static_ptr) && a->static_ptr
               ? static_cast<T*>(a->static_ptr(program, module, field))
               : nullptr;
}

inline int present_register(shvi_present_fn fn, void* user = nullptr)
{
    const shvi_api* a = api();
    return SHVI_API_HAS(a, present_register) && a->present_register ? a->present_register(fn, user)
                                                                     : SHVI_E_UNSUPPORTED;
}

inline int present_unregister(shvi_present_fn fn, void* user = nullptr)
{
    const shvi_api* a = api();
    return SHVI_API_HAS(a, present_unregister) && a->present_unregister
               ? a->present_unregister(fn, user)
               : SHVI_E_UNSUPPORTED;
}

inline int hud_subtitle_show(const char* text, std::int32_t duration_ms)
{
    const shvi_api* a = api();
    return SHVI_API_HAS(a, hud_subtitle_show) && a->hud_subtitle_show
               ? a->hud_subtitle_show(text, duration_ms)
               : SHVI_E_UNSUPPORTED;
}

inline int hud_subtitle_clear()
{
    const shvi_api* a = api();
    return SHVI_API_HAS(a, hud_subtitle_clear) && a->hud_subtitle_clear ? a->hud_subtitle_clear()
                                                                        : SHVI_E_UNSUPPORTED;
}

inline int hud_help_show(const char* text, std::int32_t duration_ms, std::uint64_t* id)
{
    const shvi_api* a = api();
    return SHVI_API_HAS(a, hud_help_show) && a->hud_help_show ? a->hud_help_show(text, duration_ms, id)
                                                              : SHVI_E_UNSUPPORTED;
}

inline int hud_help_clear(std::uint64_t id)
{
    const shvi_api* a = api();
    return SHVI_API_HAS(a, hud_help_clear) && a->hud_help_clear ? a->hud_help_clear(id)
                                                                : SHVI_E_UNSUPPORTED;
}

inline int script_owner_tick()
{
    const shvi_api* a = api();
    return SHVI_API_HAS(a, script_owner_tick) && a->script_owner_tick ? a->script_owner_tick()
                                                                      : SHVI_OK;
}

inline int input_block(std::uint32_t flags)
{
    const shvi_api* a = api();
    return SHVI_API_HAS(a, input_block) && a->input_block ? a->input_block(flags)
                                                          : SHVI_E_UNSUPPORTED;
}

inline int notify(const char* utf8, std::int32_t duration_ms = 0)
{
    const shvi_api* a = api();
    return SHVI_API_HAS(a, notify) && a->notify ? a->notify(utf8, duration_ms) : SHVI_E_UNSUPPORTED;
}

inline int texture_load(const char* utf8_path, std::uint32_t* id)
{
    const shvi_api* a = api();
    return SHVI_API_HAS(a, texture_load) && a->texture_load
               ? a->texture_load(SHVI_THIS_MODULE, utf8_path, id)
               : SHVI_E_UNSUPPORTED;
}

inline int draw_image(std::uint32_t id, float x, float y, float w, float h, std::uint32_t rgba)
{
    const shvi_api* a = api();
    return SHVI_API_HAS(a, draw_image) && a->draw_image ? a->draw_image(id, x, y, w, h, rgba)
                                                        : SHVI_E_UNSUPPORTED;
}

inline int ped_create(std::uint64_t model, float x, float y, float z, float heading,
                      std::uint32_t timeout_ms, shvi_entity_ref* out)
{
    const shvi_api* a = api();
    return SHVI_API_HAS(a, ped_create) && a->ped_create
               ? a->ped_create(model, x, y, z, heading, timeout_ms, out)
               : SHVI_E_UNSUPPORTED;
}

inline void* game_image(std::size_t* size = nullptr)
{
    const shvi_api* a = api();
    if (SHVI_API_HAS(a, game_image) && a->game_image)
        return a->game_image(size);
    if (size)
        *size = 0;
    return nullptr;
}

inline void* game_find(const char* pattern, std::uint32_t* matches = nullptr)
{
    const shvi_api* a = api();
    if (SHVI_API_HAS(a, game_find) && a->game_find)
        return a->game_find(pattern, matches);
    if (matches)
        *matches = 0;
    return nullptr;
}

inline int game_call(void* function, std::uint32_t flags, const std::uint64_t* args,
                     std::uint32_t argc, std::uint64_t* ret = nullptr)
{
    const shvi_api* a = api();
    return SHVI_API_HAS(a, game_call) && a->game_call
               ? a->game_call(function, flags, args, argc, ret)
               : SHVI_E_UNSUPPORTED;
}

inline int game_hook(void* target, void* detour, void** original)
{
    const shvi_api* a = api();
    return SHVI_API_HAS(a, game_hook) && a->game_hook
               ? a->game_hook(SHVI_THIS_MODULE, target, detour, original)
               : SHVI_E_UNSUPPORTED;
}

inline int game_unhook(void* target)
{
    const shvi_api* a = api();
    return SHVI_API_HAS(a, game_unhook) && a->game_unhook ? a->game_unhook(target)
                                                          : SHVI_E_UNSUPPORTED;
}

} // namespace shvi
