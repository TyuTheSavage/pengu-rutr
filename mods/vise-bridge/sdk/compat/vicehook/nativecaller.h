#pragma once

/*
 * VISE clean-room MIT compatibility header: ViceHook C++ typed native invoker.
 */

#include "main.h"

#include <cstdint>
#include <cstring>
#include <type_traits>

namespace vh {

template <typename T>
inline void push(const T& value) noexcept
{
    static_assert(sizeof(T) <= 16, "ViceHook native arguments fit in at most two 8-byte cells");
    if constexpr (std::is_same_v<T, bool>) {
        nativePush64(value ? 1ull : 0ull);
    } else if constexpr (sizeof(T) <= 8) {
        uint64_t cell = 0;
        std::memcpy(&cell, &value, sizeof(T));
        nativePush64(cell);
    } else {
        uint64_t cells[2] = {0, 0};
        std::memcpy(cells, &value, sizeof(T));
        nativePush64(cells[0]);
        nativePush64(cells[1]);
    }
}

template <typename ReturnType = void, typename... Args>
inline ReturnType invoke(uint64_t id, Args... args)
{
    nativeInit(id);
    (push(args), ...);
    uint64_t* result = nativeCall();
    if constexpr (!std::is_void_v<ReturnType>) {
        ReturnType out{};
        if (result) {
            if constexpr (std::is_same_v<ReturnType, bool>) {
                out = (result[0] & 0xFFu) != 0u;
            } else {
                static_assert(std::is_trivially_copyable_v<ReturnType> && sizeof(ReturnType) <= 128);
                std::memcpy(&out, result, sizeof(ReturnType));
            }
        }
        return out;
    }
}

} // namespace vh
