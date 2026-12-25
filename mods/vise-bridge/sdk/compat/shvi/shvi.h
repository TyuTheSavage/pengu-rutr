#ifndef SHVI_H
#define SHVI_H

/*
 * VISE clean-room MIT compatibility header: ScriptHook-VI C ABI (1.0 - 1.14).
 *
 * Matches the binary layout of the host-provided shvi_api function table and
 * plugin entry points (shvi_plugin_load / shvi_plugin_unload).
 */

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "version.h"

#if !defined(SHVI_PLATFORM_WIN64) && !defined(SHVI_PLATFORM_PS5) && !defined(SHVI_PLATFORM_SIM)
#  if defined(__PROSPERO__) || defined(__PS5__)
#    define SHVI_PLATFORM_PS5 1
#  elif defined(_WIN64)
#    define SHVI_PLATFORM_WIN64 1
#  else
#    define SHVI_PLATFORM_SIM 1
#  endif
#endif

#if defined(SHVI_PLATFORM_WIN64)
#  define SHVI_PLATFORM_NAME "win64"
#elif defined(SHVI_PLATFORM_PS5)
#  define SHVI_PLATFORM_NAME "ps5"
#else
#  define SHVI_PLATFORM_NAME "sim"
#endif

#if defined(_MSC_VER)
#  define SHVI_INLINE static __inline
#else
#  define SHVI_INLINE static inline
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define SHVI_ABI_MAJOR 1
#define SHVI_ABI_MINOR 14

#define SHVI_OK              0
#define SHVI_E_INVALID_ARG  -1
#define SHVI_E_NOT_READY    -2
#define SHVI_E_BLOCKED      -3
#define SHVI_E_UNSUPPORTED  -4
#define SHVI_E_ABI_MISMATCH -5
#define SHVI_E_FAILED       -6

#define SHVI_INPUT_BLOCK_KEYBOARD 0x1u
#define SHVI_INPUT_BLOCK_PAD_NAV  0x2u

#define SHVI_CALL_SCRIPT_HEAP 0x1u
#define SHVI_CALL_MAX_ARGS    12u

typedef void (*shvi_script_fn)(void* user);
typedef void (*shvi_keyboard_fn)(uint32_t vk, int is_down, void* user);
typedef void (*shvi_tick_fn)(void* user);

typedef struct shvi_present_info {
    uint32_t struct_size;
    uint32_t width;
    uint32_t height;
    uint32_t format;
    void* swap_chain;
    void* device;
    void* queue;
    void* command_list;
    uint32_t back_buffer_index;
} shvi_present_info;

typedef void (*shvi_present_fn)(const shvi_present_info* info, void* user);

typedef struct shvi_entity_ref {
    uint64_t lo;
    uint64_t hi;
} shvi_entity_ref;

#define SHVI_ENTITY_PED     0u
#define SHVI_ENTITY_VEHICLE 1u
#define SHVI_ENTITY_OBJECT  2u
#define SHVI_ENTITY_PICKUP  3u

typedef struct shvi_api {
    /* Header */
    uint32_t size;
    uint16_t abi_major;
    uint16_t abi_minor;

    /* ABI 1.0 */
    void        (*log)(const char* message);
    const char* (*game_name)(void);
    uint32_t    (*game_build)(void);
    int         (*is_blocked)(void);

    int         (*script_register)(void* module, shvi_script_fn fn, void* user);
    void        (*module_unregister)(void* module);
    void        (*script_wait)(uint32_t ms);

    void        (*native_init)(uint64_t hash);
    void        (*native_push64)(uint64_t value);
    uint64_t*   (*native_call)(void);

    uint64_t*   (*global_ptr)(int32_t index);
    int         (*keyboard_register)(shvi_keyboard_fn fn, void* user);

    /* ABI 1.1 */
    int         (*tick_register)(void* module, shvi_tick_fn fn, void* user);

    /* ABI 1.2 */
    int         (*world_get_all)(uint32_t kind, shvi_entity_ref* out, int max);
    void*       (*entity_ptr)(const shvi_entity_ref* ref);

    /* ABI 1.3 */
    void*       (*static_ptr)(uint32_t program_hash, uint32_t module_hash, uint32_t field);

    /* ABI 1.4 */
    int         (*present_register)(shvi_present_fn fn, void* user);
    int         (*present_unregister)(shvi_present_fn fn, void* user);

    /* ABI 1.5 */
    int         (*native_exists)(uint64_t hash);

    /* ABI 1.6 */
    int         (*script_function_call)(uint32_t program_hash, uint32_t code_offset,
                                        const uint64_t* args, uint32_t argc,
                                        uint64_t* ret, uint32_t retc);

    /* ABI 1.7 */
    int         (*script_object_pin)(uint64_t object, uint64_t* pin);
    int         (*script_object_unpin)(uint64_t pin);

    /* ABI 1.8 */
    int         (*hud_subtitle_show)(const char* text, int32_t duration_ms);
    int         (*hud_subtitle_clear)(void);
    int         (*hud_help_show)(const char* text, int32_t duration_ms, uint64_t* id);
    int         (*hud_help_clear)(uint64_t id);

    /* ABI 1.9 */
    int         (*script_context_enter)(uint32_t program);
    int         (*script_context_leave)(void);
    int         (*script_native_task)(uint64_t native, uint64_t task_type,
                                      const uint64_t* args, uint32_t argc,
                                      uint64_t* task);
    int         (*script_task_is_completed)(uint64_t task, int32_t* done);

    /* ABI 1.10 */
    int         (*script_owner_tick)(void);

    /* ABI 1.11 */
    int         (*input_block)(uint32_t flags);
    int         (*notify)(const char* utf8, int32_t duration_ms);
    int         (*texture_load)(void* module, const char* utf8_path, uint32_t* id);
    int         (*draw_image)(uint32_t id, float x, float y, float w, float h, uint32_t rgba);

    /* ABI 1.12 */
    int         (*ped_create)(uint64_t model, float x, float y, float z, float heading,
                              uint32_t timeout_ms, shvi_entity_ref* out);

    /* ABI 1.13 */
    void*       (*game_image)(size_t* size);

    /* ABI 1.14 */
    void*       (*game_find)(const char* pattern, uint32_t* matches);
    int         (*game_call)(void* function, uint32_t flags, const uint64_t* args,
                             uint32_t argc, uint64_t* ret);
    int         (*game_hook)(void* module, void* target, void* detour, void** original);
    int         (*game_unhook)(void* target);
} shvi_api;

#if defined(_WIN32)
#  define SHVI_PLUGIN_EXPORT __declspec(dllexport)
#else
#  define SHVI_PLUGIN_EXPORT __attribute__((visibility("default")))
#endif

typedef int  (*shvi_plugin_load_fn)(const shvi_api* api);
typedef void (*shvi_plugin_unload_fn)(void);

SHVI_INLINE uint64_t shvi_f2u(float f)
{
    uint32_t bits = 0;
    memcpy(&bits, &f, sizeof(bits));
    return (uint64_t)bits;
}

SHVI_INLINE float shvi_u2f(uint64_t u)
{
    uint32_t bits = (uint32_t)u;
    float f = 0.0f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

SHVI_INLINE uint64_t shvi_p2u(const void* ptr)
{
    return (uint64_t)(uintptr_t)ptr;
}

#define SHVI_ENGINE_HASH_TAG 0x5649000000000000ULL

SHVI_INLINE uint64_t shvi_engine_hash(const char* text)
{
    uint32_t hash = 0;
    int quoted = 0;
    if (!text)
        return SHVI_ENGINE_HASH_TAG;
    if (*text == '"') {
        quoted = 1;
        ++text;
    }
    for (; *text && !(quoted && *text == '"'); ++text) {
        char ch = *text;
        if (ch >= 'A' && ch <= 'Z')
            ch = (char)(ch - 'A' + 'a');
        else if (ch == '\\')
            ch = '/';
        hash += (uint8_t)ch;
        hash += (hash << 10);
        hash ^= (hash >> 6);
    }
    hash += (hash << 3);
    hash ^= (hash >> 11);
    hash += (hash << 15);
    return SHVI_ENGINE_HASH_TAG | (uint64_t)hash;
}

#define SHVI_API_HAS(api, field) \
    ((api) != NULL && (api)->size >= offsetof(shvi_api, field) + sizeof(((shvi_api*)0)->field))

SHVI_INLINE int shvi_api_compatible(const shvi_api* api)
{
    return api != NULL && api->abi_major == SHVI_ABI_MAJOR && api->size >= sizeof(shvi_api);
}

#if defined(_MSC_VER)
__declspec(selectany) char shvi_module_anchor = 0;
#else
__attribute__((weak, visibility("hidden"))) char shvi_module_anchor = 0;
#endif

#define SHVI_THIS_MODULE ((void*)&shvi_module_anchor)

#ifdef __cplusplus
}
#endif

#endif /* SHVI_H */
