#ifndef VISE_COMPAT_VICEHOOK_MAIN_H
#define VISE_COMPAT_VICEHOOK_MAIN_H

/*
 * VISE clean-room MIT compatibility header: ViceHook.dll C ABI declarations.
 *
 * Plugins targeting ViceHook link against ViceHook.lib (importing ViceHook.dll)
 * and register script fibers and keyboard callbacks from DllMain.
 */

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
typedef void* HMODULE;
typedef unsigned int DWORD;
typedef unsigned short WORD;
typedef unsigned char BYTE;
typedef short SHORT;
#endif

#ifdef __cplusplus
#  include <cstdint>
#else
#  include <stdint.h>
#  include <stdbool.h>
#endif

#include "types.h"

#ifdef __cplusplus
#  define VH_EXTERN_C extern "C"
#else
#  define VH_EXTERN_C
#endif

#if defined(_WIN32)
#  ifdef VICEHOOK_BUILDING
#    define VH_API VH_EXTERN_C __declspec(dllexport)
#  else
#    define VH_API VH_EXTERN_C __declspec(dllimport)
#  endif
#else
#  define VH_API VH_EXTERN_C __attribute__((visibility("default")))
#endif

/* Cooperative script fibers */
VH_API void scriptRegister(HMODULE module, void (*main)(void));
VH_API void scriptRegisterAdditionalThread(HMODULE module, void (*main)(void));
VH_API void scriptUnregister(HMODULE module);
VH_API void scriptWait(DWORD ms);

#ifndef WAIT
#  define WAIT(ms) scriptWait(ms)
#endif

/* 64-bit native invocation */
VH_API void nativeInit(uint64_t id);
VH_API void nativePush64(uint64_t cell);
VH_API uint64_t* nativeCall(void);
VH_API BOOL nativeExists(uint64_t id);

/* Keyboard and controller input */
typedef void (*KeyboardHandler)(
    DWORD key,
    WORD repeats,
    BYTE scanCode,
    BOOL isExtended,
    BOOL isWithAlt,
    BOOL wasDownBefore,
    BOOL isUpNow);

VH_API void keyboardHandlerRegister(KeyboardHandler handler);
VH_API void keyboardHandlerUnregister(KeyboardHandler handler);

#define VH_BLOCK_KEYBOARD 1u
#define VH_BLOCK_PAD_NAV  2u
VH_API void blockGameInput(uint32_t what);
VH_API void blockGameKey(int vk);

typedef struct VhPad {
    WORD buttons;
    BYTE leftTrigger;
    BYTE rightTrigger;
    SHORT thumbLX;
    SHORT thumbLY;
    SHORT thumbRX;
    SHORT thumbRY;
} VhPad;

VH_API BOOL getPadState(VhPad* out);

/* 2D overlay drawing (0..1 normalized coordinates, 0xRRGGBBAA color) */
VH_API void drawRect(float x, float y, float w, float h, uint32_t rgba);
VH_API void drawText(const char* utf8, float x, float y, float size, uint32_t rgba, int align);
VH_API int createTexture(const char* utf8Path);
VH_API void drawImage(int texture, float x, float y, float w, float h, float opacity);
VH_API void showNotification(const char* utf8);

/* Overlay extensions (ViceHook larp-support branch and Leonida Undead's ViceHook).
 * drawTextFont fonts: 0 Segoe UI semibold (drawText's), 1 Impact, 2 Bahnschrift bold
 * condensed, 3 Bahnschrift semibold semi-condensed, 4 Bahnschrift light, 5 Georgia. */
VH_API void drawTextFont(const char* utf8, float x, float y, float size, uint32_t rgba, int align, int font);
/* Filled polygon, n (3..64) points as x, y pairs in 0..1 of the window. */
VH_API void drawPoly(const float* xy, int n, uint32_t rgba);
/* Line in 0..1 of the window; width in 0..1 of the window's height. */
VH_API void drawLine(float x1, float y1, float x2, float y2, float width, uint32_t rgba);
/* What is drawn up to endMask shows only through the w x h (at most 512 x 512)
 * opacity grid (rows from the top, 0 hidden, 255 shown) stretched over the window. */
VH_API void beginMask(const uint8_t* alpha, int w, int h);
VH_API void endMask(void);
/* Adds the picture's light to what is under it (black adds nothing), its colour
 * multiplied by tint's rgb; tint's low byte is the strength, 128 = as is. */
VH_API void drawImageAdd(int texture, float x, float y, float w, float h, uint32_t tint);
/* Decodes textures ahead of time, so the first frame that draws them doesn't wait. */
VH_API void preloadTextures(const int* ids, int n);
/* Frees a texture's decoded pixels; it is decoded again if drawn later. */
VH_API void releaseTexture(int texture);

/* World spawning and weapon helpers */
VH_API BOOL spawnObject(uint64_t modelKey, Vector3 pos, Object* out);
VH_API BOOL spawnVehicle(uint64_t modelKey, Vector3 pos, float heading, Vehicle* out);
VH_API BOOL spawnPed(uint64_t modelKey, Vector3 pos, float heading, Ped* out);
VH_API BOOL giveWeapon(Ped ped, uint32_t weaponKey);
VH_API int getVehicleParts(Vehicle vehicle, uint32_t* out, int cap);
VH_API BOOL addVehiclePart(Vehicle vehicle, uint32_t part);
VH_API BOOL removeVehiclePart(Vehicle vehicle, uint32_t part);

/* Story helpers */
VH_API BOOL addStoryCash(void);
VH_API int flowRun(const char* line, char* out, int cap);
VH_API uint32_t holdGameSaves(DWORD ms);
VH_API void dropHeldSaves(uint32_t bits);
VH_API int autosaveRunning(void);

/* Host metadata and logging */
VH_API uint32_t getGameVersion(void);
VH_API int getGameBuildName(char* out, int cap);
VH_API bool gameStoryKnown(void);
VH_API uint32_t getHookVersion(void);
VH_API void logLine(const char* utf8);
VH_API void* getGameBase(void);
VH_API int getNativeCount(void);
VH_API int getLayerName(char* out, int cap);
VH_API int getLogPath(char* out, int cap);
VH_API int getPatterns(char* out, int cap);
VH_API int getHookBuild(char* out, int cap);

/* Plugin inventory and deferred reload */
VH_API void pluginsReload(void);
VH_API int getPluginCount(void);
VH_API int getPluginInfo(int index, char* name, int cap, uint32_t* error);
VH_API void requestPluginReload(void);

/* Host hotkeys and diagnostics */
#define VH_KEY_CONSOLE 0
#define VH_KEY_RELOAD  1
#define VH_KEY_COUNT   2
VH_API int getHookKey(int which);
VH_API BOOL setHookKey(int which, int vk);
VH_API void setPerfLog(BOOL on);
VH_API BOOL gameInView(void);

/* Optional plugin export: extern "C" __declspec(dllexport) void ViceHookOnLoad(void);
 * Called outside the loader lock. Register a script fiber for native calls. */

#endif /* VISE_COMPAT_VICEHOOK_MAIN_H */
