// C interface to preset M (MModel + GameUpscalerM) for hosts that cannot use the C++ classes, such as a Rust
// translation layer that dlopens libd4r_engine.so. The conventions are game_m.h's: the caller owns the device and the
// command buffer, every call records into it without submitting or waiting, and frames execute in recording order.
#pragma once
#include <vulkan/vulkan.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define D4R_M_ABI_VERSION 1u

typedef struct D4rMModel D4rMModel;
typedef struct D4rMUpscaler D4rMUpscaler;

// GameImage: a null view selects the adapter's copy or conversion path, which needs only TRANSFER_SRC (inputs) or
// TRANSFER_DST (output) usage. A view must stay alive until the upscaler is destroyed.
typedef struct D4rMImage {
    VkImage image;
    VkImageView view;
    VkFormat format;
    VkImageLayout layout;
    VkImageAspectFlags aspect; // 0 is read as COLOR; DEPTH for a D32 depth image
    uint32_t x, y;             // origin of the used rectangle
} D4rMImage;

// GameFrameM. Booleans are 0 or 1.
typedef struct D4rMFrame {
    D4rMImage color, depth, motion, output;
    float jitter[2];          // render pixels, NGX's Jitter.Offset
    float motionToRender[2];  // (motion texel + motionOffset) * this = render pixels (NGX's MV.Scale)
    float motionOffset[2];    // jittered vectors (MVJittered): (jitter - previous jitter) / motionToRender, else 0
    uint32_t renderWidth, renderHeight; // 0 selects the upscaler's capacity
    uint32_t reset;
    uint32_t depthInverted;
    uint32_t displayMotion;   // output-sized vectors; needs D4R_M_MODEL_DISPLAY_MOTION
} D4rMFrame;

// d4r_m_model_flags
#define D4R_M_MODEL_RGB10_OUTPUT 1u
#define D4R_M_MODEL_DYNAMIC_RESOLUTION 2u
#define D4R_M_MODEL_DISPLAY_MOTION 4u
#define D4R_M_MODEL_DOT2 8u
#define D4R_M_MODEL_PRESET_L 16u

uint32_t d4r_m_abi_version(void);

// Every function returning a string returns null on success, else the reason (the C++ exception's message), valid
// on the calling thread until its next call into this interface.

// Loads the model directory (compile_m.py's output) and compiles its pipelines. dot2: the stages for GPUs without
// FP8 cooperative matrices. The device must enable what runtime.h lists for the chosen stages.
const char* d4r_m_model_create(VkPhysicalDevice physical, VkDevice device, const char* directory, uint32_t dot2,
                               D4rMModel** model);
uint32_t d4r_m_model_flags(const D4rMModel* model);
// Only after every upscaler made from it is destroyed.
void d4r_m_model_destroy(D4rMModel* model);

// Render capacity at most the output size; frames may render smaller (dynamic-resolution models).
const char* d4r_m_upscaler_create(D4rMModel* model, VkPhysicalDevice physical, VkDevice device, uint32_t outputWidth,
                                  uint32_t outputHeight, uint32_t maxRenderWidth, uint32_t maxRenderHeight,
                                  D4rMUpscaler** upscaler);
// The whole frame: the model's upload and history clearing on first use, input copies, network, output. Callers
// serialize calls on one upscaler and on upscalers sharing a model.
const char* d4r_m_upscaler_record(D4rMUpscaler* upscaler, VkCommandBuffer command, const D4rMFrame* frame);
// Only once every recorded frame has completed on the GPU.
void d4r_m_upscaler_destroy(D4rMUpscaler* upscaler);

#ifdef __cplusplus
}
#endif
