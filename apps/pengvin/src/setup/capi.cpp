#include "capi.h"
#include "game_m.h"

#include <exception>
#include <memory>
#include <stdexcept>
#include <string>

struct D4rMModel {
    std::unique_ptr<d4r::MModel> model;
};
struct D4rMUpscaler {
    std::unique_ptr<d4r::GameUpscalerM> upscaler;
};

namespace {
thread_local std::string lastError;

template <class F>
const char* guarded(F&& body) {
    try {
        body();
        return nullptr;
    } catch (const std::exception& error) {
        lastError = error.what();
    } catch (...) {
        lastError = "unknown C++ exception";
    }
    return lastError.c_str();
}

d4r::GameImage image(const D4rMImage& from) {
    d4r::GameImage to;
    to.image = from.image;
    to.view = from.view;
    to.format = from.format;
    to.layout = from.layout;
    to.aspect = from.aspect ? from.aspect : VkImageAspectFlags(VK_IMAGE_ASPECT_COLOR_BIT);
    to.x = from.x;
    to.y = from.y;
    return to;
}
} // namespace

extern "C" {

uint32_t d4r_m_abi_version(void) { return D4R_M_ABI_VERSION; }

const char* d4r_m_model_create(VkPhysicalDevice physical, VkDevice device, const char* directory, uint32_t dot2,
                               D4rMModel** model) {
    return guarded([&] {
        if (!model || !directory) throw std::runtime_error("d4r_m_model_create: null argument");
        *model = nullptr;
        auto made = std::make_unique<D4rMModel>();
        made->model = std::make_unique<d4r::MModel>(physical, device, directory, VK_NULL_HANDLE, dot2 != 0);
        *model = made.release();
    });
}

uint32_t d4r_m_model_flags(const D4rMModel* model) {
    if (!model || !model->model) return 0;
    const d4r::MModel& m = *model->model;
    return (m.hasRgb10Output() ? D4R_M_MODEL_RGB10_OUTPUT : 0) |
           (m.hasDynamicResolution() ? D4R_M_MODEL_DYNAMIC_RESOLUTION : 0) |
           (m.hasDisplayMotion() ? D4R_M_MODEL_DISPLAY_MOTION : 0) | (m.dot2Network() ? D4R_M_MODEL_DOT2 : 0) |
           (m.isPresetL() ? D4R_M_MODEL_PRESET_L : 0);
}

void d4r_m_model_destroy(D4rMModel* model) { delete model; }

const char* d4r_m_upscaler_create(D4rMModel* model, VkPhysicalDevice physical, VkDevice device, uint32_t outputWidth,
                                  uint32_t outputHeight, uint32_t maxRenderWidth, uint32_t maxRenderHeight,
                                  D4rMUpscaler** upscaler) {
    return guarded([&] {
        if (!model || !model->model || !upscaler) throw std::runtime_error("d4r_m_upscaler_create: null argument");
        *upscaler = nullptr;
        if (maxRenderWidth < 64 || maxRenderHeight < 64 || maxRenderWidth > outputWidth || maxRenderHeight > outputHeight)
            throw std::runtime_error("render capacity " + std::to_string(maxRenderWidth) + "x" + std::to_string(maxRenderHeight) +
                                     " is below 64 or beyond the output " + std::to_string(outputWidth) + "x" +
                                     std::to_string(outputHeight));
        auto made = std::make_unique<D4rMUpscaler>();
        made->upscaler = std::make_unique<d4r::GameUpscalerM>(*model->model, physical, device, outputWidth, outputHeight,
                                                              maxRenderWidth, maxRenderHeight);
        *upscaler = made.release();
    });
}

const char* d4r_m_upscaler_record(D4rMUpscaler* upscaler, VkCommandBuffer command, const D4rMFrame* frame) {
    return guarded([&] {
        if (!upscaler || !upscaler->upscaler || !frame || !command)
            throw std::runtime_error("d4r_m_upscaler_record: null argument");
        d4r::GameFrameM game;
        game.color = image(frame->color);
        game.depth = image(frame->depth);
        game.motion = image(frame->motion);
        game.output = image(frame->output);
        for (int i = 0; i < 2; ++i) {
            game.jitter[i] = frame->jitter[i];
            game.motionToRender[i] = frame->motionToRender[i];
            game.motionOffset[i] = frame->motionOffset[i];
        }
        game.renderWidth = frame->renderWidth;
        game.renderHeight = frame->renderHeight;
        game.reset = frame->reset != 0;
        game.depthInverted = frame->depthInverted != 0;
        game.displayMotion = frame->displayMotion != 0;
        upscaler->upscaler->record(command, game);
    });
}

void d4r_m_upscaler_destroy(D4rMUpscaler* upscaler) { delete upscaler; }

} // extern "C"
