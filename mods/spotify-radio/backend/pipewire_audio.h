// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "controller.h"
#include <memory>
#include <atomic>
#include <string>
#include <filesystem>
#include "SpatialParameters.h"
namespace radio {
struct AudioConfig {
    spotify_radio::SpatialParameters spatial;
    std::filesystem::path dataDir;
    // Only the game's slider controls cabin/headphone gain. Keep the relative
    // exterior attenuation, without the former private radio-volume multiplier.
    AudioConfig() {
        spatial.interior=1.f; spatial.exterior=.55f/.65f;
        // Normalize the full-level capture to the native stations' measured
        // programme level before applying the game slider and spatial effects.
        spatial.targetRms=.05f; spatial.minNormalizationGain=.1f;
    }
};
struct AudioStats {
    uint64_t captured{}, rendered{}, underruns{}, overruns{};
    uint32_t routed{};
    std::string status;
};
// All public methods called by the desktop worker only. PipeWire callbacks own
// graph state under its thread-loop lock; realtime processing never takes it.
class PipeWireAudio {
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    explicit PipeWireAudio(const AudioConfig&, sr_output, const std::atomic<bool> *emergencyMute = nullptr, const std::atomic<bool> *hostPaused = nullptr);
    ~PipeWireAudio();
    PipeWireAudio(const PipeWireAudio&) = delete;
    void update(MixState);
    AudioStats service(uint32_t playerPid);
};
}
