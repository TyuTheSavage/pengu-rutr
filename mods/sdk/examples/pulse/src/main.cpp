// SPDX-License-Identifier: MIT-0
// Pulse: a greeting when the title starts, then a log line every 30 seconds.
#include <pengvin_mod.hpp>

static uint32_t pulse() {
    static bool first = true;
    if (first) {
        pengvin::notify("Pulse  /  Running on the script thread");
        first = false;
    }
    pengvin::log("[Pulse] tick");
    return 30000;
}

PENGVIN_TICK(pulse)
