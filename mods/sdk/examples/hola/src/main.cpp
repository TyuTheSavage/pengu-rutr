// SPDX-License-Identifier: MIT-0
// Hola: a greeting, then a banner at the top right for 300 frames, from a script.
#include <pengvin_mod.hpp>

static void hola() {
    pengvin::log("Hola started on the script thread");
    pengvin::notify("Hello from a native PengVIn mod");
    for (int frame = 0; frame < 300; ++frame) {
        pengvin::rect(.725f, .035f, .25f, .052f, 0x19122CEB);
        pengvin::rect(.725f, .035f, .002f, .052f, 0xFF5CB1FF);
        pengvin::text("PengVIn   /   Example mod", .85f, .047f, .02f, 0xFFFAFFFF, 1);
        if (!pengvin::wait(0))
            return;
    }
}

PENGVIN_SCRIPT(hola)
