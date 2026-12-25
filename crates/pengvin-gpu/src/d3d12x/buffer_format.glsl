#ifndef PENGVIN_BUFFER_FORMAT
#define PENGVIN_BUFFER_FORMAT

uint bufferFormat(uint word) {
    uint own = bitfieldExtract(word, 12, 7);
    bool console = (word & 0x1000000u) != 0u;
    return console || own < 30u ? own : own + (own >= 34u ? 14u : own >= 31u ? 12u : 6u);
}

#endif
