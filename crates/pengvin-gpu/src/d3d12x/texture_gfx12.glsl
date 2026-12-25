// A slot holds a T# in the card's own layout, which keeps the base level in word 1.
uint baseLevelGfx12(uvec4 lo) {
    return bitfieldExtract(lo.y, 25, 5);
}
