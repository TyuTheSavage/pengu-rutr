// Images of small floats round towards zero as well.
vec3 packable(vec3 v) {
    v = min(v, vec3(64512.0));
    precise vec3 scaled = v * vec3(131073.0, 131073.0, 262145.0), rest = scaled - v, rounded = scaled - rest;
    return rounded;
}
