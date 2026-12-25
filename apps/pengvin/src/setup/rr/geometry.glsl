layout(push_constant) uniform Constants {
    vec4 projection;
    vec4 previousX;
    vec4 previousY;
    vec4 previousZ;
    vec4 right;
    vec4 up;
    vec4 forward;
    uint pattern;
    uint restarted;
#ifdef MORE_CONSTANTS
    MORE_CONSTANTS
#endif
};

uint octahedronBits(vec4 material) {
    uvec3 bytes = uvec3(round(material.gba * 255.0));
    return bytes.x | (bytes.y << 8) | (bytes.z << 16);
}

// How much a surface shows its own rays, which the filter would blur, instead of the filter's light.
float mirror(float roughness) { return 1.0 - smoothstep(0.02, 0.08, roughness); }

vec2 octahedron(uint bits) {
    return vec2(bits & 4095u, bits >> 12) / 4095.0;
}

vec2 octahedron(vec4 material) {
    return octahedron(octahedronBits(material));
}

vec3 direction(vec2 octahedral) {
    vec2 xy = octahedral * 2.0 - 1.0;
    vec3 n = vec3(xy, 1.0 - abs(xy.x) - abs(xy.y));
    n.xy += mix(vec2(1.0), vec2(-1.0), greaterThanEqual(xy, vec2(0.0))) * max(-n.z, 0.0);
    return normalize(n);
}

float inverseZ(float deviceDepth) {
    return (deviceDepth - projection.z) / projection.w;
}

vec3 viewRay(vec2 uv) {
    vec2 clip = (uv * 2.0 - 1.0) * vec2(1.0, -1.0);
    return clip.x * right.xyz + clip.y * up.xyz + forward.xyz;
}

vec2 steady(vec2 uv, float z) {
    vec4 point = vec4((uv * 2.0 - 1.0) * vec2(1.0, -1.0) * projection.xy * z, z, 1.0);
    return vec2(dot(previousX, point), dot(previousY, point)) / dot(previousZ, point) * vec2(0.5, -0.5) + 0.5 - uv;
}

vec3 sight(vec2 uv) { return vec3((uv * 2.0 - 1.0) * vec2(1.0, -1.0) * projection.xy, 1.0); }

// Where a point that stands still was in the last frame.
vec3 earlier(vec3 place) {
    vec4 point = vec4(place, 1.0);
    return vec3(vec2(dot(previousX, point), dot(previousY, point)) * projection.xy, dot(previousZ, point));
}

// The same for a direction in the world, as the camera saw it.
vec3 facedBefore(vec3 normal) {
    vec3 now = vec3(dot(normal, right.xyz) / projection.x, dot(normal, up.xyz) / projection.y, dot(normal, forward.xyz));
    return vec3(vec2(dot(previousX.xyz, now), dot(previousY.xyz, now)) * projection.xy, dot(previousZ.xyz, now));
}

// How far what a surface shows moved on the screen. Its picture lies behind the surface: a flat one mirrors its own way,
// and a bent one, whose picture is nearly on it, takes it along. The last is how far away the surface was there.
vec2 shownMoved(vec2 uv, float z, vec3 was, vec3 normal, float beyond, float flatness, out float then) {
    vec3 ray = sight(uv), own = earlier(ray * z) - was;
    vec3 facing = facedBefore(normal);
    vec3 picture = earlier(ray * (z + beyond / length(ray))) - own + flatness * (own - 2.0 * dot(facing, own) * facing);
    if (picture.z <= 0.01) picture = was;
    vec3 there = vec3(picture.xy / picture.z, 1.0);
    float before = dot(facing, was) / was.z, after = dot(facing, there);
    then = was.z * (before * after > 0.0 ? clamp(before / after, 0.5, 2.0) : 1.0);
    return there.xy / projection.xy * vec2(0.5, -0.5) + 0.5 - uv;
}

// Two directions along a surface.
void along(vec3 normal, out vec3 a, out vec3 b) {
    float way = normal.z < 0.0 ? -1.0 : 1.0, c = -1.0 / (way + normal.z), d = normal.x * normal.y * c;
    a = vec3(1.0 + way * normal.x * normal.x * c, way * d, -way * normal.x);
    b = vec3(d, way + normal.y * normal.y * c, -normal.y);
}

// Where on itself a surface showed in the last frame what it shows at a point now: there its normal lay halfway between the
// ways to the camera and to `thing`. `bend` is how the normal turns along the two directions of the surface.
vec3 shownFrom(vec3 was, vec3 thing, vec3 normal, vec3 a, vec3 b, vec3 bend) {
    vec2 moved = vec2(0.0);
    for (int i = 0; i < 2; ++i) {
        vec3 at = was + moved.x * a + moved.y * b, way = thing - at;
        float far = max(length(way), 1e-3), near = length(at);
        vec3 there = way / far, back = -at / near, middle = there + back;
        float facing = dot(middle, normal);
        if (facing < 0.02) return was;
        vec2 l = vec2(dot(there, a), dot(there, b)), v = vec2(dot(back, a), dot(back, b));
        vec3 turn = (vec3(1.0 - l.x * l.x, -l.x * l.y, 1.0 - l.y * l.y) / far + vec3(1.0 - v.x * v.x, -v.x * v.y, 1.0 - v.y * v.y) / near) / facing + bend;
        vec2 miss = (l + v) / facing - vec2(dot(bend.xy, moved), dot(bend.yz, moved));
        float area = turn.x * turn.z - turn.y * turn.y;
        // Hollow, it gathers what it shows in one place.
        if (turn.x + turn.z <= 0.0 || area < 1e-2 * (turn.x + turn.z) * (turn.x + turn.z)) return was;
        moved += vec2(turn.z * miss.x - turn.y * miss.y, turn.x * miss.y - turn.y * miss.x) / area;
    }
    vec3 at = was + moved.x * a + moved.y * b;
    return at.z > 0.01 ? at : was;
}

struct Point {
    float inverseDepth;
    vec3 ray;
    vec3 normal;
};

bool sameSurface(Point a, float inverseDepth, vec3 ray) {
    if (inverseDepth <= 0.0) return false;
    float reach = 0.02 * a.inverseDepth;
    if (abs(a.inverseDepth - inverseDepth) <= reach) return true;
    float own = dot(a.normal, a.ray), other = dot(a.normal, ray);
    return own * other > 0.0 && abs(a.inverseDepth * other - inverseDepth * own) <= reach * abs(other);
}
