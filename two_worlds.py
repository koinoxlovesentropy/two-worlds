#!/usr/bin/env python3
"""Two worlds: two Earths drift together, two mountains touch, and both planets start again as one spiral.

A 16 s seamless loop (9:16, 1080x1920, 60 fps) in pixel art. Python, numpy and GLSL through
moderngl, no 3D engine. The planets and the mountains are real: NASA imagery and elevation data.

  1. Approach - two Earths, a thin line of light between them, and a dive into the clouds.
  2. Ground   - a city by the water. A second mountain comes down from the sky, upside down.
  3. Touch    - the peaks meet, the light opens like a window and the crust cracks into plates.
  4. Return   - the pieces swirl around one bright core, it splits in two and both worlds close again.

  python two_worlds.py                              # live preview
  python two_worlds.py --snap 0,6,9.8 --out snaps
  python two_worlds.py --video two_worlds.mp4       # needs ffmpeg
"""
import argparse
import math
import os
import subprocess
import time

import moderngl
import numpy as np
import pygame

W, H, FPS, CELL = 1080, 1920, 60, 4
GW, GH = W // CELL, H // CELL                   # everything ends up on a 270x480 grid
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

FRAMES = 960                                    # the film, 16 s
TOUCH = 435                                     # the peaks meet, 7.25 s
OPEN = 62                                       # frames the window of light needs to open
EVENTS, KISS = 840, 450                         # the same loop and the same moment on the clock of the events, see clock()

SPIN, DAY = 1., 8.                              # the spiral in radians per second, the planets in degrees per second
N = 300                                         # plates per world
ROCKS = 2200


def ease(a, b, x):
    k = np.clip((x - a) / (b - a), 0, 1)
    return k * k * k * (k * (k * 6 - 15) + 10)


def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


AXIS = unit((.34, .80, .50))                    # the spiral turns around this
PAIR = np.array(((-.17, -1.035, 0.), (.17, 1.030, -.12)))       # the two worlds in the first frame


def hermite(f, keys):
    """smooth curve through (frame, value, slope per frame)"""
    for (a, p, u), (b, q, v) in zip(keys, keys[1:]):
        if f <= b or b == keys[-1][0]:
            k, h = (f - a) / (b - a), b - a
            p, q, u, v = map(np.asarray, (p, q, u, v))
            return ((2 * k**3 - 3 * k * k + 1) * p + (k**3 - 2 * k * k + k) * h * u
                    + (3 * k * k - 2 * k**3) * q + (k**3 - k * k) * h * v)


def clock(f):
    """Frame of the film -> frame of the events. The ground scene runs shorter, the spiral longer than it was timed."""
    if f <= 97:
        return f
    if f <= TOUCH:
        return 97 + (f - 97) * (KISS - 97) / (TOUCH - 97)
    return float(hermite(f, ((TOUCH, KISS, .85), (540, 530, .72), (700, 652, .74), (770, 698, .62), (FRAMES, EVENTS, 1.))))


# ---- rotations

def slerp(a, b, k):
    a, b = unit(a), unit(b)
    w = math.acos(np.clip(a @ b, -1, 1))
    return a if w < 1e-5 else (math.sin((1 - k) * w) * a + math.sin(k * w) * b) / math.sin(w)


def quat(axis, ang):
    ang = np.asarray(ang, float)
    return np.concatenate([unit(axis) * np.sin(ang / 2)[..., None], np.cos(ang / 2)[..., None]], -1)


def qmul(a, b):
    v = a[..., 3:] * b[..., :3] + b[..., 3:] * a[..., :3] + np.cross(a[..., :3], b[..., :3])
    return np.concatenate([v, a[..., 3:] * b[..., 3:] - (a[..., :3] * b[..., :3]).sum(-1, keepdims=True)], -1)


def qmat(m):
    """matrix -> quaternion"""
    w, v = np.linalg.eig(m)
    a = np.real(v[:, np.argmin(abs(w - 1))])
    s = np.array((m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]))
    return quat(a, math.atan2(s @ a, np.trace(m) - 1))


def turn(q, v):
    return v + 2 * np.cross(q[..., :3], np.cross(q[..., :3], v) + q[..., 3:] * v)


def qmix(a, b, k, sign):
    b = b * sign[:, None]
    w = np.arccos(np.clip((a * b).sum(1), -1, 1))
    s = np.sin(w)
    ok = s > 1e-4
    p = np.where(ok, np.sin((1 - k) * w) / np.where(ok, s, 1), 1 - k)
    r = np.where(ok, np.sin(k * w) / np.where(ok, s, 1), k)
    return unit(a * p[:, None] + b * r[:, None])


def facing(lat, lon, view, up, roll=0.):
    """Matrix that turns a planet until (lat, lon) looks along `view`, north close to `up`."""
    la, lo = np.radians(lat), np.radians(lon)
    q = np.array((np.cos(la) * np.sin(lo), np.sin(la), np.cos(la) * np.cos(lo)))
    e = unit(np.cross((0, 1, 0), q))
    n = np.cross(q, e)
    v = unit(view)
    r = unit(np.cross(up, v))
    u = np.cross(v, r)
    c, s = np.cos(np.radians(roll)), np.sin(np.radians(roll))
    r, u = c * r + s * u, -s * r + c * u
    return np.stack([e, n, q], 1) @ np.stack([r, u, v])


def orbit(eye, deg):
    a = math.radians(deg)
    x, y, z = eye
    return np.array((x * math.cos(a) + z * math.sin(a), y, z * math.cos(a) - x * math.sin(a)))


class Cam:
    """f is the focal length in pixels, `up` moves the middle of the picture up by some pixels."""

    def __init__(self, eye, at, f, roll=0., up=0., near=.01, far=200.):
        self.eye, self.f, self.up = np.array(eye, float), f, up
        z = unit(np.array(at, float) - self.eye)
        x = unit(np.cross(z, (0, 1., 0)))
        y = np.cross(x, z)
        c, s = np.cos(np.radians(roll)), np.sin(np.radians(roll))
        self.x, self.y, self.z = c * x + s * y, -s * x + c * y, z
        v = np.eye(4)
        v[0, :3], v[1, :3], v[2, :3] = self.x, self.y, -z
        v[:3, 3] = -v[:3, :3] @ self.eye
        p = np.array([[2 * f / W, 0, 0, 0], [0, 2 * f / H, 0, 0],
                      [0, 0, -(far + near) / (far - near), -2 * far * near / (far - near)], [0, 0, -1, 0]])
        m = np.eye(4)
        m[1, 3] = 2 * up / H
        self.vp = (m @ (p @ v).astype("f4")).T.astype("f4")

    def uniforms(self):
        return dict(eye=tuple(self.eye), cx=tuple(self.x), cy=tuple(self.y), cz=tuple(self.z), F=float(self.f),
                    VP=self.vp, shy=float(self.up))

    def cell(self, p):
        """point in the world -> cell of the grid and depth"""
        e = np.asarray(p, float) - self.eye
        z = e @ self.z
        s = np.where(abs(z) < 1e-6, 1e-6, z)
        return np.stack([(e @ self.x / s * self.f + W / 2) / CELL, (e @ self.y / s * self.f + H / 2 + self.up) / CELL, z], -1)


# ---- the crust: a sphere broken into plates that fit together

def wobble(p, f, seed):
    """smooth noise that only depends on the place, so the shared edge of two plates bends the same way"""
    g = np.random.default_rng(seed)
    out = np.zeros_like(p)
    for k in range(7):
        w = g.normal(0, 1, (3, 3)) * f * 1.55 ** k
        out += np.sin(p @ w.T + g.uniform(0, 6.28, 3)) * .62 ** k
    return out


def shell(n, seed, deep=.80, seg=56, rings=9, walls=6, near0=.45):
    """Plates that get smaller towards +Y, where the worlds touch. Each one has a top, broken sides and a hot bottom.

    Returns vertices (place, direction on the map, depth, plate), triangles and the middle of every plate."""
    g = np.random.default_rng(seed)
    y = 1 - 2 * g.random(n * 30)
    a = g.uniform(0, 2 * np.pi, n * 30)
    pool = np.stack([np.sqrt(1 - y * y) * np.cos(a), y, np.sqrt(1 - y * y) * np.sin(a)], 1)
    s = [pool[0]]
    near = np.full(len(pool), 9.)
    weight = 1 / (near0 + (1 - near0) * np.clip(np.arccos(np.clip(pool[:, 1], -1, 1)) / 1.9, 0, 1))
    for _ in range(n - 1):
        near = np.minimum(near, np.linalg.norm(pool - s[-1], axis=1))
        s.append(pool[int((near * weight).argmax())])
    s = unit(np.array(s) + g.normal(0, .80 / np.sqrt(n), (n, 3)))
    e1 = unit(np.cross(s, np.where(np.abs(s[:, :1]) < .8, (1., 0, 0), (0, 0, 1.))))
    e2 = np.cross(s, e1)
    phi = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    t = e1[:, None] * np.cos(phi)[None, :, None] + e2[:, None] * np.sin(phi)[None, :, None]
    c = s @ s.T
    far = np.full((n, seg), 1.2)                # how far a plate reaches in every direction before a neighbor begins
    for i in range(n):
        j = np.argsort(-c[i])[1:26]
        k = t[i] @ s[j].T
        far[i] = np.where(k > 1e-5, np.arctan2(1 - c[i, j], np.maximum(k, 1e-5)), 9).min(1)
    u = np.concatenate([np.linspace(.02, 1, rings), np.ones(walls)])
    d = np.concatenate([np.zeros(rings), np.linspace(.004, 1, walls)])
    th = far[:, None] * u[None, :, None] * (1 - .32 * d[None, :, None] ** 1.5)
    flat = unit(np.cos(th)[..., None] * s[:, None, None] + np.sin(th)[..., None] * t[:, None]).reshape(-1, 3)
    flat = unit(flat + wobble(flat, 7.5, seed + 1) * .021)
    dd = np.broadcast_to(d[None, :, None], th.shape).reshape(-1)
    r = (1 - (1 - deep) * dd * (1 + .22 * wobble(flat, 9., seed + 2)[:, 0])
         + .012 * wobble(flat, 30., seed + 3)[:, 1] * (dd > .01))
    v = np.column_stack([flat * r[:, None], flat, dd, np.repeat(np.arange(n), len(u) * seg)])
    R, K = np.meshgrid(np.arange(len(u) - 1), np.arange(seg), indexing="ij")
    a, b = R * seg + K, R * seg + (K + 1) % seg
    tri = np.stack([a, a + seg, b + seg, a, b + seg, b], -1).reshape(-1, 3)
    last = (len(u) - 1) * seg
    tri = np.concatenate([tri, np.stack([np.full(seg - 2, last), last + np.arange(1, seg - 1), last + np.arange(2, seg)], 1)])
    tri = (tri[None] + (np.arange(n) * len(u) * seg)[:, None, None]).reshape(-1, 3)
    return v, tri.astype("i4"), s


def pebble(seed, seg=9):
    """a small stone with edges"""
    t, p = np.meshgrid(np.linspace(0, np.pi, seg), np.linspace(0, 2 * np.pi, seg + 3), indexing="ij")
    v = np.stack([np.sin(t) * np.cos(p), np.cos(t), np.sin(t) * np.sin(p)], -1)
    v = v * (1 + .30 * wobble(v.reshape(-1, 3), 2.2, seed)[:, :1].reshape(*t.shape, 1)) * (1., .72, .85)
    q = [v[:-1, :-1], v[1:, :-1], v[1:, 1:], v[:-1, :-1], v[1:, 1:], v[:-1, 1:]]
    return np.stack(q, 2).reshape(-1, 3).astype("f4")


def ball():
    t, a = np.meshgrid(np.linspace(0, np.pi, 160), np.linspace(0, 2 * np.pi, 321), indexing="ij")
    q = np.stack([np.sin(t) * np.cos(a), np.cos(t), np.sin(t) * np.sin(a)], -1).reshape(-1, 3)
    k = np.arange(159 * 321).reshape(159, 321)[:, :-1].ravel()
    return q, np.stack([k, k + 321, k + 322, k, k + 322, k + 1], 1).reshape(-1, 3).astype("i4")


# ---- how the pieces move

def lift(plate, k, jump):
    """a plate gives way: a little to the side, more outwards"""
    out = unit(plate * [1, 0, 1])
    out = out * k[:, None] ** 2 * .10
    return out + plate * (k * jump)[:, None]


def spiral(n, world, g):
    """places on two arms, one for each world"""
    r = .72 + 3.1 * g.random(n) ** .95
    turn = world * np.pi - 2.35 * np.log(r + .12)
    turn += g.normal(0, .36, n)
    z = g.normal(0, 1, n) * (.05 + .08 * r)
    return r * np.cos(turn), r * np.sin(turn), z, r


def shock(angle, rim, reach):
    """how hard the wave hits a plate; it starts at the place of the impact and runs around the planet"""
    k = np.exp(-(angle - rim).clip(0) / .46)
    k = ((k - .10) / .90).clip(0, 1)
    return k * ease(0, .35, rim + reach - angle)


def pace(f):
    """the one clock of the collision: starts fast, gets heavy, never stops"""
    n = f - KISS
    return .72 * float(ease(-12, 112, n) - ease(-12, 112, 0)) + .0030 * max(n, 0) * float(ease(0, 60, n))


# ---- shaders. Every scene only writes palette numbers, colors never mix.

QUAD = '''#version 430
void main() {
    vec2 p = vec2((gl_VertexID<<1)&2, gl_VertexID&2);
    gl_Position = vec4(p*2.-1., 0, 1);
}
'''

# six tones from dark to light
RAMPS = dict(
    SPACE=(0x070922, 0x0A0C2C, 0x11133C, 0x1B1A52, 0x2A2468, 0x42307E),
    SEA=(0x0B0E33, 0x12205E, 0x183C94, 0x2262C0, 0x3690DC, 0x86D4F4),
    GRASS=(0x0E1436, 0x143C44, 0x1F643F, 0x46903E, 0x86BC48, 0xCDE272),
    WOOD=(0x0B1030, 0x0F2C3A, 0x154A3C, 0x266A3E, 0x458C40, 0x7CB24C),
    SAND=(0x1A1236, 0x542A4E, 0x964F44, 0xCE8448, 0xF0BA64, 0xFCE2A0),
    CLOUD=(0x171A48, 0x363E84, 0x6476BA, 0x9CB4E2, 0xD8E6F8, 0xFFFFFF),
    ROCK=(0x120E2A, 0x281E44, 0x463254, 0x744E60, 0xAA786C, 0xDCAE8C),
    FIRE=(0x2A0B34, 0x5E1C56, 0xCC3F3A, 0xF2641E, 0xFFB62E, 0xFFF2AC),
    SNOW=(0x23245E, 0x3E428C, 0x6E72B8, 0xD48C98, 0xFFC48C, 0xFFF0D0),
    DUSK=(0x1F1C52, 0x2F2664, 0x483272, 0x6C4078, 0x9C5674, 0xD8885E),
    DAWN=(0xD8885E, 0xF0AC64, 0xFACB80, 0xFFE6AC, 0xFFF6DC, 0xFFFFFF),
    TOWN=(0x090818, 0x100E28, 0x19163A, 0x262050, 0x3A2C66, 0x5E3C76),
    SLATE=(0x0E0F2C, 0x1B1F48, 0x2F3666, 0x4E5A8C, 0x7C8CB4, 0xB4C2DA),
    ICE=(0x14133E, 0x2A2C80, 0x3C66C8, 0x5EB6EC, 0xB6ECFA, 0xFFFFFF),
)

NOISE = '''
// noise
float h11(float p) {
    p = fract(p*.1031);
    p *= p+33.33;
    p *= p+p;
    return fract(p);
}
float h31(vec3 p) {
    p = fract(p*.1031);
    p += dot(p, p.zyx+31.32);
    return fract((p.x+p.y)*p.z);
}
vec3 h33(vec3 p) {
    p = fract(p*vec3(.1031, .1030, .0973));
    p += dot(p, p.yxz+33.33);
    return fract((p.xxy+p.yxx)*p.zyx);
}
float vn(vec3 p) {
    vec3 i = floor(p), f = fract(p);
    f = f*f*f*(f*(f*6.-15.)+10.);
    return mix(mix(mix(h31(i), h31(i+vec3(1, 0, 0)), f.x), mix(h31(i+vec3(0, 1, 0)), h31(i+vec3(1, 1, 0)), f.x), f.y),
        mix(mix(h31(i+vec3(0, 0, 1)), h31(i+vec3(1, 0, 1)), f.x), mix(h31(i+vec3(0, 1, 1)), h31(i+vec3(1, 1, 1)),
        f.x), f.y), f.z);
}
const mat3 RT = mat3(0., .8, .6, -.8, .36, -.48, -.6, -.48, .64);
float fbm(vec3 p, int n) {
    float a = .5, s = 0.;
    for (int i = 0; i<n; i++) {
        s += a*vn(p);
        p = RT*p*2.03+3.1;
        a *= .5;
    }
    return s;
}
float sat(float x) {
    return clamp(x, 0., 1.);
}
'''

PAINT = "".join(f"const int {k} = {i * 6};\n" for i, k in enumerate(RAMPS)) + (
    f"const int PALETTE[{6 * len(RAMPS)}] = int[{6 * len(RAMPS)}]({', '.join(str(x) for r in RAMPS.values() for x in r)});\n") + '''
// 4x4 ordered dither
float bayer(ivec2 p) {
    int x = p.x&3, y = p.y&3;
    int m[16] = int[16](0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5);
    return(float(m[y*4+x])+.5)/16.;
}
'''

# for the scenes, which are drawn with 4x4 samples per cell
KEEP = '''
uniform sampler2D PREV;
ivec2 cel() {
    return ivec2(gl_FragCoord.xy)/4;
}
// the cell picture of the last tick: palette number, -9 = none
int prv() {
    return int(floor(texelFetch(PREV, cel(), 0).x+.5));
}
// Picks one of the six tones of a ramp. A cell remembers its last tone and only leaves it when
// the light has clearly changed, so nothing flickers while the camera moves.
int tone(int ramp, float v) {
    float x = v+.5+(bayer(cel())-.5)*.42;
    int n = int(clamp(floor(x), 0., 5.)), p = prv()-ramp;
    const float H = .12;
    if (p>=0 && p<6) {
        if (p == n-1 && x-float(n)<H) n = p;
        else if (p == n+1 && float(n+1)-x<H) n = p;
    }
    return ramp+n;
}
'''

# for the passes that run once per cell
FLAT = '''
ivec2 cel() {
    return ivec2(gl_FragCoord.xy);
}
int tone(int ramp, float v) {
    return ramp+int(clamp(floor(v+.5+(bayer(cel())-.5)*.42), 0., 5.));
}
vec3 hx(int h) {
    vec3 c = vec3((h>>16)&255, (h>>8)&255, h&255)/255.;
    return pow(c, vec3(2.2));
}
'''

# what both space scenes share: the camera, the planets and their air
SPACE = '''
uniform sampler2D day, night, cloud0, cloud1;
uniform vec3 eye, cx, cy, cz, sun, C0, C1;
uniform float F, shy, TH, tide, airy;
uniform vec2 RES;
uniform mat3 M0, M1;
const float PI = 3.14159265, TOP = 1.028, HR = .0042, HM = .0016;
vec3 lin(vec3 c) {
    return pow(c, vec3(2.2));
}
vec2 sph(vec3 o, vec3 d, vec3 c, float r) {
    vec3 q = o-c;
    float b = dot(q, d), h = b*b-dot(q, q)+r*r;
    if (h<0.) return vec2(1e9, -1e9);
    h = sqrt(h);
    return vec2(-b-h, -b+h);
}
// direction on the planet -> place on the map
vec2 geo(vec3 q) {
    return vec2(atan(q.x, q.z)/(2.*PI)+.5, .5-asin(clamp(q.y, -1., 1.))/PI);
}
vec4 tex(sampler2D s, vec2 u, vec2 a, vec2 b) {
    return textureGrad(s, u, a, b);
}
// shadow of the other planet, as soft as the disc of the sun
float shade(vec3 p, vec3 c, float r) {
    vec3 q = c-p;
    float t = dot(q, sun);
    if (t<0.) return 1.;
    float d = length(q-sun*t);
    return smoothstep(r-.012*t, r+.03*t, d);
}
// the two worlds have the clouds of two different days
float cl(int w, vec2 u, vec2 a, vec2 b) {
    return w == 0 ? tex(cloud0, u, a, b).r : tex(cloud1, u, a, b).r;
}
vec3 look(vec2 f) {
    vec2 p = (f-RES*.5-vec2(0., shy))/F;
    return normalize(cz+cx*p.x+cy*p.y);
}
// dark blue space in flat bands with a hint of the milky way
vec4 space() {
    ivec2 c = cel();
    vec2 p = vec2(c)*4.+2.;
    vec3 d = look(p);
    float mw = exp(-pow(dot(d, normalize(vec3(.72, .60, 0.)))*5.5, 2.));
    float n = fbm(d*20.+vec3(3., 7., 1.), 4);
    int i = tone(SPACE, .7+2.7*mw*smoothstep(.25, .66, n)+.5*n);
    float g = 0.;
    return vec4(i, 0., 1e4, g);
}
// One point of an Earth as a palette number. q is the direction in the planet's own frame.
int world(int w, vec3 n, vec3 q, mat3 M, vec3 p, vec3 oc, float sh, out float g) {
    g = 0.;
    vec2 u = geo(q), a = dFdx(u), b = dFdy(u);
    a.x -= round(a.x);
    b.x -= round(b.x);
    float lim = .004;
    a = clamp(a, -lim, lim)*3.2;
    b = clamp(b, -lim, lim)*3.2;
    vec3 al = lin(tex(day, u, a, b).rgb), big = lin(tex(day, u, a*5., b*5.).rgb);
    float lu = dot(al, vec3(.3, .6, .1)), lb = dot(big, vec3(.3, .6, .1));
    float nl = dot(n, sun);
    float v = nl<=0. ? .15+.5*sat(nl*6.+1.) : .75+3.55*pow(nl, .62);
    v = mix(min(v, .6), v, sh);
    bool sea = al.b>al.r*1.45 && al.b>al.g*.82 && al.g<.16;
    int ramp = SEA;
    if (!sea) {
        ramp = al.b>.33 ? CLOUD : al.r>.165 && al.r>al.b*1.45 ? SAND : lu<.050 ? WOOD : GRASS;
        v += clamp((lu-lb)/max(lb, .02)*1.5, -.9, .9);
        if (ramp == SAND) v += .35;
    } else {
        v += clamp((lu-.012)*22., 0., .8)-.25;
        vec3 h = normalize(sun+normalize(eye-p));
        float gl = smoothstep(.930, .996, dot(n, h));
        v += 1.5*step(.80-.42*gl, vn(q*vec3(16., 70., 16.)))*step(.05, gl);
        if (gl>.55 && vn(q*vec3(22., 95., 22.))>.86-.34*gl) {
            ramp = CLOUD;
            v = 4.6;
        }
        v += .55*(fbm(q*vec3(5., 11., 5.)+4., 3)-.5)*2.;
    }
    vec3 s = M*sun;
    vec3 st = normalize(s-q*dot(s, q)+1e-5);
    float k = cl(w, u, a*1.9, b*1.9), k2 = cl(w, geo(normalize(q+st*.030)), a*1.9, b*1.9),
        k3 = cl(w, geo(normalize(q+st*.018)), a*1.9, b*1.9);
    int pr = prv();
    float TK = TH+(pr<0 ? 0. : pr>=CLOUD && pr<ROCK ? -.02 : .02);
    if (k>TK) {
        ramp = CLOUD;
        v += .95+clamp((k-k3)*3.4, -1.3, .7);
    } else if (k2>TH+.04) v -= 1.;
    if (nl<.02 || sh<.4) {
        float e = tex(night, u, a*.9, b*.9).r;
        if (e>.24 && k<TH) {
            g = .35;
            return FIRE+(e>.46 ? 5 : 4);
        }
    }
    return tone(ramp, v);
}
// thin line of atmosphere, and its glow outside
void rim(int k, vec3 d, bool on, inout vec4 o) {
    vec3 C = k == 0 ? C0 : C1;
    vec3 e = C-eye;
    float s = dot(e, d);
    vec3 m = eye+d*s-C;
    float r = length(m), R = F/sqrt(dot(e, e)-1.)/4., lit = dot(normalize(m), sun);
    if (on) {
        float w = (1.-r)*R;
        if (w<1.25*airy && lit>-.10) {
            o.x = float(SEA+(lit>.12 ? 5 : 4));
            o.w = lit>.12 ? .5 : .2;
        } else if (w<2.6*airy && lit>.30) o.x = float(tone(SEA, 4.4));
    } else if (o.y<.5 && r>1. && airy>0.) {
        float w = (r-1.)*R;
        float v = (lit*.8+.42)*exp(-w/(3.6*min(R/100., 2.)))*5.2*airy;
        if (v>.5) {
            int j = tone(SEA, v-1.2);
            if (v>1.1+.9*bayer(cel())) o = vec4(j, 0., 1e4, .10*v*.3);
        }
    }
}
// light that builds up where the two worlds nearly touch
void between(vec3 d, inout vec4 o) {
    if (tide<=0. || o.y>.5) return;
    vec3 m = (C0+C1)*.5;
    float D = length(m-eye), u = F/D/4., sc = pow(7.2/D, .6);
    float w0 = (length(eye+d*dot(C0-eye, d)-C0)-1.)*u, w1 = (length(eye+d*dot(C1-eye, d)-C1)-1.)*u,
        g = (length(C1-C0)-2.)*u;
    if (min(w0, w1)<-1.) return;
    float f = tide*5.*exp(-(w0+w1-g)/(16.*sc)-abs(w0-w1)/(10.*sc));
    if (f>.7) {
        int l = int(floor(f+bayer(cel())*.9));
        if (l>=1) o = vec4(l>=6 ? DAWN+5 : l>=2 ? SEA+min(l, 5) : SEA+1, 0., 1e4, .12*float(l));
    }
}
'''

APPROACH = '''#version 430
''' + NOISE + PAINT + KEEP + SPACE + '''
out vec4 o;
void main() {
    vec3 d = look(gl_FragCoord.xy);
    o = space();
    vec2 h0 = sph(eye, d, C0, 1.), h1 = sph(eye, d, C1, 1.);
    vec3 q0 = eye+d*(h0.x<1e8 ? h0.x : max(dot(C0-eye, d), 0.)),
        q1 = eye+d*(h1.x<1e8 ? h1.x : max(dot(C1-eye, d), 0.));
    vec3 n0 = normalize(q0-C0), n1 = normalize(q1-C1);
    float g0, g1;
    int i0 = world(0, n0, M0*n0, M0, q0, C1, shade(q0, C1, 1.), g0),
        i1 = world(1, n1, M1*n1, M1, q1, C0, shade(q1, C0, 1.), g1);
    if (h0.x<1e8) o = vec4(i0, 1., h0.x, g0);
    if (h1.x<1e8 && (h0.x>1e8 || h1.x<h0.x)) o = vec4(i1, 2., h1.x, g1);
    rim(0, d, abs(o.y-1.)<.5, o);
    rim(1, d, abs(o.y-2.)<.5, o);
    between(d, o);
}
'''

# The plates are real geometry. They only store place, normal and heat, WRECK paints them.
PLATE_VS = '''#version 430
uniform mat4 VP;
in vec3 p, q, nr;
in vec2 k;
struct Pose { vec4 at, turn, mid, heat; };
layout(std430, binding = 3)buffer B { Pose s[]; };
out vec3 wp, qq, n0;
out vec4 kk;
vec3 rot(vec4 a, vec3 v) {
    return v+2.*cross(a.xyz, cross(a.xyz, v)+a.w*v);
}
void main() {
    Pose a = s[int(k.y+.5)];
    wp = a.at.xyz+rot(a.turn, (p-a.mid.xyz)*a.at.w);
    qq = q;
    n0 = rot(a.turn, nr);
    kk = vec4(k.x, a.heat.x, a.heat.y, a.heat.z);
    gl_Position = VP*vec4(wp, 1.);
}
'''

PLATE_FS = '''#version 430
uniform vec3 eye;
in vec3 wp, qq, n0;
in vec4 kk;
layout(location = 0)out vec4 a;
layout(location = 1)out vec4 b;
layout(location = 2)out vec4 c;
void main() {
    vec3 n = normalize(cross(dFdx(wp), dFdy(wp)));
    if (dot(n, eye-wp)<0.) n = -n;
    if (kk.x<.0015) n = normalize(n0);
    a = vec4(wp, kk.x);
    b = vec4(n, kk.y);
    c = vec4(normalize(qq), kk.z+10.*floor(kk.w+.5));
}
'''

ROCK_VS = '''#version 430
uniform mat4 VP;
in vec3 v;
in vec3 P, A;
in vec4 K;
out vec3 wp, qq, n0;
out vec4 kk;
void main() {
    vec3 x = normalize(A);
    float c = cos(K.y), s = sin(K.y);
    vec3 r = v*c+cross(x, v)*s+x*dot(x, v)*(1.-c);
    wp = P+r*K.x;
    qq = v;
    n0 = r;
    kk = vec4(.5, K.z, 3., float(gl_InstanceID%900)+1000.);
    gl_Position = VP*vec4(wp, 1.);
}
'''

WRECK = '''#version 430
''' + NOISE + PAINT + KEEP + SPACE + '''
uniform sampler2D gp, gn, gq;
uniform vec3 K, AX;
uniform float ring, burst, rays, away, shd, dA, dB, reach, shr, phi, flow;
uniform mat3 Q0, Q1;
out vec4 o;
// arms of dust: first the ring thrown out by the impact, later the spiral
float dust(vec3 e, vec3 d, float tm) {
    if (dA<=0. && dB<=0.) return 0.;
    vec3 U = normalize(cross(AX, vec3(.13, .2, 1.))), V = cross(AX, U);
    float oz = dot(e-K, AX), dz = dot(d, AX), th = dA>0. ? .50 : .32, rm = dB>0. ? 3.9 : 2.7;
    vec2 s = sph(e, d, K, rm);
    float a = max(s.x, 0.), b = min(s.y, tm);
    float t0 = (-th-oz)/dz, t1 = (th-oz)/dz;
    a = max(a, min(t0, t1));
    b = min(b, max(t0, t1));
    if (b<=a) return 0.;
    const int N = 44;
    float dt = (b-a)/float(N), L = 0., T = 1.;
    for (int i = 0; i<N; i++) {
        vec3 p = e+d*(a+dt*(float(i)+.5))-K;
        float z = dot(p, AX);
        vec2 r2 = vec2(dot(p, U), dot(p, V));
        float r = length(r2), an = atan(r2.y, r2.x)-phi, den = 0., h = 0.;
        vec2 rr = r*vec2(cos(an), sin(an));
        if (dA>0.) {
            float w = .03+.13*max(r-ring, 0.);
            if (abs(z)<w*2.4 && r>ring-.1) {
                float go = (r-ring)/reach;
                float jt = pow(sat(fbm(vec3(cos(an)*8., sin(an)*8., ring+go*.9), 4)*2.3-.72), 1.4);
                float cl = fbm(vec3(cos(an)*4.5, sin(an)*4.5, (r-flow)*5.)+vec3(0., z*7., 0.), 4);
                float x = dA*exp(-pow(z/w, 2.))*smoothstep(ring-.1, ring, r)*smoothstep(.12+1.9*jt, 0., go)
                *(.1+1.6*jt)*pow(sat(cl*2.6-.85), 1.3)*7.;
                den += x;
                h += x*1.05*exp(-max(r-ring, 0.)*1.15)*(.6+.8*cl);
            }
        }
        if (dB>0.) {
            float R = r/shr, w = .03+.06*r;
            if (abs(z)<w*2.4 && R<3.8 && R>.3) {
                float sw = an+2.35*log(R+.12);
                float arm = pow(.5+.5*cos(2.*sw), 1.3);
                float n = .30*fbm(vec3(cos(sw)*R*2.4, z*4., sin(sw)*R*2.4)+3., 3)+.70
                *fbm(vec3(cos(sw)*11., sin(sw)*11., log(R)*1.7+z*3.), 4);
                float x = dB*exp(-pow(z/w, 2.))*smoothstep(3.8, 1.4, R)*smoothstep(.30, .50, R)*(.02+1.5*arm)
                *pow(sat(n*2.9-1.02), 1.3)*2.6;
                den += x;
                h += x*1.05*exp(-R*.62)*(.55+.9*n);
            }
        }
        if (den<1e-4) continue;
        float al = 1.-exp(-den*dt*2.4);
        L += T*al*h/den;
        T *= 1.-al;
        if (T<.03) break;
    }
    return L;
}
void main() {
    vec3 d = look(gl_FragCoord.xy);
    ivec2 ip = ivec2(gl_FragCoord.xy);
    vec4 a = texelFetch(gp, ip, 0), b = texelFetch(gn, ip, 0), q = texelFetch(gq, ip, 0);
    o = space();
    float kind = mod(q.w, 10.), pid = floor(q.w/10.);
    int w = kind>1.5 && kind<2.5 ? 1 : 0;
    vec3 C = w == 1 ? C1 : C0, OC = w == 1 ? C0 : C1;
    vec3 qe = (w == 1 ? Q1 : Q0)*q.xyz;
    float g;
    int id = world(w, b.xyz, qe, w == 1 ? M1 : M0, a.xyz, OC, mix(1., shade(a.xyz, OC, 1.), shd), g);
    float t = 1e8;
    float ht = b.w;
    vec3 n = b.xyz, tk = K-a.xyz;
    float near = 1./(dot(tk, tk)+.06);
    float fl = max(dot(n, normalize(tk)), 0.);
    bool home = false;
    if (q.w>.5) {
        t = length(a.xyz-eye);
        float key = max(dot(n, sun), 0.), me = 20.+pid+float(w)*950.;
        if (kind>4.5) {
            float f = fbm(q.xyz*5., 4);
            float v0 = ht*(2.2+4.2*f), v1 = 2.25+2.6*pow(max(dot(n, -d), 0.), .75)+1.6*(f-.5), v = mix(v0, v1, away);
            o = vec4(tone(ICE, v), 5., t, mix(v0>3.5 ? .55 : .25, v1>4.5 ? .34 : .22, away));
        } else if (kind<2.5 && a.w<.0015) {
            if (ht<.012) me = 1.+float(w);
            o = vec4(id, me, t, g*(1.-away));
            home = abs(length(a.xyz-C)-1.)<.012 && ht<.25;
        } else if (kind<2.5) {
            float r = length(a.xyz-C);
            bool wall = ht>mix(.02, .45, away);
            if (wall) {
                o = vec4(tone(ICE, mix(3.3+1.9*sqrt(ht), .5+3.6*ht*smoothstep(0., .8, a.w)+1.2*fl, away)), me, t,
                mix(.65, ht>.6 ? .25 : 0., away));
            } else o = vec4(tone(SLATE, .7+2.6*key+min(near*.5, 2.)*fl), me, t, 0.);
        } else {
            float f = h31(vec3(pid, 3., 1.));
            float hv = 1.6+3.*ht*(.4+.8*fl)+f*.8;
            bool hot = ht>.62;
            o = vec4(hot ? tone(ICE, hv) : tone(SLATE, .5+2.5*key+min(near*.6, 2.6)*fl), 2000.+pid, t, hot ? .35
            : 0.);
        }
    }
    rim(0, d, home && w == 0, o);
    rim(1, d, home && w == 1, o);
    float L = dust(eye, d, t);
    float lx = 1.18*log2(max(L, 1e-5)/.040)+1.+.95*bayer(cel()), l = L>.030 ? floor(lx) : 0.;
    {
        float q = float(prv()-ICE+1);
        if (q>=1. && q<=6. && abs(q-l) == 1. && (q<l ? lx-l : l+1.-lx)<.30) l = q;
    }
    // rays of the burst: slices of the circle that get thinner to the end
    vec3 e = K-eye;
    vec2 z = vec2(dot(e, cx), dot(e, cy))/dot(e, cz)*F+RES*.5+vec2(0., shy);
    vec2 c = (vec2(cel())*4.+2.-z)/4.;
    float r = length(c);
    if (burst>0.) {
        float an = atan(c.y, c.x), N = 46.;
        float s = (an/6.2831853+.5)*N;
        float i = floor(s);
        vec3 h = h33(vec3(i, 2., 7.));
        vec2 ad = normalize(vec2(dot(AX, cx), dot(AX, cy))+1e-5);
        float al = abs(dot(c/max(r, 1.), vec2(-ad.y, ad.x)));
        float ln = rays*(9.+88.*h.x*h.x*pow(al, 5.)+12.*h.y);
        float x = r/max(ln, .01);
        if (x<1. && abs(fract(s)-.5-(h.y-.5)*.5)*6.2831853/N*r<(1.-x)*(.6+1.1*h.z)) {
            float v = 5.9-1.7*x;
            l = max(l, floor(v+bayer(cel())*.6));
        }
        float co = min(burst, 1.3)*6.6*exp(-r/13.);
        l = max(l, floor(co+bayer(cel())*.8));
    }
    if (q.w>.5 && kind>4.5 && away>.5) l = l>=4. ? 5. : 0.;
    if (l>=3. || (l>=1. && o.y<.5 && o.x<6.)) {
        l = min(l, 6.);
        o = vec4(float(ICE)+l-1., l>=3. ? 9. : 0., l>=3. ? t : 1e4, l>=6. ? .75 : l>=5. ? .5 : l>=4. ? .28 : .06);
        if (l>=6. && r<burst*9.) o.x = float(CLOUD+5);
    }
    between(d, o);
}
'''

# The ground: Mount Erciyes with a city that isn't there, and Mount Rainier upside down above it.
# Kilometers, x east, y up, z south.
LAND = '''#version 430
''' + NOISE + PAINT + KEEP + '''
uniform sampler2D demL, demU;
uniform vec3 eye, cx, cy, cz, sun, mL, mU;
uniform float F, vs, top, shy, gy, amp, wide, drift, pan, rise, win, tide;
uniform vec2 RES, gap;
uniform mat2 turn;
out vec4 o;
vec2 mir(vec2 u) {
    return 1.-abs(mod(u, 2.)-1.);
}
vec2 toU(vec2 p) {
    return turn*p;
}
// the ground bends away like the real one
float curve(vec2 p) {
    vec2 d = p-eye.xz;
    return dot(d, d)/1500.;
}
float hL(vec2 p, float l) {
    return textureLod(demL, mir(mL.xy+p/mL.z), l).r*vs-curve(p);
}
// the second world hangs upside down above the first
float hU(vec2 p, float l) {
    return top-textureLod(demU, mir(mU.xy+toU(p)/mU.z), l).r*vs+curve(p);
}
// smooth height, without the steps of the data
float bic(sampler2D s, vec2 u) {
    vec2 z = vec2(textureSize(s, 0));
    u = u*z-.5;
    vec2 f = fract(u);
    u -= f;
    vec2 f2 = f*f, f3 = f2*f;
    vec2 w0 = (1.-3.*f+3.*f2-f3)/6., w1 = (4.-6.*f2+3.*f3)/6., w3 = f3/6., w2 = 1.-w0-w1-w3;
    vec2 g0 = w0+w1, g1 = w2+w3, a = (u-1.+w1/g0+.5)/z, b = (u+1.+w3/g1+.5)/z;
    return mix(mix(textureLod(s, b, 0.).r, textureLod(s, vec2(a.x, b.y), 0.).r, g0.x),
        mix(textureLod(s, vec2(b.x, a.y), 0.).r, textureLod(s, a, 0.).r, g0.x), g0.y);
}
float fine(int w, vec2 p) {
    vec2 u = w == 0 ? mir(mL.xy+p/mL.z) : mir(mU.xy+toU(p)/mU.z);
    float h = w == 0 ? bic(demL, u) : bic(demU, u);
    float g = w == 0 ? textureLod(demL, u, 0.).r : textureLod(demU, u, 0.).r;
    return mix(h, g, .55)*vs;
}
// does the sun reach this point
float shadow(vec3 p, int w, vec3 s) {
    float r = 1., t = .06;
    for (int i = 0; i<56; i++) {
        vec3 q = p+s*t;
        float l = log2(1.+t*2.);
        float d = w == 0 ? q.y-hL(q.xz, l) : hU(q.xz, l)-q.y;
        r = min(r, .5+.5*d/(.012*t+.012));
        if (r<=0.) break;
        t += max(.05, d*.55);
        if (t>16.) break;
    }
    return smoothstep(0., 1., sat(r));
}
// sunset between two horizons, brightest between the peaks
vec4 evening(ivec2 c, vec3 d) {
    vec2 p = vec2(c)-gap/4.;
    float r = length(p*vec2(.62, 1.));
    float v = 1.5+7.2*amp*exp(-r/wide)+2.6*exp(-pow((abs(p.y)-46.)/26., 2.))+1.1*smoothstep(-90., 130., p.x);
    float an = atan(p.y, p.x);
    v += .75*step(.56, vn(vec3(cos(an)*9., sin(an)*9., 2.)))*exp(-r/80.)*smoothstep(7., 22., r)
        *smoothstep(.85, 1.1, amp);
    float g = 0.;
    // long flat clouds, mirrored at the middle: each world has its own sky
    for (int j = 0; j<5; j++) {
        float f = float(j), sg = j%2 == 0 ? 1. : -1.;
        float base = sg*(9.+8.5*f+3.*h11(f));
        float X = float(c.x)+(j%4<2 ? 1. : -1.)*drift*(1.+.25*f), x = X*(.021-.002*f)+f*13.7;
        float bo = (vn(vec3(x, f*5., 1.))-.47)*2.;
        float y = (p.y-base)*sg;
        float top = (9.+1.5*f)*bo*(.62+.55*vn(vec3(X*.085+f*9., 3., 1.)))+1.5*vn(vec3(X*.27, f, 1.));
        if (j<2) top *= smoothstep(34., 84., abs(p.x));
        if (bo>.10 && top>4.5 && y>0. && y<top) {
            float lit = y<1.4 ? 1. : 0.;
            v = mix(v*.52+.6, v+.8, lit);
        }
    }
    g = v>8. ? .6 : v>6.8 ? .25 : v>5.5 ? .08 : 0.;
    if (v>5.6) return vec4(tone(DAWN, v-5.4), 0., 1e4, g);
    return vec4(tone(DUSK, v), 0., 1e4, g);
}
// random number of a cell
float hh(float x, float y) {
    return h31(vec3(x, y, 4.));
}
int dimT(int i) {
    int r = i/6*6;
    return r+max(i-r-1, 0);
}
// place of the tower
const float KX = 203.;
const int NB = 26;
// Every building is placed by hand: middle, half width, height, kind.
// 0 flat roof, 1 steps and a needle, 2 slanted glass, 3 round, 4 pyramid on top, 5 narrow to the top
const vec4 BL[NB] = vec4[NB](vec4(1, 8, 61, 1), vec4(19, 6, 47, 3), vec4(34, 7, 56, 2), vec4(49, 5, 38, 4),
    vec4(62, 6, 33, 1), vec4(75, 5, 22, 0), vec4(87, 5, 15, 3), vec4(180, 5, 14, 0), vec4(224, 5, 34, 4),
        vec4(237, 7, 50, 1), vec4(252, 6, 42, 3), vec4(267, 7, 59, 2), vec4(282, 7, 50, 0), vec4(-9, 7, 70, 0),
        vec4(11, 6, 68, 5), vec4(27, 6, 63, 0), vec4(42, 6, 51, 5), vec4(56, 5, 44, 0), vec4(69, 5, 31, 5),
        vec4(81, 5, 24, 0), vec4(190, 6, 25, 0), vec4(217, 6, 41, 0), vec4(230, 5, 58, 5), vec4(245, 6, 62, 0),
        vec4(259, 6, 69, 5), vec4(275, 7, 72, 0));
// half width of a building at a height
float halfw(vec4 b, float y) {
    float w = b.y, h = b.z, k = y/h;
    if (y<0.) return-1.;
    if (b.w<.5) return y<h ? w : y<h+3. ? w*.45 : -1.;
    if (b.w<1.5) return k<.60 ? w : k<.80 ? w-2. : k<.93 ? w-4. : k<1. ? 1. : y<h+9. ? .4 : -1.;
    if (b.w<2.5) return y<h ? w : -1.;
    if (b.w<3.5) {
        float d = y-(h-w*.8);
        return d<0. ? w : d<w*.8 ? w*sqrt(max(1.-d*d/(w*w*.64), 0.)) : -1.;
    }
    if (b.w<4.5) return k<.74 ? w : k<.80 ? w-1. : k<1. ? (w-1.)*(1.-k)/.20+.4 : y<h+5. ? .4 : -1.;
    return y<h ? w*(1.-.55*k*k) : y<h+7. ? .4 : -1.;
}
bool within(vec4 b, vec2 q, float s) {
    float x = (q.x-b.x)*s, w = halfw(b, q.y);
    if (b.w>1.5 && b.w<2.5 && q.y>b.z-(b.y-x)*1.5) return false;
    return w>0. && abs(x)<=w;
}
bool block(vec2 q, int lo, int hi, out vec4 r) {
    for (int j = lo; j<hi; j++) {
        vec4 b = BL[j];
        if (abs(q.x-b.x)>b.y+.5 || q.y>b.z+10.) continue;
        float s = b.x<135. ? 1. : -1.;
        if (!within(b, q, s)) continue;
        bool far = j>=13;
        float x = (q.x-b.x)*s, w = halfw(b, q.y), k = clamp(q.y/b.z, 0., 1.),
        near = 1.-smoothstep(30., 150., abs(b.x-135.)), sd = float(j)*13.7;
        float gl = 0.;
        int i;
        if (w<1. && b.w != 4. || q.y>=b.z) {
            i = far ? DUSK+1 : x>0. ? DUSK+3 : TOWN+3;
            if (b.w<.5) i = far ? DUSK+1 : x>w-1.5 ? DUSK+3 : TOWN+2;
            r = vec4(i, 3000., 30., 0.);
            return true;
        }
        float cut = w*.24;
        bool lit = x>cut;
        float a = (x+w)/(2.*w);
        // the corner: light on one side, shade on the other
        float col = floor(x-cut+40.), row = floor(q.y);
        bool cap = !within(b, q+vec2(0, 1), s);
        if (far) {
            float v = 1.55-.75*k+(lit ? .85+.5*near*amp : 0.);
            if (mod(row, 3.)<1.) v -= .35;
            i = tone(DUSK, v);
            if (cap) i = DUSK+2;
            if (!lit && mod(col, 2.)<1. && mod(row, 3.) == 1. && hh(col+sd, row)>win+.27) {
                i = DUSK+5;
                gl = .05;
            }
            r = vec4(i, 3000., 30., gl);
            return true;
        }
        if (b.w>2.5 && b.w<3.5) {
            float v = .9+3.5*pow(a, 1.7)*(.45+.55*k)*(.55+.45*amp);
            i = v>2.35 ? tone(DUSK, v-.35) : tone(TOWN, v+.75);
            if (mod(row, 3.)<1.) i = dimT(i);
        } else if (lit) {
            float v = 1.60+(1.55+1.35*near)*k*(.45+.6*amp)+.45*near;
            // the lit side gets warmer towards the top
            if (b.w>1.5 && b.w<2.5) v += .9*step(.5, fract((q.y+x*2.2)/26.))*k;
            if (mod(row, b.w<1.5 ? 3. : 2.)<1.) v -= .75;
            i = tone(DUSK, v);
        } else {
            float v = 3.0-1.55*k;
            bool rib = b.w == 1. || b.w == 4. || b.w == 5.;
            if (rib ? mod(col, 2.)<1. : mod(row, 3.)<1.) v -= .95;
            i = tone(TOWN, v);
        }
        if (cap) i = near*amp>.25 || lit ? DUSK+4 : DUSK+2;
        if (lit && x-cut<=1. && !cap && k>.25 && b.w != 3.) i = DUSK+(near*amp>.35 ? 4 : 3);
        // windows, lit in groups floor by floor
        if (!cap && row>2. && abs(x)<w-.5) {
            bool strip = b.w == 0. || b.w == 2. || b.w == 3.;
            float fl = floor(row/3.), on;
            if (strip) {
                on = mod(row, 3.) == 1. ? hh(floor((col+fl*2.)/4.)+sd, fl)*.62+.38*hh(fl, sd)-win-.13 : -1.;
            } else {
                on = mod(row, 3.)>=1. && mod(col, 2.)>=1. ? hh(col+sd, fl)*.70+.30*hh(floor(fl/4.), sd)-win-.17 : -1.;
            }
            if (on>0.) {
                i = FIRE+(hh(col+sd, fl+9.)>.80 ? 5 : 4);
                gl = .16*clamp(on/.024, .05, 1.);
            }
        }
        r = vec4(i, 3000., 30., gl);
        return true;
    }
    return false;
}
// the shore: low houses, trees, lamps on the quay
bool front(vec2 q, out vec4 r) {
    float gl = 0.;
    if (q.y<2.) {
        bool lamp = q.y == 1. && mod(q.x, 17.) == 6.;
        r = vec4(lamp ? FIRE+5 : TOWN, 3000., 30., lamp ? .4 : 0.);
        return true;
    }
    float f = floor(q.x/13.), x = q.x-f*13., s = f+300., r1 = hh(s, 2.), r2 = hh(s, 3.), mid = f*13.+6.,
        H = mix(2.5, 12., smoothstep(20., 120., abs(mid-135.)));
    {
        float tx = floor(q.x/5.), rr = 1.6+1.7*hh(tx, 71.);
        vec2 c = vec2(tx*5.+2.+hh(tx, 72.), 2.+rr*.7);
        if (abs(mid-135.)>26. && hh(tx, 73.)>.45 && length((q-c)*vec2(1., .85))<rr) {
            r = vec4(q.y>c.y && q.x*sign(135.-q.x)>c.x*sign(135.-q.x) ? TOWN+2 : TOWN, 3000., 30., 0.);
            return true;
        }
    }
    float x0 = floor(r2*3.), wd = 7.+floor(r1*5.), ht = floor(H*(.55+.6*r1))+1.;
    x -= x0;
    if (x<0. || x>=wd) return false;
    float lw = floor(wd*.36);
    bool left = mid>135.;
    float u = left ? x : wd-1.-x;
    bool lit = u<lw;
    float up = ht;
    if (u>=lw+1. && u<lw+4. && ht>5.) up += 2.;
    if (q.y>=up) return false;
    bool cap = q.y>=up-1.;
    int i = lit ? (cap ? DUSK+4 : tone(DUSK, 1.6+.9*q.y/ht)) : (cap ? TOWN+4 : tone(TOWN, 1.5));
    if (!cap && !lit && mod(u-lw, 2.) == 1. && mod(q.y, 3.)>=1. && mod(q.y, 3.)<2. && q.y<ht-1.) {
        float on = hh(x+s*7., q.y)-win-.10;
        if (on>0.) {
            i = FIRE+4;
            gl = .2*clamp(on/.024, .05, 1.);
        }
    }
    r = vec4(i, 3000., 30., gl);
    return true;
}
// our own tower: a curved sail of glass, a terrace towards the light, blue lines
bool tower(vec2 q, out vec4 r) {
    float x = q.x-KX, y = q.y, L = -10.+y*.045, R = 10.-y*.030;
    if (y>52.) L = -7.7+15.*pow((y-52.)/31., 1.65);
    if (y<11.) {
        L = -13.;
        R = 13.;
    }
    bool body = y<83. && x>=L && x<=R;
    float dl = y>=53. ? -23. : y>=52. ? -21. : y>=51. ? -17. : y>=50. ? -13. : -10.;
    bool deck = y>=49. && y<54. && x<L+2. && x>=dl, mast = x == 7. && y>=83. && y<95.;
    if (!(body || deck || mast)) return false;
    float gl = 0.;
    int i;
    float a = clamp((x-L)/max(R-L, 1.), 0., 1.), k = y/83., row = floor(y);
    if (mast) {
        i = y>=93. ? ICE+5 : DUSK+3;
        if (y>=93.) gl = .6;
    } else if (deck) {
        i = y>=53. ? DUSK+5 : y>=52. ? DUSK+3 : TOWN+1;
        if (y == 52. && mod(x, 4.) == 0.) {
            i = ICE+5;
            gl = .35;
        }
    } else if (y<11.) {
        bool cap = y>=10.;
        i = cap ? DUSK+4 : x<-6. ? DUSK+2 : TOWN+2;
        if (!cap && y>=3. && y<8. && mod(abs(x), 3.)>=1. && abs(x)<12.) {
            i = FIRE+(y>=7. ? 5 : 4);
            gl = .22;
        }
    } else {
        // glass body: lit from the left, darker to the right
        float v = 3.7*pow(1.-a, 1.5)*(.55+.45*k)*(.6+.4*amp);
        i = v>1.7 ? tone(DUSK, v+.55) : tone(TOWN, v+1.5+.6*(1.-k));
        if (mod(row, 3.)<1.) i = dimT(i);
        if (x-L<1.) i = DUSK+(y>52. ? 5 : 4);
        if (R-x<1.) i = TOWN+4;
        if (y<43. && y>13. && x>=1. && x<=2.) {
            i = x == 1. ? ICE+4 : ICE+2;
            gl = x == 1. ? .30 : .10;
        }
        float c = x-L;
        if (y>=55. && y<80. && c>=2. && c<3.3) {
            i = ICE+5;
            gl = .55;
        } else if (y>=55. && y<76. && c>=3.3 && c<4.3) i = ICE+2;
        if (y == 48. && x>L+1. && x<R-2.) {
            i = ICE+2;
            gl = .08;
        }
        if (y>12. && y<47. && mod(row, 3.) == 1. && (x<0. || x>3.) && c>1.5 && x<R-1.) {
            float on = hh(floor((x+20.)/3.)+row, row+80.)-win-.10;
            if (on>0.) {
                i = FIRE+4;
                gl = .18*clamp(on/.024, .05, 1.);
            }
        }
    }
    r = vec4(i, 3000., 30., gl);
    return true;
}
// everything between the water and the mountain
bool town(vec2 q, out vec4 r) {
    if (q.y<0.) return false;
    q.x = floor(q.x+pan*.05+.5);
    bool spot = abs(q.x-KX)<=13.;
    if ((!spot || q.y<2.) && front(q, r)) return true;
    if (tower(q, r)) return true;
    return block(q, 0, 13, r) || block(q, 13, NB, r);
}
// a boat on the path of light, one person sits in it and looks up
bool boat(vec2 q, out vec4 r) {
    float h = q.y, x = q.x;
    int i = -1;
    float gl = 0.;
    float hw = h<1. ? 8. : h<2. ? 11. : h<3. ? 13. : 0.;
    if (h>=0. && h<3. && abs(x)<=hw) i = h == 2. ? DUSK+4 : TOWN;
    if ((h == 3. && abs(x)>=12. && abs(x)<=15.) || (h == 4. && abs(x)>=14. && abs(x)<=15.)) {
        i = h == 4. ? DUSK+4 : TOWN;
    }
    if (h>=3. && h<9. && x>=(h<6. ? 0. : h<8. ? -1. : 0.) && x<=(h<5. ? 6. : h<8. ? 5. : 4.)) i = TOWN;
    if (h == 9. && x>=2. && x<=3.) i = TOWN;
    if (h>=10. && h<13. && x>=1. && x<=3.) i = TOWN;
    if (h>=3. && h<5. && x>=-3. && x<1.) i = TOWN+1;
    if (x == -12. && h>=4. && h<9.) i = TOWN;
    if (x>=-13. && x<=-11. && h>=9. && h<12.) {
        i = FIRE+(x == -12. && h == 10. ? 5 : 4);
        gl = .8;
    }
    if (i<0) return false;
    r = vec4(i, 3100., 3., gl);
    return true;
}
vec3 ray(vec2 c) {
    vec2 px = (c*4.+2.-RES*.5-vec2(0., shy))/F;
    return normalize(cz+cx*px.x+cy*px.y);
}
// a ray into the landscape: mountain below, mountain above, or sky
vec4 view(vec3 eye0, vec3 d, ivec2 c, out int hit, out vec3 at) {
    vec4 o;
    float t = .25, pt = t, pix = 1./F;
    hit = -1;
    at = vec3(0);
    for (int i = 0; i<520; i++) {
        vec3 p = eye0+d*t;
        float l = max(0., log2(t*pix/mL.z*3072.*2.));
        float a = p.y-hL(p.xz, l), b = hU(p.xz, l)-p.y;
        if (a<0. || b<0.) {
            hit = a<0. ? 0 : 1;
            break;
        }
        pt = t;
        t += max(.0011*t, .34*min(a, b));
        if (t>170.) break;
    }
    o = evening(c, d);
    if (hit<0) return o;
    {
        float a = pt, b = t;
        for (int i = 0; i<9; i++) {
            float m = .5*(a+b);
            vec3 p = eye0+d*m;
            float l = max(0., log2(m*pix/mL.z*3072.*2.));
            bool within = hit == 0 ? p.y<hL(p.xz, l) : p.y>hU(p.xz, l);
            if (within) b = m;
            else a = m;
        }
        t = b;
    }
    vec3 p = eye0+d*t;
    at = p;
    vec2 q = p.xz;
    float fp = t*pix, e = hit == 1 ? .13 : .09;
    float h = fine(hit, q);
    vec2 g = vec2(fine(hit, q+vec2(e, 0))-fine(hit, q-vec2(e, 0)),
        fine(hit, q+vec2(0, e))-fine(hit, q-vec2(0, e)))/(2.*e);
    vec3 n = normalize(vec3(-g.x, .62, -g.y));
    if (hit == 1) n.y = -n.y;
    float slope = length(g)/vs, km = h/vs;
    if (t>42.) {
        float v = hit == 0 ? 2.4 : 2.0;
        o = vec4(tone(DUSK, v+1.3*smoothstep(42., 90., t)), 10.+min(floor(t/14.), 8.), t, 0.);
        return o;
    }
    vec3 s = hit == 0 ? sun : vec3(sun.x, -sun.y, sun.z);
    float nl = dot(n, s);
    float sh = shadow(p+n*.03, hit, s);
    bool lit = nl>.06 && sh>.45 && km>1.25;
    vec3 gp = vec3(0., gy, 0.)-p;
    float gd = length(gp);
    float gg = max(dot(n, gp/gd), 0.)*2.1*exp(-gd/1.5);
    float jag = .6*(fbm(vec3(q*1.4, 3.), 3)-.5);
    float line = (hit == 0 ? 1.98 : 1.90)+1.1*jag;
    if (hit == 0) line += .95*(vn(vec3(atan(q.y, q.x)*8., 2., 1.))-.5);
    bool sn = km>line && slope<(hit == 0 ? 1.02 : .92)+1.5*jag;
    int ramp;
    float v;
    if (sn) {
        ramp = SNOW;
        v = lit ? 3.9+1.9*nl-.9*smoothstep(1.6, 5.2, gd)
        : clamp(.35+1.7*(.5+.5*dot(n, normalize(vec3(.7, hit == 0 ? .6 : -.6, -.5)))), 0., 2.35);
        v += gg*(lit ? .8 : 1.8);
        if (hit == 0) v -= 1.5*smoothstep(2.75, 1.75, km);
    } else if (hit == 0) {
        ramp = DUSK;
        v = 1.95+1.0*smoothstep(1.35, 2.1, km)+(nl>.10 ? .75 : -.15)+gg;
    } else {
        bool wood = hit == 1 && km<1.75+.5*jag;
        ramp = wood ? WOOD : ROCK;
        v = lit ? 2.3+2.6*nl : .55+1.25*(.5+.5*dot(n, normalize(vec3(.7, hit == 0 ? .6 : -.6, -.5))));
        v += gg*1.6+1.2*jag;
        if (wood) v = min(v-.7, 3.5);
    }
    float gx = 0.;
    int i = tone(ramp, v);
    if (hit == 1 && km<1.24+.16*jag) {
        i = tone(SEA, 1.7+1.5*vn(vec3(q*vec2(1.2, 3.), tide*.02))+gg);
        return vec4(i, 8., t, 0.);
    }
    if (hit == 1 && km<1.0) {
        vec2 k = floor(q/.55);
        if (hh(k.x, k.y)>.45 && length(q-(k+.2+.6*vec2(hh(k.x, k.y+90.), hh(k.x+90., k.y)))*.55)<max(fp*2.4, .05)
        && vn(vec3(q*.7, 8.))>.42) {
            i = FIRE+4;
            gx = .25;
        }
    }
    return vec4(i, hit == 0 ? 6. : 7., t, gx);
}
void main() {
    ivec2 c = cel();
    float B = 156.-rise;
    vec2 q = vec2(c)-vec2(0., B);
    int hit;
    vec3 p;
    vec2 bt = vec2(111.+tide*.024, B-38.+floor(.5+.5*sin(tide*.045)));
    if (boat(vec2(c)-floor(bt+.5), o)) return;
    if (q.y>=0.) {
        if (town(q, o)) return;
        o = view(eye, normalize(cz+cx*((gl_FragCoord.x-RES.x*.5)/F)+cy*((gl_FragCoord.y-RES.y*.5-shy)/F)), c, hit, p);
        return;
    }
    // still water: a mirror at the shore line, a few wave lines and one path of light
    float D = -q.y, near = clamp(D/60., 0., 1.), dx = float(c.x)-gap.x/4., row = floor(D/(1.+near));
    float wv = vn(vec3(float(c.x)*mix(.13, .045, near), row*.83, tide*.014))-.5,
        w2 = vn(vec3(float(c.x)*mix(.20, .07, near)+40., row*1.31, tide*.020+5.))-.5;
    float sh = floor(wv*mix(3., 13., near)+.5);
    vec4 v;
    if (boat(vec2(float(c.x)+floor(sh*.5)-floor(bt.x+.5), floor((floor(bt.y+.5)-2.-float(c.y))*1.7)), v) && w2<.12
        && w2>-.30) {
        o = vec4(v.x>=float(FIRE) && v.x<float(SNOW) ? float(FIRE+3) : float(TOWN+3), 3000., 20., v.w*.3);
        return;
    }
    float wide_ = mix(7., 20., pow(near, .8)), path = exp(-pow(dx/wide_, 2.)*1.1);
    int i;
    float gl = 0.;
    if (town(vec2(float(c.x)+sh, floor((D-1.)*1.7)), v)) {
        int k = int(v.x+.5);
        bool lit = k>=FIRE && k<SNOW;
        i = lit ? TOWN+4 : k>=ICE ? SEA+3 : k>=DUSK+3 && k<DAWN ? DUSK+1 : k>=DUSK && k<DAWN ? DUSK
        : TOWN+(k>TOWN+2 ? 2 : 1);
        if (k>=ICE) gl = .05;
    } else {
        vec4 m = view(eye, ray(vec2(float(c.x)+sh*1.6, B+D*1.75)), ivec2(c.x+int(sh*1.6), int(B+D*1.75)), hit, p);
        int k = int(m.x+.5);
        float t = hit == 0 && k>=SNOW && k<DUSK ? 1.95+.14*float(k-SNOW) : hit<0 ? 2.4+.9*path : 1.35;
        i = tone(DUSK, t-.9*near+.25*wv);
    }
    // the windows of the city reach down into the water as thin lines
    {
        vec4 u;
        float col = float(c.x), cc = col+floor(pan*.05+.5);
        if (D<13. && abs(cc-KX)>13. && w2>-.12 && mod(cc, 3.)<1. && town(vec2(col, 3.+floor(hh(cc, 60.)*7.)), u)
        && u.x>=float(FIRE) && u.x<float(SNOW) && D<13.*min(u.w/.16, 1.)) {
            i = DUSK+5;
            gl = .04;
        }
    }
    if (w2>.24 && path<.5) i = tone(SEA, 1.1+.6*near);
    float g = path*(.55+.60*amp)+w2*.95+wv*.35-.42;
    g *= 1.-.62*smoothstep(45., 75., D);
    if (g>.0) {
        i = tone(DAWN, .35+3.4*g*amp);
        gl = .04+.10*path*amp;
    }
    o = vec4(i, 3000., 20., gl);
}
'''

# 16 samples vote for the palette number of a cell, the number of the last tick wins a close vote
VOTE = '''#version 430
uniform sampler2D ART, PREV;
out vec4 o;
void main() {
    ivec2 c = ivec2(gl_FragCoord.xy);
    int n[84];
    for (int i = 0; i<84; i++) n[i] = 0;
    vec4 v[16];
    int id[16];
    for (int i = 0; i<16; i++) {
        v[i] = texelFetch(ART, c*4+ivec2(i%4, i/4), 0);
        id[i] = clamp(int(v[i].x+.5), 0, 83);
        n[id[i]]++;
    }
    int b = 0;
    for (int i = 1; i<16; i++) {
        if (n[id[i]]>n[id[b]]) b = i;
    }
    int p = int(floor(texelFetch(PREV, c, 0).x+.5));
    if (p>=0 && p<84 && n[p]>0 && n[p]+2>=n[id[b]]) {
        for (int i = 0; i<16; i++) {
            if (id[i] == p) {
                b = i;
                break;
            }
        }
    }
    o = v[b];
    o.x = float(id[b]);
}
'''

# cells to colors: stars, dark outlines, light on the edges, the cloud
CELLS = '''#version 430
''' + NOISE + PAINT + FLAT + '''
uniform sampler2D V, ART, DOTS;
uniform vec2 hub;
uniform float hubk;
uniform vec4 veil;
layout(location = 0)out vec4 o;
layout(location = 1)out vec4 glow;
// The cloud the camera falls through: two layers that close from the edges and open from the light.
// veil: closing, opening, size, warmth
bool cloud(vec2 p, float zoom, float seed, float lag, out float v) {
    float r = length(p)/280.;
    vec2 u = p/(46.*zoom);
    vec2 dir = normalize(vec2(.5, .8)-.6*normalize(p+1e-3));
    float n = fbm(vec3(u*vec2(1., 1.35), seed), 6), n2 = fbm(vec3((u+dir*.22)*vec2(1., 1.35), seed), 4);
    float a = clamp(veil.x*1.25-lag, 0., 1.), b = clamp(.34+.66*(veil.y*1.25-lag), 0., 1.);
    float m = veil.y>0. ? n+.40-b*1.3*(1.+.7*(1.-r)) : n+a*1.15-(1.-r)*.60*(1.-a)-.75;
    v = 2.7+(n-n2)*13.+1.2*exp(-r*4.)-(m<.035 ? 1.1 : 0.);
    return m>0.;
}
vec4 at(ivec2 c) {
    return texelFetch(ART, clamp(c, ivec2(0), ivec2(269, 479))*4+2, 0);
}
void main() {
    ivec2 c = ivec2(gl_FragCoord.xy);
    vec4 me = texelFetch(V, c, 0);
    int id[1] = int[1](int(me.x+.5)), b = 0;
    vec4 dt = texelFetch(DOTS, c, 0);
    if (dt.w>.5 && (dt.z>9e3 ? me.y<.5 && id[b]<6 : me.y<2999. && dt.z<me.z+.02)) {
        id[b] = int(dt.x+.5);
        me = vec4(dt.x, 3200., dt.z, dt.y);
    }
    vec3 k = hx(PALETTE[clamp(id[b], 0, 83)]);
    float ln = 0.;
    const ivec2 N[4] = ivec2[4](ivec2(1, 0), ivec2(-1, 0), ivec2(0, 1), ivec2(0, -1));
    bool hot = id[b]>=FIRE && id[b]<SNOW || id[b]>=DAWN && id[b]<TOWN || id[b]>=ICE;
    if (me.y>.5 && !hot && me.y<2999. && !(me.y>9.5 && me.y<19.)) {
        for (int i = 0; i<4; i++) {
            vec4 x = at(c+N[i]);
            if (x.y>.5 && abs(x.y-me.y)>.5 && x.z<me.z-.004
            || (abs(x.y-me.y)<.5 && x.y>5.5 && x.y<7.5 && x.z<me.z*.90)) {
                ln = 1.;
            }
        }
    }
    if (me.y>19. && me.y<1999. && !hot) {
        for (int i = 0; i<4; i++) {
            if (abs(at(c+N[i]).y-9.)<.5) ln = 1.;
        }
    }
    if (me.y>19. && me.y<1999. && !hot) {
        float best = 0.;
        vec2 to = hub-vec2(c);
        float far = length(to);
        to /= max(far, 1.);
        for (int i = 0; i<4; i++) {
            vec4 x = at(c+N[i]);
            if ((x.y<19. || x.z>me.z+.02) && abs(x.y-me.y)>.5) best = max(best, dot(vec2(N[i]), to));
        }
        far /= max(hubk, .01);
        if (best>.35 && far<115.) {
            ln = 0.;
            k = hx(PALETTE[ICE+(far<48. ? 4 : 3)]);
            me.w = .08;
        }
    }
    if (ln>0.) {
        vec3 h = k/max(k.r, max(k.g, k.b));
        k = k*h*.30+vec3(.0040, .0010, .0090);
        me.w = 0.;
    }
    if (veil.x>0.) {
        float cv;
        vec2 p = vec2(c)-hub;
        bool f = cloud(p, veil.z*1.7, 3., .25, cv);
        bool g = f;
        if (!f) {
            g = cloud(p, veil.z, 8., 0., cv);
            cv -= .7;
        }
        if (g) {
            bool wm = veil.w*exp(-length(p)/95.)*1.5+.22*(cv-2.5)+.10*bayer(c)>.62;
            k = hx(PALETTE[wm ? tone(SNOW, clamp(cv*1.25-.2, 1.6, 4.7)) : tone(CLOUD, clamp(cv, 1., 4.))]);
            me = vec4(0., 3500., 0., wm ? .06 : 0.);
        }
    }
    o = vec4(k, me.y);
    glow = vec4(k*me.w, 1);
}
'''

TIDY = '''#version 430
uniform sampler2D S, SHINE;
layout(location = 0)out vec4 o;
layout(location = 1)out vec4 glow;
bool same(vec3 a, vec3 b) {
    return dot(abs(a-b), vec3(1))<.004;
}
void main() {
    ivec2 c = ivec2(gl_FragCoord.xy);
    o = texelFetch(S, c, 0);
    glow = texelFetch(SHINE, c, 0);
    if (o.a<.5 || o.a>2999.) return;
    // a cell that is alone takes the color of its neighbors
    vec3 n[8];
    int k = 0, mine = 0;
    for (int y = -1; y<2; y++) {
        for (int x = -1; x<2; x++) {
            if (x != 0 || y != 0) {
                n[k] = texelFetch(S, clamp(c+ivec2(x, y), ivec2(0), ivec2(269, 479)), 0).rgb;
                if (same(n[k], o.rgb)) mine++;
                k++;
            }
        }
    }
    bool land = o.a>5.5 && o.a<7.5, plate = o.a>19.;
    if (mine>(land ? 2 : plate ? 1 : 0) || (!plate && dot(glow.rgb, vec3(1))>.05)) return;
    int best = 0, at = 0;
    for (int i = 0; i<8; i++) {
        int m = 0;
        for (int j = 0; j<8; j++) {
            if (same(n[i], n[j])) m++;
        }
        if (m>best) {
            best = m;
            at = i;
        }
    }
    if (best>=3) o.rgb = n[at];
}
'''

BLUR = '''#version 430
uniform sampler2D S;
uniform vec2 d;
out vec4 o;
void main() {
    vec2 uv = gl_FragCoord.xy/vec2(270., 480.);
    vec3 s = vec3(0);
    float w = 0.;
    for (int i = -14; i<=14; i++) {
        float g = exp(-float(i*i)/46.)+.18*exp(-float(i*i)/160.);
        s += texture(S, uv+d*float(i)).rgb*g;
        w += g;
    }
    o = vec4(s/w, 1);
}
'''

FINAL = '''#version 430
uniform sampler2D S, B;
uniform float bloom;
out vec4 o;
void main() {
    vec2 uv = gl_FragCoord.xy/vec2(1080., 1920.);
    vec3 k = texelFetch(S, ivec2(gl_FragCoord.xy)/4, 0).rgb+texture(B, uv).rgb*bloom
        *(texelFetch(S, ivec2(gl_FragCoord.xy)/4, 0).a>19. && texelFetch(S, ivec2(gl_FragCoord.xy)/4, 0).a<2999. ? .4
        : 1.);
    vec2 v = uv-.5;
    k *= 1.-.45*dot(v, v);
    o = vec4(pow(clamp(k, 0., 1.), vec3(1./2.2)), 1);
}
'''

# The light between the peaks grows into a window and space is behind it. Dithered, no flash.
WINDOW = '''#version 430
''' + NOISE + PAINT + FLAT + '''
uniform sampler2D A, GA, B, GB;
uniform vec2 hub;
uniform float R;
layout(location = 0)out vec4 o;
layout(location = 1)out vec4 glow;
void main() {
    ivec2 c = cel();
    float d = length((vec2(c)-hub)*vec2(1., .92)), w = min(8.+R*.30, 58.);
    bool within = d<R+w*(bayer(c)-.5);
    o = within ? texelFetch(B, c, 0) : texelFetch(A, c, 0);
    glow = within ? texelFetch(GB, c, 0) : texelFetch(GA, c, 0);
    float e = (d-R)/(w*.42), l = exp(-e*e)*(1.-smoothstep(30., 210., R))*.50;
    if (l>bayer(c+ivec2(2, 1))+.12) {
        int i = within ? ICE+4 : DAWN+3;
        vec3 k = hx(PALETTE[i]);
        o = vec4(k, 3500.);
        glow = vec4(k*.10, 1.);
    }
}
'''


# ---- scene

class Scene:
    def __init__(self):
        c = self.ctx = moderngl.create_standalone_context(require=430)
        self.gpu = c.info["GL_RENDERER"]
        near = (moderngl.NEAREST, moderngl.NEAREST)

        def tex(size, kind="f2", filt=None):
            t = c.texture(size, 4, dtype=kind)
            if filt:
                t.filter = filt
            return t

        def pair(size=(GW, GH), kind="f2", filt=None):
            t = [tex(size, kind, filt) for _ in range(2)]
            return t, c.framebuffer(t)

        self.solid = [tex((W, H), "f4", near) for _ in range(3)]            # place + kind, normal + heat, map direction + plate
        self.f_solid = c.framebuffer(self.solid, c.depth_texture((W, H)))
        self.art = tex((W, H), "f4", near)
        self.f_art = c.framebuffer([self.art])
        self.dots = tex((GW, GH), "f4", near)
        self.mem = {}
        for name in ("space", "ground"):        # both space scenes go on with the same memory
            votes = [tex((GW, GH), "f4", near) for _ in range(2)]
            pic, f_pic = pair()
            self.mem[name] = dict(votes=votes, f_votes=[c.framebuffer([x]) for x in votes], pic=pic, f_pic=f_pic, tick=0)
        self.raw, self.f_raw = pair()
        self.mix, self.f_mix = pair()
        self.soft = [tex((GW, GH)) for _ in range(2)]
        for x in self.soft:
            x.repeat_x = x.repeat_y = False
        self.f_soft = [c.framebuffer([x]) for x in self.soft]
        self.f_out = c.framebuffer([c.texture((W, H), 3)])

        self.cells, self.tidy, self.blur, self.final = map(self.quad, (CELLS, TIDY, BLUR, FINAL))
        self.vote, self.window = self.quad(VOTE), self.quad(WINDOW)
        self.far, self.wreckage, self.ground = self.quad(APPROACH), self.quad(WRECK), self.quad(LAND)

        self.maps = [self.image("day.jpg"), self.image("night.jpg", 1), self.image("clouds_a.jpg", 1), self.image("clouds_b.jpg", 1)]
        g = np.random.default_rng(4)
        self.star, self.lum = unit(g.normal(0, 1, (15000, 3))), g.random(15000)
        self.build_plates()
        self.build_ground()
        self.at = self.pic = None

    # ---- small helpers

    def quad(self, fs):
        p = self.ctx.program(vertex_shader=QUAD, fragment_shader=fs)
        return p, self.ctx.vertex_array(p, [])

    @staticmethod
    def put(p, **kw):
        for k, v in kw.items():
            if k in p:
                if isinstance(v, np.ndarray):
                    p[k].write(v.astype("f4").tobytes())
                else:
                    p[k].value = v

    def image(self, name, comps=3):
        s = pygame.image.load(os.path.join(DATA, name))
        raw = pygame.image.tobytes(s, "RGB")
        if comps == 1:
            raw = np.frombuffer(raw, np.uint8)[::3].tobytes()
        t = self.ctx.texture(s.get_size(), comps, raw, alignment=1)
        t.build_mipmaps()
        t.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        t.anisotropy = 16.
        t.repeat_y = False
        return t

    def heavy(self, prog, strips):
        """full screen in strips, so a slow pass doesn't block the graphics card"""
        self.f_art.use()
        for i in range(strips):
            a, b = H * i // strips, H * (i + 1) // strips
            self.f_art.scissor = (0, a, W, b - a)
            prog[1].render(moderngl.TRIANGLES, 3)
            self.ctx.finish()
        self.f_art.scissor = None

    def draw(self, prog, fbo, tex, **u):
        for i, (k, x) in enumerate(tex.items()):
            x.use(i)
            u[k] = i
        self.put(prog[0], **u)
        fbo.use()
        prog[1].render(moderngl.TRIANGLES, 3)

    def earth(self):
        for i, t in enumerate(self.maps):
            t.use(i)
        return dict(day=0, night=1, cloud0=2, cloud1=3, RES=(W, H))

    # ---- plates, cores and stones: where each one is only depends on the time

    def build_plates(self):
        c, g, s12 = self.ctx, np.random.default_rng(3), np.random.default_rng(12)
        V, T, base = [], [], 0
        P = self.p = {k: [] for k in "seed angle wide u jump fly axis spin size dim r home".split()}
        rim = math.acos(.87)
        for w, s in ((0, 1.), (1, -1.)):
            v, tri, sd = shell(N, 11 + w)
            B = np.array((1., s, s))
            ang = np.arccos(np.clip(sd[:, 1], -1, 1))
            inside = ang < rim + .03                                        # plates at the impact are thin chips
            i = v[:, 7].astype(int)
            thin = np.where(inside, .22, 1.)[i]
            body = v[:, 3:6] * (1 - (1 - np.linalg.norm(v[:, :3], axis=1)) * thin)[:, None]
            V.append(np.column_stack([body * B, v[:, 3:6] * B, v[:, 3:6] * B, v[:, 6], i + w * N]))
            T.append(tri + base)
            base += len(v)
            P["seed"].append(sd * B)
            P["angle"].append(ang)
            P["wide"].append(inside)
            P["u"].append(g.uniform(.7, 1.1, N))
            P["jump"].append(g.uniform(.02, .15, N))
            P["fly"].append((unit(sd * (1, 0, 1)) * g.uniform(.45, 1.7, N)[:, None] - np.outer(g.uniform(0, .3, N), (0, 1, 0))) * B)
            P["axis"].append(g.normal(0, 1, (N, 3)))
            P["spin"].append(np.where(inside, g.uniform(0, 6, N), g.normal(0, .30, N)))
            P["size"].append(np.where(inside, g.uniform(.35, .8, N), 0))
            P["dim"].append(1 - g.uniform(.1, .8, N) * inside)
            # place in the spiral: the first 170 stay big, the rest are splinters
            P["r"].append(np.stack(spiral(N, w, s12), 1))
            face = unit(np.array((.25, .20, 1.)) + s12.normal(0, .50, (N, 3)))      # most of them show us their outside
            cr = np.cross(sd * B, face)
            q = qmul(quat(s12.normal(0, 1, (N, 3)), s12.normal(0, .35, N)),
                     quat(cr + 1e-6, np.arctan2(np.linalg.norm(cr, axis=1), (sd * B * face).sum(1))))
            big = (.45 + .85 * s12.random(N) ** 1.6) * np.where(np.arange(N) < 170, 1.25, .42)
            P["home"].append(np.column_stack([q, big * np.clip(.35 + .30 * P["r"][-1][:, 3], .4, 1.), s12.uniform(.6, 1.1, N),
                                              s12.normal(0, .30, N), s12.normal(0, 1, (N, 3))]))
        for k in P:
            P[k] = np.concatenate(P[k])
        q, tri = ball()
        for j in (0, 1):
            V.append(np.column_stack([q, q, q, np.zeros(len(q)), np.full(len(q), 2 * N + j)]))
            T.append(tri + base)
            base += len(q)
        V, T = np.concatenate(V).astype("f4"), np.concatenate(T).astype("i4")
        self.p_plate = c.program(vertex_shader=PLATE_VS, fragment_shader=PLATE_FS)
        self.plates = c.vertex_array(self.p_plate, [(c.buffer(V.tobytes()), "3f 3f 3f 2f", "p", "q", "nr", "k")], c.buffer(T.tobytes()))
        self.pose = c.buffer(reserve=(2 * N + 2) * 64)

        n = ROCKS
        a, r = g.uniform(0, 2 * np.pi, n), .55 + 2.2 * g.random(n) ** 1.3
        s = .007 + .040 * g.random(n) ** 7
        w = g.integers(0, 2, n)
        q = np.stack(spiral(n, w, s12), 1)
        self.rock = dict(a=a, r=r, z=g.normal(0, 1, n) * (.04 + .15 * (r - .45)), s=s, w=w, q=q, axis=g.normal(0, 1, (n, 3)),
                         t0=g.uniform(0, 6, n), sp=g.normal(0, 1.1, n), h=g.normal(0, .2, n), d0=535 + 60 * g.random(n),
                         d1=684 + 40 * g.random(n), end=unit(g.normal(0, 1, (n, 3))))
        self.p_rock = c.program(vertex_shader=ROCK_VS, fragment_shader=PLATE_FS)
        self.stones = []
        for k in range(4):
            b = c.buffer(reserve=len(range(k, n, 4)) * 40)
            self.stones.append((c.vertex_array(self.p_rock, [(c.buffer(pebble(k).tobytes()), "3f", "v"),
                                                             (b, "3f 3f 4f/i", "P", "A", "K")]), b))

        # which side of the planets we see, during the collision and in the first frame
        eye3, eye1 = np.array((0, .25, 7.4)), np.array((0, 0, 7.2))
        self.MC = [facing(34, 30, eye3 - (0, -.87, 0), (0, 1, 0), 8), facing(14, -74, eye3 - (0, .87, 0), (0, 1, 0), -10)]
        self.MA = [facing(30, 33, eye1 - PAIR[0], (0, 1, 0), 8), facing(18, -66, eye1 - PAIR[1], (0, 1, 0), -14)]
        # a rotation has two quaternions; the one for the short way is chosen once, so no plate flips over later
        b, s = self.burst(590)[1], self.swirl(590)[1]
        self.sign1 = np.where((b * s).sum(1) < 0, -1., 1.)
        m = qmix(b, s, np.ones(2 * N), self.sign1)
        flip = np.where((m * s).sum(1) < 0, -1., 1.)
        self.sign2 = np.where((self.swirl(740)[1] * flip[:, None] * self.homing(740)[1]).sum(1) < 0, -1., 1.)

    def burst(self, f):
        """the collision: cracks, plates that lift, chips that fly"""
        P, q = self.p, pace(f)
        h = 1 - .13 * q
        k = (shock(P["angle"], math.acos(min(h, 1)), 1.41 * q).clip(0, 1) * P["u"]).clip(0, 1)
        wide = P["wide"]
        side = np.where(np.arange(2 * N) < N, -1., 1.)
        move = np.where(wide[:, None], P["fly"] * q * .34, lift(P["seed"], k, P["jump"]))
        out = P["seed"] * (.40 * ease(500, 620, f - 26 * P["angle"] / np.pi) * (.6 + .5 * P["u"]))[:, None]     # opens like a flower
        at = P["seed"] * .93 + move + out + np.outer(side * h, (0, 1, 0))
        rot = quat(P["axis"], P["spin"] * np.where(wide, q, k ** 1.3))
        size = np.where(wide, 1 + (P["size"] - 1) * min(q, 1), 1 - .20 * k)
        return at, rot, size, k ** .75 * P["dim"], h

    def swirl(self, f):
        r, h = self.p["r"], self.p["home"]
        U = unit(np.cross(AXIS, (.13, .2, 1.)))
        V = np.cross(AXIS, U)
        a = SPIN * (f - 660) / 60
        x, y = r[:, 0] * math.cos(a) - r[:, 1] * math.sin(a), r[:, 0] * math.sin(a) + r[:, 1] * math.cos(a)
        at = np.outer(x, U) + np.outer(y, V) + np.outer(r[:, 2], AXIS)
        rot = qmul(quat(h[:, 7:10], h[:, 6] * (f - 660) / 60), h[:, :4])
        return at, rot, h[:, 4], (1.05 - .46 * r[:, 3]).clip(0, 1) * h[:, 5]

    def spun(self, w, df):
        """the day of a planet goes on; the upside-down one turns the other way"""
        a = math.radians(DAY * df / 60) * (1 if w == 0 else -1)
        c, s = math.cos(a), math.sin(a)
        return np.array(((c, 0, s), (0, 1, 0), (-s, 0, c)))

    def hearts(self, f):
        """the core splits in two: middle, radius and rotation of the new worlds"""
        d = hermite(f, ((690, 0., 0.), (776, 2.42, 0.), (840, 2.096, -.00183))) if f > 690 else 0.
        to = unit(PAIR[1] - PAIR[0])
        mid = PAIR.mean(0) * ease(690, 800, f)
        n = slerp(AXIS, to, ease(690, 812, f))
        c = np.stack([mid - n * d / 2, mid + n * d / 2])
        return c, .34 + .615 * ease(690, 780, f), [self.spun(w, f - EVENTS) for w in (0, 1)]

    def homing(self, f):
        """every plate goes back to its own place on its own world"""
        c, _, R = self.hearts(f)
        w = np.repeat((0, 1), N)
        m = [R[k] @ self.MA[k].T @ self.MC[k] for k in (0, 1)]
        at = np.concatenate([self.p["seed"][w == k] * .93 @ m[k].T + c[k] for k in (0, 1)])
        return at, np.concatenate([np.tile(qmat(m[k]), (N, 1)) for k in (0, 1)])

    def state(self, f):
        """all plates, cores and stones at the moment f"""
        P, w = self.p, np.repeat((0, 1), N)
        at, rot, size, heat, h = self.burst(f)
        near = P["angle"] / np.pi
        axis = np.tile(AXIS, (2 * N, 1))
        c = np.array(((0, -h, 0), (0, h, 0))) * (1 - ease(540, 640, f))
        R = .955 + (.34 - .955) * ease(540, 640, f)
        if f > 524:                                                         # into the spiral
            e = ease(0, 118, f - 524 - 36 * near)
            s, sr, ss, sh = self.swirl(f)
            at = at * (1 - e[:, None]) + turn(quat(axis, -(1 - e) * 1.3), s) * e[:, None]
            rot = qmix(rot, sr, e, self.sign1)
            size = size + (ss - size) * e
            heat = heat + (sh - heat) * e
        if f > 684:                                                         # and home again
            c, R, _ = self.hearts(f)
            u = ease(0, 70, f - 684 - 45 * (1 - near))
            s, sr = self.homing(f)
            at = turn(quat(axis, u * 1.2), at) * (1 - u[:, None]) + s * u[:, None]
            rot = qmix(rot, sr, u, self.sign2)
            size = size + (1 - size) * u
            heat = (heat + (.60 - heat) * np.maximum(u, ease(684, 750, f) * .5)) * (1 - ease(0, 44, f - 762 - 18 * (1 - near)))
        for k in (0, 1):                                                    # no plate goes through a core
            v = at - c[k]
            d = np.linalg.norm(v, axis=1)
            at = c[k] + v * np.maximum(1, .9738 * R / np.maximum(d, 1e-6))[:, None]

        g, q = self.rock, pace(f)
        ring = math.sqrt(max(1 - h * h, 0))
        rr = ring + (g["r"] - .49) * q * .62
        rp = np.stack([np.cos(g["a"]) * rr, g["z"] * q, np.sin(g["a"]) * rr], 1)
        rh = .95 - .40 * (rr - .5) + g["h"]
        if f > 528:
            e = ease(0, 110, f - g["d0"])
            a = SPIN * (f - 660) / 60 - (1 - e) * 1.3
            U = unit(np.cross(AXIS, (.13, .2, 1.)))
            V, s = np.cross(AXIS, U), g["q"]
            x, y = s[:, 0] * np.cos(a) - s[:, 1] * np.sin(a), s[:, 0] * np.sin(a) + s[:, 1] * np.cos(a)
            rp = rp * (1 - e[:, None]) + (x[:, None] * U + y[:, None] * V + s[:, 2:3] * AXIS) * e[:, None]
            rh = rh + (1.15 - .45 * s[:, 3] + g["h"] * .6 - rh) * e
        if f > 684:
            u = ease(0, 70, f - g["d1"])
            rp = (turn(quat(np.tile(AXIS, (ROCKS, 1)), u * 1.2), rp) * (1 - u[:, None])
                  + (c[g["w"]] + g["end"] * .6 * R) * u[:, None])
        grow = ease(462 + 50 * g["d0"] / 595, 560, f) if f < 600 else 1.
        stones = np.column_stack([rp, g["axis"], g["s"] * grow, g["t0"] + g["sp"] * (f - KISS) / 60, rh.clip(0, 1.1), g["s"]])

        pose = np.zeros((2 * N + 2, 16), "f4")
        pose[:-2, :3], pose[:-2, 3], pose[:-2, 4:8], pose[:-2, 8:11] = at, size, rot, P["seed"] * .93
        pose[:-2, 12], pose[:-2, 13], pose[:-2, 14] = heat.clip(0, 1), w + 1, np.tile(np.arange(N), 2)
        pose[-2:, :3], pose[-2:, 3], pose[-2:, 7], pose[-2:, 12], pose[-2:, 13] = c, R, 1, .9, 5
        return pose, stones, c, h, ring

    # ---- space

    def camera(self, f):
        mid = PAIR.mean(0)
        if f < 200:                                                         # towards the light, faster and faster
            t = f / 60
            z = 7.2 * math.exp(-.26 * t - .150 * t ** 3)
            return Cam(mid + orbit((0, 0, z), 6 * t) - (0, 0, mid[2] * math.exp(-t)), mid, 2800, -2.5 * t)
        z = math.exp(hermite(f, ((450, math.log(5.2), .0045), (530, math.log(7.6), .0030), (690, math.log(9.3), 0.),
                                 (840, math.log(7.2), -.00433))))
        roll = hermite(f, ((450, -18., .02), (520, -15., .10), (610, 6., .28), (670, 22., .06), (720, 21., -.12), (840, 0., -.0417)))
        o = 5.25 * math.sin(2 * math.pi * (f - 510) / 330) if f > 510 else .1 * (f - 510)
        k = ease(690, 838, f)
        y = .25 * (1 - ease(520, 650, f))
        return Cam(mid * k + orbit((0, y, z), o) - (0, 0, mid[2] * k), mid * k, 2950 - 50 * ease(510, 660, f) - 100 * k, roll,
                   120 * (1 - ease(510, 660, f)))

    @staticmethod
    def sunny(f):
        a, c, s = map(unit, ((.80, .22, .56), (.74, .30, .60), (.70, .40, .60)))
        return a if f < 200 else slerp(slerp(c, s, ease(510, 660, f)), a, ease(690, 836, f))

    @staticmethod
    def tide(f):
        """strength of the light between the worlds"""
        return 1.35 + .85 * ease(-20, 95, f) - .85 * ease(-20, 95, 0) if f < 200 else 1.35 * ease(748, 800, f)

    def stars(self, cam):
        """stars belong to a direction, so they stay in the sky when the camera turns"""
        d = np.zeros((GH, GW, 4), "f4")
        p = cam.cell(self.star * 1e4 + cam.eye)
        ok = (p[:, 2] > 0) & (abs(p[:, 0] - 135) < 140) & (abs(p[:, 1] - 240) < 245)

        def put(i, j, tone, glow):
            if 0 <= i < GW and 0 <= j < GH:
                d[j, i] = tone, glow, 9999, 1

        for (x, y, _), u in zip(np.floor(p[ok]).astype(int), self.lum[ok]):
            if u > .91:                                                       # the brightest have four points
                for i, j in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    put(x + i, y + j, 34, .1)
                    put(x + 2 * i, y + 2 * j, 32, .0)
                put(x, y, 35, .4)
            else:
                put(x, y, 35 if u > .75 else 33 if u > .43 else 32, .3 if u > .75 else 0)
        return d

    def space(self, f):
        """two whole worlds: the beginning, and the end once all plates are home"""
        cam = self.camera(f)
        df = f if f < 200 else f - EVENTS
        n = unit(PAIR[1] - PAIR[0])
        if f < 200:
            D = 2.008 + .088 * math.exp(-1.25 * df / 60)
            c = [PAIR.mean(0) - n * D / 2, PAIR.mean(0) + n * D / 2]
        else:
            c = self.hearts(f)[0]
        M = [self.MA[w] @ self.spun(w, df).T for w in (0, 1)]
        self.put(self.far[0], **cam.uniforms(), **self.earth(), C0=tuple(c[0]), C1=tuple(c[1]), M0=M[0].T, M1=M[1].T, TH=.66,
                 tide=self.tide(f), airy=1., sun=tuple(self.sunny(f)))
        self.past(self.far, "space")
        self.heavy(self.far, 4)
        return self.stars(cam), dict(hub=self.hub(cam, PAIR.mean(0)), hubk=0.)

    def wreck(self, f):
        """everything between the touch and the two new worlds"""
        c = self.ctx
        cam = self.camera(f)
        pose, stones, C, h, ring = self.state(f)
        self.pose.write(pose.tobytes())
        self.pose.bind_to_storage_buffer(3)
        for k, (_, b) in enumerate(self.stones):
            b.write(stones[k::4].astype("f4").tobytes())
        for p in (self.p_plate, self.p_rock):
            self.put(p, **cam.uniforms())
        self.f_solid.use()
        self.f_solid.clear(0, 0, 0, 0, depth=1.)
        c.enable_only(moderngl.DEPTH_TEST)
        self.plates.render()
        for va, b in self.stones:
            va.render(instances=b.size // 40)
        c.enable_only(moderngl.NOTHING)

        S = lambda a, b: float(ease(a, b, f))
        M = [self.MA[w] @ self.spun(w, f - EVENTS).T for w in (0, 1)] if f > 684 else self.MC
        b = (.35 + .65 * S(450, 505)) * (1 - S(548, 625))
        self.put(self.wreckage[0], **cam.uniforms(), **self.earth(), gp=4, gn=5, gq=6, C0=tuple(C[0]), C1=tuple(C[1]),
                 M0=M[0].T, M1=M[1].T, Q0=self.MC[0].T, Q1=self.MC[1].T, sun=tuple(self.sunny(f)),
                 K=(0., 0., .3 * (1 - S(530, 620))), AX=tuple(slerp((0, 1, 0), AXIS, S(530, 660))), ring=ring,
                 burst=b, rays=b * (.35 + .75 * S(455, 520)), away=S(516, 610) * (1 - S(735, 795)),
                 shd=(1 - S(520, 580)) + S(776, 826), dA=.42 * S(468, 540) * (1 - S(540, 640)),
                 dB=S(540, 640) * (1 - S(745, 775)), reach=max(pace(f), .05), shr=(.35 + .65 * S(540, 650)) * (1 - .80 * S(690, 772)),
                 phi=SPIN * (f - 660) / 60, flow=.0075 * (f - KISS), TH=.66 + .5 * S(528, 640) - .5 * S(745, 826),
                 tide=max(self.tide(f), 1.5 * (1 - S(462, 520))) if f < 600 else self.tide(f), airy=S(776, 826) + 1 - S(505, 570))
        for i, x in enumerate(self.solid):
            x.use(4 + i)
        self.past(self.wreckage, "space")
        self.heavy(self.wreckage, 8)
        return self.stars(cam), dict(hub=self.hub(cam, (0, 0, 0)), hubk=float(S(464, 500) * (1 - S(740, 800))))

    # ---- ground

    def land(self, name):
        """height map in kilometers with the peak in the middle; stored as whole meters, as steps from west to east"""
        z = np.load(os.path.join(DATA, name + ".npz"))
        h = np.cumsum(z["steps"], axis=1, dtype="i2").astype("f4") / 1000
        n = len(h)
        cx, cy = (int(v * n) for v in z["centre"])
        w = h[cy - 90:cy + 90, cx - 90:cx + 90]
        y, x = np.unravel_index(w.argmax(), w.shape)
        t = self.ctx.texture((n, n), 1, h.tobytes(), dtype="f4")
        t.build_mipmaps()
        t.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        return t, h, ((cx - 90 + x + .5) / n, (cy - 90 + y + .5) / n, float(z["metres"]) / 1000), float(w.max())

    def build_ground(self):
        lands = [self.land(k) for k in ("erciyes", "rainier")]
        self.dem = [k[0] for k in lands]
        (mL, mU), (self.low, self.high) = [[k[i] for k in lands] for i in (2, 3)]
        a = np.radians(150)
        self.vs = 1.45                                                      # heights are a bit exaggerated
        self.put(self.ground[0], demL=0, demU=2, RES=(W, H), mL=mL, mU=mU, vs=self.vs,
                 turn=(np.cos(a), np.sin(a), -np.sin(a), np.cos(a)), sun=tuple(unit((-.84, .26, -.36))))
        g, n = np.random.default_rng(8), 150                                # snow leaves both mountains and meets in the light
        s = self.snow = dict(up=np.arange(n) % 2, a=g.uniform(0, 2 * np.pi, n), r=g.uniform(.25, 1.9, n), t=g.random(n),
                             life=g.uniform(130, 210, n), rare=g.random(n), h=np.zeros(n))
        p = np.stack([np.cos(s["a"]), np.sin(s["a"])], 1) * s["r"][:, None]
        rot = np.array(((np.cos(a), -np.sin(a)), (np.sin(a), np.cos(a))))
        for k, (_, h, m, _) in enumerate(lands):
            q = p if k == 0 else p @ rot.T
            j = np.clip((np.array(m[:2]) + q / m[2]) * len(h), 0, len(h) - 1).astype(int)
            s["h"] = np.where(s["up"] == k, h[j[:, 1], j[:, 0]] * self.vs, s["h"])

    @staticmethod
    def breath(f):
        """held breath: just before the peaks touch, snow and clouds slow down to a quarter"""
        return f - .75 * (max(f - 438, 0) - 10 * (1 - math.exp(-max(f - 438, 0) / 10)))

    def country(self, f):
        keys = ((96, (-1.4, 2.75, -33.5), (.010, -.002, .0165)), (316, (.6, 2.40, -30.), (.007, -.0012, .0175)),
                (450, (1.3, 2.28, -27.5), (.004, -.0006, .0195)))
        eye = np.array(hermite(f, keys) if f <= 450 else np.array(keys[2][1]) + (f - 450) * np.array(keys[2][2]), float)
        vs, d2 = self.vs, (eye[0] ** 2 + eye[2] ** 2) / 1500
        gap = 7.2 * max(1 - (f - 96) / 358, 0) ** 1.5 + .12 * (1 - ease(380, 449, f))
        gy = self.low * vs - d2 + gap / 2                                   # the middle between the peaks
        cam = Cam(eye, (0, gy, 0), 3150 * math.exp(-.42 * (1 - ease(90, 400, f))), up=120)
        horizon = cam.cell(eye + np.array((-eye[0], 0, -eye[2])))[1]
        hub = self.hub(cam, (0, gy, 0))
        for i, x in enumerate(self.dem):
            x.use(2 * i)
        t = self.breath(f)
        self.put(self.ground[0], **cam.uniforms(), gap=(round(hub[0]) * 4, round(hub[1]) * 4), gy=gy,
                 top=(self.low + self.high) * vs - 2 * d2 + gap, amp=min(max(1.18 - .08 * gap, .74), 1.18),
                 wide=36 - 12 * ease(428, 449, f) + 30 * ease(449, 500, f), drift=t / 60 * 3.2, pan=float((eye[0] - .6) * 40),
                 rise=float(np.clip(180 - horizon, -20, 90)), tide=t, win=float(np.interp(f, (104, 316, 440), (.68, .53, .42))))
        self.past(self.ground, "ground")
        self.heavy(self.ground, 8)
        return self.flakes(cam, t, f, gy, gap, d2), dict(hub=hub, hubk=0.)

    def flakes(self, cam, t, f, gy, gap, d2):
        """snow with two gravities: from below it rises, from above it falls"""
        s = self.snow
        d = np.zeros((GH, GW, 4), "f4")
        k = (t / s["life"] + s["t"]) % 1
        born = f - k * s["life"]
        e = k * k * (3 - 2 * k)
        a = s["a"] + 1.1 * e
        r = s["r"] * (1 - e) + .02
        y0 = np.where(s["up"] == 0, s["h"] - d2, (self.low + self.high) * self.vs - d2 + gap - s["h"])
        at = np.stack([np.cos(a) * r, y0 + (gy - y0) * k ** 1.4, np.sin(a) * r], 1)
        show = s["rare"] < np.interp(born, (60, 250, 430), (.25, .6, 1.))
        dist = np.linalg.norm(at - cam.eye, axis=1)
        for (x, y, _), q, v, m in zip(np.floor(cam.cell(at)).astype(int), dist, k, show):
            if m and 0 <= x < GW and 0 <= y < GH and v < .985:
                d[y, x] = (41 if v < .55 else 65), .15 + .25 * v, q - .15, 1
        return d

    # ---- palette numbers -> cells -> glow -> picture

    @staticmethod
    def hub(cam, p):
        return tuple(float(v) for v in cam.cell(np.asarray(p, float))[:2])

    def past(self, prog, name):
        """give the shader the cells of the last tick"""
        self.name, m = name, self.mem[name]
        m["votes"][1 - (m["tick"] & 1)].use(9)
        self.put(prog[0], PREV=9)

    def paint(self, dots, u, veil):
        m = self.mem[self.name]
        self.ctx.enable_only(moderngl.NOTHING)
        self.dots.write(dots.tobytes())
        new = m["tick"] & 1
        m["tick"] += 1
        self.draw(self.vote, m["f_votes"][new], dict(ART=self.art, PREV=m["votes"][1 - new]))
        self.draw(self.cells, self.f_raw, dict(V=m["votes"][new], ART=self.art, DOTS=self.dots), veil=tuple(map(float, veil)), **u)
        self.draw(self.tidy, m["f_pic"], dict(S=self.raw[0], SHINE=self.raw[1]))
        return m["pic"]

    def develop(self, pic, bloom):
        self.draw(self.blur, self.f_soft[0], dict(S=pic[1]), d=(1 / GW, 0))
        self.draw(self.blur, self.f_soft[1], dict(S=self.soft[0]), d=(0, 1 / GH))
        self.draw(self.final, self.f_out, dict(S=pic[0], B=self.soft[1]), bloom=bloom)
        return np.frombuffer(self.f_out.read(components=3, alignment=1), "u1").reshape(H, W, 3)[::-1]

    def picture(self, film):
        f, veil = clock(film), (0, 0, 1, 0)
        if 70 <= f < 126:                                                   # through the cloud
            veil = (np.clip((f - 70) / 26, 0, 1), np.clip((f - 97) / 28, 0, 1), math.exp((f - 70) / 42) * .8, .2 + .8 * ease(84, 106, f))
        if f < 98 or f >= 830:
            return self.develop(self.paint(*self.space(f), veil), 1.)
        if film >= TOUCH + OPEN:
            return self.develop(self.paint(*self.wreck(f), veil), 1.05)
        dots, u = self.country(f)
        pic = self.paint(dots, u, veil)
        if film <= TOUCH:
            return self.develop(pic, 1.)
        new = self.paint(*self.wreck(f), veil)
        k = (film - TOUCH) / OPEN
        self.draw(self.window, self.f_mix, dict(A=pic[0], GA=pic[1], B=new[0], GB=new[1]), hub=u["hub"],
                  R=float(2 + 380 * k * k * (1.35 - .35 * k)))
        return self.develop(self.mix, 1.05)

    def render(self, k):
        """One frame of the video as an RGB array. The picture changes every second frame, in the fast parts every frame."""
        k %= FRAMES
        if not (60 <= k < 150 or TOUCH - 4 <= k < TOUCH + OPEN + 4):
            k -= k % 2
        if k != self.at:
            self.at, self.pic = k, self.picture(k)
        return self.pic

    def warm(self, k, n=60):
        """the cells remember what they were, so the frames before k are drawn first"""
        for m in self.mem.values():
            for f in m["f_votes"]:
                f.use()
                f.clear(-9, 0, 0, 0)
        self.at = None
        for j in range(k - n, k):
            self.render(j)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scale", type=float, default=None, help="live window scale")
    ap.add_argument("--snap", help="save PNGs at these seconds and exit, e.g. 0,6,9.8")
    ap.add_argument("--out", default="snaps", help="output folder for --snap")
    ap.add_argument("--video", help="save as 60 fps mp4 (needs ffmpeg)")
    args = ap.parse_args()

    t0 = time.perf_counter()
    sc = Scene()
    print(f"ready in {time.perf_counter() - t0:.1f}s, {sc.gpu}")

    if args.snap:
        os.makedirs(args.out, exist_ok=True)
        for s in sorted(float(v) for v in args.snap.split(",")):
            k = round(s * FPS)
            sc.warm(k)
            p = os.path.join(args.out, f"two_worlds_{s:05.2f}.png")
            pygame.image.save(pygame.image.frombuffer(sc.render(k).tobytes(), (W, H), "RGB"), p)
            print(f"saved {p}")
        return

    if args.video:
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
               "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709",
               "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
               "-c:v", "libx264", "-preset", "medium", "-crf", "15", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", args.video]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        t1 = time.perf_counter()
        sc.warm(0)
        for i in range(FRAMES):
            proc.stdin.write(sc.render(i).tobytes())
            if i % 60 == 0:
                print(f"\r{i / FPS:5.1f}/{FRAMES / FPS:.1f} s", end="", flush=True)
        proc.stdin.close()
        if proc.wait():
            raise SystemExit("ffmpeg failed")
        print(f"\nwrote {args.video} ({time.perf_counter() - t1:.1f}s)")
        return

    pygame.init()
    scale = args.scale or min(1.0, (pygame.display.Info().current_h - 120) / H)
    win = pygame.display.set_mode((int(W * scale), int(H * scale)))
    pygame.display.set_caption("two worlds")
    tick = pygame.time.Clock()
    sc.warm(0)
    start = time.perf_counter()
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                return
            if e.type == pygame.KEYDOWN and e.key == pygame.K_SPACE:
                start = time.perf_counter()
        im = sc.render(int((time.perf_counter() - start) * FPS))
        surf = pygame.image.frombuffer(im.tobytes(), (W, H), "RGB")
        win.blit(pygame.transform.smoothscale(surf, win.get_size()), (0, 0))
        pygame.display.flip()
        tick.tick(FPS)


if __name__ == "__main__":
    main()
