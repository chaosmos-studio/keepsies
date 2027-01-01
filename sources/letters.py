"""Every Keepsies letter, drawn once and shared by both cuts.

Three rules hold the family together. A stem is a plum: it swells toward its foot and its top is cut on the
tilt of the board. A flat bar is a board: level underneath or not, it always rises to the right. A counter is
a marble that has rolled to the high side of its bowl.
"""

from dataclasses import dataclass
from math import atan2, cos, degrees, hypot, pi, sin

import numpy as np
from shapely.geometry import LineString, Polygon, box
from shapely.ops import transform

from shapes import flip, marble, merge, oval, poly, radians, roll, rotate, scale, soften, tan, translate


@dataclass(frozen=True)
class Cut:
    stem: float      # width of an upright
    swell: float     # how much wider its foot is
    thin: float      # half the width of a hairline
    bar: float       # thickness of a board
    ball: float      # radius of a marble on the end of a stroke
    dot: float       # radius of a full stop
    corner: float
    x: float
    cap: float
    asc: float
    desc: float
    over: float
    round_w: float   # width of o
    arch_w: float    # width of n
    left: float      # bowl thickness on each side
    right: float
    top: float
    bottom: float
    turn: float      # how far a counter leans
    tilt: float
    groove: float    # half the width of the cut between a stem and its arch


DISPLAY = Cut(stem=170, swell=1.22, thin=36, bar=104, ball=84, dot=96, corner=44, x=540, cap=720, asc=775, desc=-215,
              over=12, round_w=578, arch_w=556, left=196, right=176, top=112, bottom=142, turn=-26, tilt=10, groove=15)
TEXT = Cut(stem=102, swell=1.10, thin=40, bar=84, ball=56, dot=62, corner=26, x=530, cap=710, asc=765, desc=-205,
           over=10, round_w=540, arch_w=500, left=107, right=102, top=83, bottom=91, turn=-14, tilt=7, groove=0)


def draw(c):
    """Return every base shape of a cut, by character."""
    S, H, X, CAP, ASC, O, D = c.stem, c.stem / 2, c.x, c.cap, c.asc, c.over, c.desc
    T, B, R = c.thin, c.ball, c.corner
    rise = tan(radians(c.tilt))
    fat = S > 130
    hair = T * 1.15
    lh, rh, th, bh = c.left / 2, c.right / 2, c.top / 2, c.bottom / 2
    HOLD = 2.3
    g = {}

    def stem(x, y0, y1, w=S, swell=c.swell, cut=True, corner=R):
        mid, half = x + w / 2, w / 2
        lift = half * rise if cut else 0
        sides = []
        for k in range(61):
            t = k / 60
            sides.append((half * (1 + (swell - 1) * (1 - t) ** 2.4), t))
        right = [(mid + h, y0 + (y1 + lift * 0.6 - y0) * t) for h, t in sides]
        left = [(mid - h, y0 + (y1 - lift * 1.4 - y0) * t) for h, t in sides]
        return poly(right + left[::-1], corner)

    def board(x0, x1, y, thick=c.bar, corner=None, flat=False, tilt=1.0):
        """A bar whose underside starts at y. A flat one sits level on the line and only its top rises."""
        up = (x1 - x0) * rise * tilt
        corner = min(thick * 0.42, R) if corner is None else corner
        if flat:
            return poly([(x0, y), (x1, y), (x1, y + thick + up * 0.5), (x0, y + thick - up * 0.5)], corner)
        return poly([(x0, y - up / 2), (x1, y + up / 2), (x1, y + up / 2 + thick), (x0, y - up / 2 + thick)], corner)

    def hole(x0, y0, x1, y1, L=c.left, Rt=c.right, Tp=c.top, Bt=c.bottom, turn=None, square=2.1, pane=False):
        """A counter. A pane is squared off against its stem, which keeps small text open."""
        left, right, low, high = x0 + L, x1 - Rt, y0 + Bt, y1 - Tp
        cx, cy, rx, ry = (left + right) / 2, (low + high) / 2, (right - left) / 2, (high - low) / 2
        if pane and not fat:
            return poly(merge(oval(cx, cy, rx, ry, 0, 2.3), box(left, low, cx, high)).exterior.coords, 16)
        turn = c.turn if turn is None else turn
        if rx > ry:
            turn *= -.6
        # A leaning oval is wider than an upright one, so most of what it gains is taken back.
        co, si = cos(radians(turn)) ** 2, sin(radians(turn)) ** 2
        wide = max((rx * rx * co - ry * ry * si) / (co - si), rx * rx * .3)
        high = max((ry * ry * co - rx * rx * si) / (co - si), ry * ry * .3)
        return oval(cx, cy, (rx * rx * .65 + wide * .35) ** .5, (ry * ry * .65 + high * .35) ** .5, turn, square)

    def bowl(x0, y0, x1, y1, square=2.2, **k):
        outer = oval((x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2, 0, square)
        return outer.difference(hole(x0, y0, x1, y1, **k))

    def lobe(x0, y0, x1, y1, square=2.4, **k):
        """A bowl whose left half is squared off behind a stem."""
        mid = x0 + (x1 - x0) * 0.42
        outer = merge(oval(mid, (y0 + y1) / 2, x1 - mid, (y1 - y0) / 2, 0, square), box(x0, y0, mid, y1)).intersection(box(x0, y0, x1, y1))
        return outer.difference(hole(x0, y0, x1, y1, pane=True, **k))

    def diag(x0, y0, x1, y1, w0, w1, corner=R):
        """A leaning stroke between two heights, its ends level, w0 wide at y0 and w1 wide at y1."""
        return poly([(x0 - w0 / 2, y0), (x0 + w0 / 2, y0), (x1 + w1 / 2, y1), (x1 - w1 / 2, y1)], corner)

    def leg(a, b, x0, x1):
        """A stroke that leaves another between points a and b and stands on the line."""
        sharp = Polygon([a, b, (x1, 0), (x0, 0)])
        return merge(soften(sharp, R), sharp.intersection(box(-500, R * 1.7, 2000, 2000)))

    def join(*shapes, concave=None, grooves=()):
        shape = soften(merge(*shapes), 0, R * 0.3 if concave is None else concave)
        for groove in grooves:
            shape = shape.difference(groove)
        return soften(shape, 9) if fat and grooves else shape

    def solid(*sharp, corner=R * .94):
        """Square-cut pieces merged first and rounded after, so no corner pokes out of a joint."""
        return soften(merge(*sharp), corner, R * .3)

    def carve(x, y, depth, lean=0):
        """The groove a marble leaves between a stem and the arch that springs from it."""
        if not c.groove:
            return box(0, 0, 0, 0)
        return roll((x + lean, y + 40, c.groove * 2.2, -90), (x, y - depth * .35, c.groove, -90), (x, y - depth, c.groove * 0.55, -90))

    W, N = c.round_w, c.arch_w

    # Lowercase
    g["o"] = bowl(0, -O, W, X + O)
    bx = H * 0.55
    bw = bx + W * 0.97
    g["b"] = join(stem(0, -5, ASC), bowl(bx, -5, bw, X + O, L=S - bx + S * 0.10),
                  poly([(S * .2, -5), (bw * .5, -5), (bw * .5, c.bottom * .6), (S * .2, c.bottom * .6)], 4))
    g["p"] = join(stem(0, D, X, swell=1.0), bowl(bx, -O, bw, X + O, L=S - bx))
    g["d"] = join(stem(bw - S, -5, ASC), bowl(0, -5, W * 0.97, X + O, Rt=W * 0.97 - bw + S * 1.10),
                  poly([(bw - S * .2, -5), (bw * .5, -5), (bw * .5, c.bottom * .6), (bw - S * .2, c.bottom * .6)], 4))
    g["q"] = join(stem(bw - S, D, X, swell=1.0), bowl(0, -O, W * 0.97, X + O, Rt=W * 0.97 - bw + S))
    gb = 30 if fat else 16
    g["g"] = join(stem(bw - S, 60, X, swell=1.0), bowl(0, gb, W * 0.97, X + O, Rt=W * 0.97 - bw + S, Bt=c.bottom * .82),
                  roll((bw - H, X * .5, H, -90), (bw - H, 30, H, -90), (bw * .50, D + hair - O, hair * 1.05, 180), (B * .95, D + B * 1.22, B * .95, 125, HOLD)))

    cw = W * 0.93
    g["c"] = join(roll((cw - B * 1.02, X * .695, B, 90, HOLD), (cw * .55, X + O - hair, hair, 180), (lh, X * .49, lh, -90),
                       (cw * .57, bh - O, bh, 0), (cw - T * .6, X * .255, T * .85, 62)))
    eye = X * (.455 if fat else .44)
    ebar = T * (.96 if fat else 1.0)
    ring = bowl(0, -O, W, X + O, Rt=c.right * .92, L=c.left * .96, Tp=c.top * .96, Bt=c.bottom * .96)
    slope = rise * .9
    sill = lambda x, side: eye + side * ebar + (x - W * .5) * slope * 1.1
    bar = Polygon([(lh, sill(lh, -1)), (W - rh * .7, sill(W - rh * .7, -1)), (W - rh * .7, sill(W - rh * .7, 1)), (lh, sill(lh, 1))])
    lip = c.bottom * .96 - O
    mouth = Polygon([(W * .36, sill(W * .36, -1)), (W * 1.3, sill(W * 1.3, -1)), (W * 1.3, lip + X * .26), (W * .95, lip + X * (.10 if fat else .16)), (W * .47, lip + 2), (W * .36, lip + X * .10)])
    g["e"] = soften(merge(ring, bar).difference(mouth), ebar * .82, R * .5)

    ab = B * (.80 if fat else .98)
    aw = W * 0.95
    g["a"] = join(stem(aw - S, -5, X * .52, cut=False),
                  roll((ab + S * .06, X * .768, ab, 90, HOLD), (aw * .47, X + O - hair, hair, 0), (aw - H, X * .60, H, -90), (aw - H, X * .3, H, -90)),
                  bowl(0, -5, aw - S * .35, X * (.585 if fat else .605), L=c.left * .84, Rt=S * .66, Tp=T * 1.9, Bt=c.bottom * .78, square=2.1),
                  poly([(aw - S * .2, -5), (aw * .45, -5), (aw * .45, c.bottom * .5), (aw - S * .2, c.bottom * .5)], 4))

    def arch(x0, w, peak=.60):
        """An arch that springs thin out of a stem and lands on a fat leg."""
        x1 = x0 + w
        return merge(roll((x0 + min(S * .74, S - T * .8 - 2), X * .60, T * .8, 88), (x0 + S + (w - S) * (peak - .12), X + O - th, th, 0), (x1 - H, X * .56, H, -90), (x1 - H, X * .30, H, -90)),
                     stem(x1 - S, 0, X * .62, cut=False))

    cut_at = lambda x, d=.19: carve(x, X, X * d, S * .03)
    g["n"] = join(stem(0, 0, X), arch(0, N), grooves=[cut_at(S * 1.0)])
    g["h"] = join(stem(0, 0, ASC), arch(0, N))
    mw = N * .91
    g["m"] = join(stem(0, 0, X), arch(0, mw), arch(mw - S, mw), grooves=[cut_at(S * 1.0)])
    rb = B * (.92 if fat else 1.0)
    g["r"] = join(stem(0, 0, X), roll((min(S * .74, S - T * .8 - 2), X * .58, T * .8, 88), (S + rb * .85, X + O - hair * 1.05, hair * 1.05, 0), (S + rb * 1.25, X + O - rb * 1.18, rb, -80, 1.6)),
                  grooves=[cut_at(S * 1.0, .15)])
    g["u"] = join(stem(N - S, 0, X), stem(0, X * .4, X, swell=1.0),
                  roll((H, X * .6, H, -90), (H, X * .42, H, -90), (N * .46, bh - O, bh, 0), (N - min(S * .74, S - T * .8 - 2), X * .40, T * .8, 86)),
                  grooves=[flip(cut_at(S * 1.06, .15), N / 2, X / 2)])
    g["ı"] = stem(0, 0, X)
    idot, gap = B * 1.12, (44 if fat else 62)
    lean = S * .12
    g["i"] = merge(g["ı"], marble(H + lean, X + idot + gap, idot))
    g["l"] = stem(0, 0, ASC)
    jx = B * (1.25 if fat else 1.8)
    g["ȷ"] = join(stem(jx, 0, X, swell=1.0), roll((jx + H, X * .5, H, -90), (jx + H, 20, H, -90), (jx + H * .1, D + hair - O, hair, 180), (jx - B * .72, D + B * .86 - O, B * .86, 178, 2.2)))
    g["j"] = merge(g["ȷ"], marble(jx + H + lean, X + idot + gap, idot))
    tx = S * (.42 if fat else .80)
    tw = tx + S + S * (.62 if fat else 1.2)
    g["t"] = join(stem(tx, X * .36, X + (ASC - X) * .62, swell=1.0),
                  roll((tx + H, X * .5, H, -90), (tx + H, X * .30, H, -90), (tx + S * (1.0 if fat else 1.25), bh * .78 - O, bh * .78, 0), (tw - T * .7, T * 1.5 - 4, T * 1.25, 14)),
                  board(0, tw, X - c.bar * .94, c.bar * .94))
    fx = S * (.36 if fat else .75)
    fb = B * .95
    g["f"] = join(stem(fx, 0, X, cut=False),
                  roll((fx + H, X * .7, H, 90), (fx + H, X * 1.0, H, 90), (fx + S * 1.15, ASC + O - hair, hair, 0), (fx + S + fb * 1.02, ASC - fb * 1.12, fb, -80, 1.7)),
                  board(0, fx + S + S * (.55 if fat else .95), X - c.bar * .94, c.bar * .94))

    def snake(w, h, ball, spine, side):
        top, low = hair, bh * .80
        return join(roll((w - ball * 1.04, h * .715, ball, 90, HOLD), (w * .52, h + O - top, top, 180), (side, h * .705, side, -90), (w * .5, h * .497, spine, -24),
                         (w - side * 1.06, h * .275, side * 1.06, -90), (w * .47, low - O, low, 180), (ball * 1.04, h * .27, ball, 90, HOLD)), concave=5)

    g["s"] = snake(W * .87, X, B * (.72 if fat else .96), lh * .82 if fat else lh * .96, lh * .80 if fat else lh * .90)

    light = S * (.60 if fat else .90)
    vw = W * (.98 if fat else .93)

    def vee(w, h, thick, thinner, tuck=0):
        mid = w * .5 + (thick - thinner) * .18
        return merge(Polygon([(0, h - thick * rise * .5), (thick * 1.04, h + thick * rise * .3), (mid + thinner * .55, 0), (mid - thick * .52, 0)]),
                     Polygon([(w - thinner, h - thinner * rise * .5 - tuck), (w, h + thinner * rise * .5 - tuck), (mid + thinner * .62, 0), (mid - thinner * .5, 0)]))

    g["v"] = solid(vee(vw, X, S, light))
    ww = vw * .80
    g["w"] = solid(vee(ww, X, S, light, light * rise * 1.2), translate(vee(ww, X, S, light), ww - light * 1.02))
    mid = vw * .5 + (S - light) * .18 + light * .06
    way = degrees(atan2(-X, mid - (vw - light / 2)))
    k = (vw - light / 2 - mid) / X
    yl = light * .54 * X / hypot(X, vw - light / 2 - mid)
    g["y"] = join(solid(vee(vw, X, S, light)), roll((mid + k * X * .5, X * .5, yl * .981, way), (mid - k * 30, -30, yl * 1.037, way), (B * 2.0, D + hair - O, hair, 180), (B * .95, D + B * .88 - O, B * .88, 178, 2.2)))
    g["x"] = join(diag(vw - S * .60, 0, S * .58, X, S * 1.18, S * 1.12), diag(light * .62, 0, vw - light * .62, X, light * 1.2, light * 1.15, min(R, light * .42)))
    zw = W * .85

    def zed(w, h, heavy, thick):
        return solid(board(0, w, h - thick - 4, thick, 0, tilt=.6), board(0, w, 0, thick, 0, flat=True, tilt=.8),
                     Polygon([(0, thick - w * rise * .4), (0, 0), (heavy * 1.22, thick * .5), (w, h - thick - 4 + w * rise * .3), (w, h - thick * .5), (w - heavy * 1.22, h - thick * .5)]))

    g["z"] = zed(zw, X, S, c.bar * 1.02)

    def kay(w, h, heavy, tall):
        a0, a1 = (heavy * .7, h * .30), (w - light * .85, h)
        k = (a1[1] - a0[1]) / (a1[0] - a0[0])
        lower = lambda x: a0[1] + (x - a0[0]) * k
        v = light * .62 * (1 + k * k) ** .5
        arm = Polygon([(a0[0], lower(a0[0])), (a1[0] + light * .2, h), (a1[0] + light * .85, h + light * rise), (a1[0] - light * .55, h), (a0[0], lower(a0[0]) + 2 * v)])
        arm = Polygon([(a0[0], lower(a0[0])), (a1[0] + light * .72, h + light * rise * .5), (a1[0] - light * .72, h - light * rise * .5), (a0[0], lower(a0[0]) + light * 1.35)])
        x = heavy * (1.03 if fat else 1.55)
        foot = w + heavy * .04
        split = heavy * (1.95 if fat else 2.45)
        return solid(stem(0, 0, tall, heavy, corner=0), arm, Polygon([(x, lower(x) + 6), (split, lower(split) + light * .9), (foot, 0), (foot - heavy * 1.22, 0)]))

    g["k"] = kay(W * .98, X, S, ASC)

    # Capitals
    C = S * (1.06 if fat else 1.05)
    CH = C / 2
    OW = W * (1.18 if fat else 1.26)
    wide = dict(L=c.left * 1.05, Rt=c.right * 1.05, Tp=c.top * 1.05, Bt=c.bottom * 1.05)
    g["O"] = bowl(0, -O, OW, CAP + O, **wide)
    g["Q"] = join(g["O"], roll((OW * (.64 if fat else .70), CAP * .11, T * 1.1, -40), (OW * .94, -CAP * .055, B * .84, -30, 1.4)))
    AW = W * (1.24 if fat else 1.18)
    apex = AW * .49
    g["A"] = solid(Polygon([(0, 0), (light * 1.25, 0), (apex + light * .6, CAP * .97), (apex - C * .50, CAP - C * rise * .5)]),
                   Polygon([(AW - C * 1.16, 0), (AW, 0), (apex + C * .62, CAP + C * rise * .3), (apex - C * .50, CAP - C * rise * .5)]),
                   board(AW * .20, AW * .72, CAP * .165, c.bar * .92, 0))
    BW = W * 1.04
    waist = T * 2.05
    g["B"] = join(stem(0, 0, CAP, C, swell=1.0, cut=False), lobe(C * .3, CAP * .47 - waist * .5 + 10, BW * .95, CAP, L=C * .74, Rt=rh * 1.84, Tp=c.top * .84, Bt=waist),
                  lobe(C * .3, 0, BW, CAP * .47 + waist * .5 + 10, L=C * .76, Rt=rh * 2.0, Tp=waist, Bt=c.bottom * .80))
    CW = OW * .94
    g["C"] = join(roll((CW - B * 1.1, CAP * .715, B * 1.08, 90, 2.0), (CW * .55, CAP + O - hair * 1.08, hair * 1.08, 180), (lh * 1.05, CAP * .49, lh * 1.05, -90),
                       (CW * .57, bh * 1.05 - O, bh * 1.05, 0), (CW - T * .5, CAP * .24, T * .9, 62)))
    DW = OW * .98
    g["D"] = join(stem(0, 0, CAP, C, swell=1.0, cut=False), lobe(C * .3, 0, DW, CAP, square=2.35, L=C * .76, Rt=c.right * .95, Tp=c.top * .96, Bt=c.bottom * .90, turn=c.turn * .55))
    EW = W * .95
    roof = CAP - c.bar * 1.04 - EW * .28 * rise
    top_bar = board(0, EW * .97, roof, c.bar * 1.04, 0, tilt=.8)
    g["E"] = solid(stem(0, 0, CAP * .9, C, swell=1.0, cut=False, corner=0), top_bar, board(C * .5, EW * .87, CAP * .365, c.bar * .92, 0), board(0, EW, 0, c.bar * 1.1, 0, flat=True))
    g["F"] = solid(stem(0, 0, CAP * .9, C, cut=False, corner=0), top_bar, board(C * .5, EW * .87, CAP * .33, c.bar * .95, 0))
    GW = OW * .97
    g["G"] = join(roll((CW - B * 1.04, CAP * .735, B, 90, 2.0), (CW * .55, CAP + O - hair * 1.08, hair * 1.08, 180), (lh * 1.05, CAP * .49, lh * 1.05, -90),
                       (GW * .55, bh * 1.0 - O, bh * 1.0, 0), (GW - CH * .96, CAP * .30, CH * .96, 90), (GW - CH * .96, CAP * .33, CH * .96, 90)),
                  board(GW * .50, GW + S * .10, CAP * .335, c.bar * .96))
    HW = W * 1.12
    g["H"] = join(stem(0, 0, CAP, C), stem(HW - C, 0, CAP, C), board(C * .5, HW - C * .5, CAP * .5 - c.bar * .5, c.bar * .92, 4))
    g["I"] = stem(0, 0, CAP, C)
    JW = W * .86
    g["J"] = join(stem(JW - C, CAP * .3, CAP, C, swell=1.0), roll((JW - CH, CAP * .5, CH, -90), (JW - CH, CAP * .34, CH, -90), (JW * .47, bh * .84 - O, bh * .84, 180), (B * 1.04, CAP * .25, B, 90, HOLD)))
    g["K"] = kay(W * 1.14, CAP, C, CAP)
    g["L"] = solid(stem(0, 0, CAP, C, swell=1.0, corner=0), board(0, W * .92, 0, c.bar * 1.12, 0, flat=True))
    MW = W * (1.50 if fat else 1.42)
    dip = CAP * .16
    g["M"] = solid(stem(0, 0, CAP - C * rise * .5, light * 1.06, cut=False, corner=0), stem(MW - C, 0, CAP, C, corner=0),
                   Polygon([(0, CAP - C * rise * .5), (C * 1.08, CAP + C * rise * .3), (MW * .47 + light * .55, dip), (MW * .47 - C * .42, dip)]),
                   Polygon([(MW - C * 1.0, CAP - C * rise * .7), (MW - C * .1, CAP), (MW * .47 + light * .60, dip), (MW * .47 - light * .45, dip)]))
    NW = W * 1.16
    nl = light * 1.02
    g["N"] = solid(stem(0, 0, CAP - C * rise * .5, nl, cut=False, corner=0), stem(NW - nl, 0, CAP, nl, swell=1.0, corner=0),
                   Polygon([(0, CAP - C * rise * .5), (C * 1.10, CAP + C * rise * .3), (NW, 0), (NW - C * 1.12, 0)]))
    PW = W * 1.03
    hang = dict(L=C * .76, Rt=c.right, Tp=c.top * .90, Bt=T * 2.3)
    g["P"] = join(stem(0, 0, CAP, C, cut=False), lobe(C * .3, CAP * .33, PW, CAP, **hang))
    g["R"] = join(stem(0, 0, CAP, C, cut=False), lobe(C * .3, CAP * .385, PW * .98, CAP, **hang),
                  leg((PW * .36, CAP * .43), (PW * .36 + C * 1.15, CAP * .45), PW + 20 - C * 1.2, PW + 20))
    g["S"] = snake(W * 1.02, CAP, B * .96, lh * .96, lh * .88)
    TW = W * 1.08
    g["T"] = solid(stem((TW - C) / 2, 0, CAP - 60, C, cut=False, corner=0), board(0, TW, CAP - c.bar * 1.08 - 6, c.bar * 1.08, 0, tilt=.75))
    UW = W * 1.12
    g["U"] = join(stem(0, CAP * .35, CAP, C, swell=1.0), stem(UW - light, CAP * .35, CAP, light, swell=1.0),
                  roll((CH, CAP * .5, CH, -90), (CH, CAP * .36, CH, -90), (UW * .52, bh - O, bh, 0), (UW - light / 2, CAP * .38, light / 2, 90), (UW - light / 2, CAP * .5, light / 2, 90)))
    VW = W * 1.20
    g["V"] = solid(vee(VW, CAP, C, light))
    WW = VW * .83
    g["W"] = solid(vee(WW, CAP, C, light, light * rise * 1.2), translate(vee(WW, CAP, C, light), WW - light * 1.02))
    XW = W * 1.16
    g["X"] = join(diag(XW - C * .62, 0, C * .58, CAP, C * 1.2, C * 1.14), diag(light * .64, 0, XW - light * .7, CAP, light * 1.25, light * 1.18, min(R, light * .42)))
    YW = W * 1.14
    ym = YW * .5
    g["Y"] = solid(stem(ym - CH, 0, CAP * .42, C, cut=False, corner=0), Polygon([(0, CAP - C * rise * .5), (C * 1.1, CAP + C * rise * .3), (ym + CH, CAP * .38), (ym + CH, CAP * .30), (ym - CH, CAP * .30), (ym - CH, CAP * .38)]),
                   Polygon([(YW - light * 1.15, CAP - light * rise * .5), (YW, CAP + light * rise * .5), (ym + CH, CAP * .36), (ym + CH, CAP * .30), (ym + CH * .7 - light * 1.15, CAP * .30)]))
    g["Z"] = zed(W * 1.05, CAP, C, c.bar * 1.10)

    # Figures
    F, Q = CAP, W * (1.0 if fat else 1.0)
    g["0"] = bowl(0, -O, Q * 1.04, F + O, L=c.left * .90, Rt=c.right * .93, Tp=c.top * 1.08, Bt=c.bottom * 1.02, turn=c.turn * .5, square=2.3)
    flag = S * (.46 if fat else 1.15)
    g["1"] = solid(stem(flag, 0, F, C, corner=0), Polygon([(0, F * (.745 if fat else .80)), (0, F * (.745 if fat else .80) - c.bar * 1.05), (flag + C * .5, F * .74), (flag + C * .9, F), (flag + C * .05, F - C * rise * .7)]))
    w2 = Q * .97
    g["2"] = join(roll((B * 1.04, F * .705, B, 90, HOLD), (w2 * .49, F + O - th * .9, th * .9, 0), (w2 - rh * 1.05, F * .70, rh, -90), (c.bar * .55, c.bar * .55, c.bar * .55, -136)),
                  board(c.bar * .5, w2 + 8, 0, c.bar * 1.14, flat=True), box(c.bar * .55, 0, c.bar * 1.6, c.bar * .9))
    w3 = Q * .97
    b3 = B * (.88 if fat else 1.0)
    g["3"] = join(roll((b3 * 1.25, F * .775, b3, 90, 1.8), (w3 * .48, F + O - hair, hair, 0), (w3 * .95 - rh, F * .755, rh * .94, -90), (w3 * .46, F * .535, T, 180)),
                  roll((w3 * .46, F * .535, T, 0), (w3 - rh, F * .275, rh * 1.0, -90), (w3 * .48, bh * .84 - O, bh * .84, 180), (b3 * 1.04, F * .235, b3, 90, 1.8)))
    w4 = Q * 1.06
    sx = w4 - S * (.46 if fat else .80) - C
    g["4"] = solid(stem(sx, 0, F, C, cut=False, corner=0), board(0, w4, F * .19, c.bar, 0, tilt=.6),
                   Polygon([(0, F * .19 - w4 * rise * .3), (0, F * .30), (sx - S * .05, F), (sx + C * .6, F), (sx + C * .1, F * .74), (light * 1.25, F * .24)]))
    w5 = Q * .96
    g["5"] = join(solid(board(w5 * .09, w5 * .95, F - c.bar * 1.1 - 8, c.bar * 1.1, 0, tilt=.7), Polygon([(w5 * .06, F * .43), (w5 * .06 + T * 2.3, F * .46), (w5 * .09 + T * 2.6, F - 90), (w5 * .09, F - 90)]), corner=T * .9),
                  roll((w5 * .06 + T * 1.1, F * .485, T * 1.05, 50), (w5 * .53, F * .635 - th * .92, th * .92, 0), (w5 - rh * 1.04, F * .315, rh * 1.04, -90), (w5 * .48, bh * .84 - O, bh * .84, 180), (b3 * 1.04, F * .225, b3, 90, 1.8)))
    w6 = Q * 1.01
    b6 = B * (.90 if fat else 1.0)
    g["6"] = join(bowl(0, -O, w6, F * .625, L=c.left * 1.0, Rt=c.right * .98, Tp=c.top * .84, Bt=c.bottom * .90),
                  roll((lh * .98, F * .28, lh * .98, 90), (lh * 1.0, F * .42, lh * .96, 90), (w6 * .60, F + O - hair, hair, 0), (w6 * .97 - b6, F * .80, b6, -90, 1.8)))
    g["9"] = flip(g["6"], w6 / 2, F / 2)
    w7 = Q * .94
    g["7"] = solid(board(0, w7, F - c.bar * 1.14 - 8, c.bar * 1.14, 0, tilt=.7), Polygon([(w7 - S * 1.10, F - c.bar * .6), (w7, F - c.bar * .6), (w7, F - c.bar * 1.0), (w7 * .17 + S * 1.16, 0), (w7 * .17, 0)]))
    w8 = Q * 1.01
    g["8"] = join(bowl(w8 * .05, F * .535 - T, w8 * .95, F + O, L=c.left * .80, Rt=c.right * .80, Tp=c.top * .80, Bt=T * 2, square=2.15),
                  bowl(0, -O, w8, F * .535 + T, L=c.left * .92, Rt=c.right * .92, Tp=T * 2, Bt=c.bottom * .84, square=2.15))

    # Signs
    dot, bar = c.dot, c.bar * .92
    MID = CAP * .44
    g["."] = marble(dot, dot - 4, dot)
    g["·"] = marble(dot, MID, dot)
    g["•"] = marble(dot * 1.5, MID, dot * 1.5)
    g[":"] = merge(g["."], marble(dot + S * .06, X - dot + 4, dot))
    comma = roll((dot, dot - 4, dot, -70, 2), (dot * .55, -dot * 1.25, T * .62, -125))
    g[","] = comma
    g[";"] = merge(comma, marble(dot + S * .06, X - dot + 4, dot))
    g["…"] = merge(*[translate(g["."], k * dot * 2.65) for k in range(3)])
    g["!"] = merge(marble(S * .56, dot - 4, dot), roll((S * .56, dot * 2 + S * .30 + 24, S * .28, 90), (S * .62, CAP - S * .58, S * .60, 86)))
    qb = B * (.94 if fat else 1.0)
    qx = W * .44
    g["?"] = merge(roll((qb * 1.04, CAP * .735, qb, 90, HOLD), (W * .42, CAP + O - hair, hair, 0), (W * .84 - rh, CAP * .735, rh * .96, -90), (qx, CAP * .36, rh * .52, -90)),
                   marble(qx, dot - 4, dot))
    g["¡"] = translate(flip(g["!"], 0, CAP / 2), 0, X - CAP)
    g["¿"] = translate(flip(g["?"], 0, CAP / 2), 0, X - CAP)
    q = dot * .84
    nine = translate(roll((q, 0, q, -70, 2), (q * .5, -q * 1.45, T * .6, -125)), 0, CAP - q + 10)
    six = flip(nine, q, CAP - q * 1.3)
    tick = roll((q * .8, CAP - q * .8 + 8, q * .84, -92), (q * .72, CAP - q * 2.7, q * .44, -92))
    pair = q * 2.25
    g["'"], g['"'] = tick, merge(tick, translate(tick, pair * .92))
    g["’"], g["”"] = nine, merge(nine, translate(nine, pair))
    g["‘"], g["“"] = six, merge(six, translate(six, pair))
    low = translate(nine, 0, q - 4 - (CAP - q + 10))
    g["‚"], g["„"] = low, merge(low, translate(low, pair))
    for char, width in (("-", .52), ("–", .92), ("—", 1.5)):
        g[char] = board(0, W * width, MID - bar / 2 - 24, bar, tilt=.5 if char == "—" else .8)
    g["_"] = board(0, W * .9, -c.bar * 1.3, c.bar * .8, tilt=0)
    g["¯"] = board(0, W * .6, CAP, c.bar * .7, tilt=0)
    pr, ph = T * 1.0, CAP * .5 - 55
    curve = roll((S * 1.15, CAP + 40, pr, -145), (S * .46, ph, S * .44, -90), (S * 1.15, 2 * ph - CAP - 40, pr, -35))
    g["("], g[")"] = curve, flip(curve, S, ph)
    bt, bo = CAP + 50, -130
    side = merge(box(0, bo, S * .78, bt), box(0, bt - bar * .8, S * 1.45, bt), box(0, bo, S * 1.45, bo + bar * .8))
    g["["] = soften(side, min(R, bar * .38), R * .3)
    g["]"] = flip(g["["], S, (bt + bo) / 2)
    bm = (bt + bo) / 2
    half = roll((S * 1.55, bt - pr, pr, 180), (S * .85, bt - 190, S * .34, -90), (T * .9, bm, T * .8, 180))
    brace = merge(half, roll((S * 1.55, bo + pr, pr, 180), (S * .85, bo + 190, S * .34, 90), (T * .9, bm, T * .8, 180)))
    g["{"], g["}"] = brace, flip(brace, S, bm)
    sl = light * 1.05
    g["/"] = diag(sl / 2, -90, W * .66, CAP + 50, sl, sl, min(R, sl * .4))
    g["\\"] = diag(W * .66, -90, sl / 2, CAP + 50, sl, sl, min(R, sl * .4))
    g["|"] = stem(0, -160, CAP + 80, light * .9, swell=1.0, cut=False, corner=min(R, light * .38))
    mw = W * .88
    flatbar = board(0, mw, MID - bar / 2, bar, tilt=.5)
    post = poly([(mw / 2 - bar / 2, MID - mw / 2), (mw / 2 + bar / 2, MID - mw / 2), (mw / 2 + bar / 2, MID + mw / 2), (mw / 2 - bar / 2, MID + mw / 2)], bar * .42)
    g["−"] = flatbar
    g["+"] = join(flatbar, post)
    g["±"] = merge(translate(g["+"], 0, 60), board(0, mw, MID - mw / 2 - bar * .9, bar * .85, tilt=0))
    g["×"] = join(rotate(merge(board(0, mw, MID - bar / 2, bar, tilt=0), post), 45, origin=(mw / 2, MID)))
    apart = bar * .86
    g["="] = merge(translate(flatbar, 0, apart), translate(flatbar, 0, -apart))
    g["÷"] = merge(flatbar, marble(mw / 2 + 8, MID + bar * .5 + dot * .84 + 34, dot * .84), marble(mw / 2 - 8, MID - bar * .5 - dot * .84 - 34, dot * .84))
    chev = solid(Polygon([(0, MID + bar * .42), (mw * .9, MID + mw * .46), (mw * .9, MID + mw * .46 - bar * 1.15), (bar * 1.2, MID), (mw * .9, MID - mw * .46 + bar * 1.15), (mw * .9, MID - mw * .46), (0, MID - bar * .42)]), corner=bar * .34)
    g["<"], g[">"] = chev, flip(chev, mw * .45, MID)
    gh, gt = X * .40, bar * .82
    arrow = solid(Polygon([(0, X * .48), (gh * .78, X * .48 + gh), (gh * .78 + gt * 1.25, X * .48 + gh), (gt * 1.25, X * .48), (gh * .78 + gt * 1.25, X * .48 - gh), (gh * .78, X * .48 - gh)]), corner=gt * .36)
    wing = arrow.bounds[2]
    g["‹"], g["«"] = arrow, merge(arrow, translate(arrow, wing * .86 + 30))
    g["›"], g["»"] = flip(arrow, wing / 2, X * .48), flip(g["«"], wing, X * .48)
    g["^"] = solid(Polygon([(0, CAP * .58), (W * .27, CAP), (W * .27 + bar, CAP), (W * .54 + bar, CAP * .58), (W * .54 - bar * .2, CAP * .58), (W * .27 + bar / 2, CAP * .58 + W * .27), (bar * 1.2, CAP * .58)]), corner=bar * .36)
    tb = bar * .46
    g["~"] = roll((tb, MID - 34, tb, 70), (W * .27, MID + 44, tb, 0), (W * .62, MID - 44, tb, 0), (W * .89 - tb, MID + 34, tb, 70))
    g["¬"] = soften(merge(board(0, mw, MID, bar, 0, tilt=0), box(mw - bar, MID - 150, mw, MID + bar)), bar * .4, 8)
    arms = [roll((0, 0, T * .7, 90 + 72 * k), (cos(pi / 2 + k * 2 * pi / 5) * S * .88, sin(pi / 2 + k * 2 * pi / 5) * S * .88, dot * .50, 90 + 72 * k)) for k in range(5)]
    g["*"] = translate(join(*arms, concave=6), S, CAP - S * .95)
    ring_w = S * (1.9 if fat else 2.4)
    g["°"] = bowl(0, CAP - ring_w + 20, ring_w, CAP + 20, L=ring_w * .28, Rt=ring_w * .28, Tp=ring_w * .26, Bt=ring_w * .28)

    def shrink(shape, factor, top, fatten=0):
        small = scale(shape, factor, factor, origin=(0, 0)).buffer(fatten)
        return translate(small, 0, top - small.bounds[3])

    sup = -4 if fat else 9
    for char, base in (("¹", "1"), ("²", "2"), ("³", "3"), ("ª", "a"), ("º", "o")):
        g[char] = shrink(g[base], .56, CAP + 6, sup)
    pz = shrink(g["0"], .56, CAP + 6, sup)
    pw = pz.bounds[2] - pz.bounds[0]
    g["%"] = merge(pz, diag(pw * .80, -10, pw * 1.42, CAP + 10, light * .72, light * .72, light * .3), translate(pz, pw * 1.22, -CAP - 6 + pz.bounds[3] - pz.bounds[1] - O))
    hw = W * 1.06
    hb = bar * .74
    g["#"] = soften(merge(diag(hw * .25, 0, hw * .39, CAP, hb * 1.15, hb * 1.15, 0), diag(hw * .61, 0, hw * .75, CAP, hb * 1.15, hb * 1.15, 0),
                          board(0, hw * .97, CAP * .58, hb, 0, tilt=.5), board(0, hw * .97, CAP * .58 - hb * 2.1, hb, 0, tilt=.5)), hb * .40, 6)
    g["&"] = join(roll((W * 1.14 - T * 1.3, X * .60, T * 1.3, -100), (W * .50, bh * .86 - O, bh * .86, 180), (lh * .98, CAP * .25, lh * .90, 90), (W * .50, CAP * .52, T * 1.35, 32), (W * .80 - T * 1.5, CAP * .775, T * 1.5, 90), (W * .48, CAP + O - T * 1.25, T * 1.25, 180), (W * .19 + lh * .62, CAP * .775, lh * .62, -90), (W * .60, CAP * .36, S * .46, -50), (W * 1.13 - S * .45, S * .44, S * .46, -46)), concave=4)
    aw2 = W * (1.62 if fat else 1.58)
    inner = scale(g["o"], .58, .66, origin=(0, 0)).buffer(0 if fat else 8)
    ix, iy = aw2 * .29, CAP * .17
    at_ring = roll((ix + inner.bounds[2] - T * .9, iy + X * .60, T * 1.0, -90), (ix + inner.bounds[2] - T * .9, iy + X * .22, T * 1.0, -90), (aw2 * .80, iy + X * .05, T * .95, 10), (aw2 - T * 1.15, CAP * .48, T * 1.15, 90),
                   (aw2 * .5, CAP + 40 - T * 1.05, T * 1.05, 180), (T * 1.4, CAP * .40, T * 1.4, -90), (aw2 * .52, -130 + T * 1.1, T * 1.1, 0), (aw2 * .80, -70, T * 1.2, 24))
    g["@"] = merge(translate(inner, ix, iy), at_ring)
    strike = light * .62

    def struck(shape, out=70, width=strike):
        """A currency upright that shows above and below its letter."""
        x0, y0, x1, y1 = shape.bounds
        m = (x0 + x1) / 2 - width / 2
        return merge(shape, poly([(m, y1 - 30), (m + width, y1 - 30), (m + width, y1 + out), (m, y1 + out)], width * .4), poly([(m, y0 - out), (m + width, y0 - out), (m + width, y0 + 30), (m, y0 + 30)], width * .4))

    g["$"] = struck(g["S"])
    g["¢"] = struck(g["c"], 80)
    ew = CW * 1.0
    g["€"] = merge(translate(g["C"], S * .38), board(0, ew * .62, CAP * .52, bar * .62, tilt=.5), board(0, ew * .58, CAP * .52 - bar * 1.08, bar * .62, tilt=.5))
    lw = W * .98
    g["£"] = join(roll((lw - B * .95, CAP * .735, B * .92, 90, HOLD), (lw * .60, CAP + O - hair, hair, 180), (lw * .22 + H, CAP * .70, H * .98, -90), (lw * .24 + H, CAP * .32, H, -95), (T * 2.2, c.bar * .55, T * 1.1, -140)),
                  board(0, lw * .74, CAP * .38, bar * .78, tilt=.8), board(T * .6, lw, 0, c.bar * 1.08, flat=True))
    g["¥"] = merge(g["Y"], board(YW * .5 - W * .42, YW * .5 + W * .42, CAP * .30, bar * .62, tilt=.5), board(YW * .5 - W * .42, YW * .5 + W * .42, CAP * .30 - bar * 1.0, bar * .62, tilt=.5))
    rw, rt = W * .96, bar * .80
    hook = roll((rw * .20, CAP - rt * .5, rt * .5, 0), (rw * .44, CAP - rt * .5, rt * .5, 0), (rw * .78 - S * .30, CAP * .735, S * .36, -90), (rw * .36, CAP * .47, rt * .48, 180), (rw * .10, CAP * .47, rt * .48, 180))
    g["₹"] = join(board(0, rw, CAP - rt, rt, tilt=0), board(0, rw, CAP * .735 - rt * .5, rt * .88, tilt=0), hook,
                  solid(Polygon([(rw * .02, CAP * .45), (rw * .02 + S * 1.25, CAP * .47), (rw, 0), (rw - S * 1.3, 0)]), corner=R * .8))
    sw_, sy, sr = W * .80, CAP * .44, T * (1.25 if fat else 1.05)
    ring = oval(sw_ / 2, sy, sw_ / 2, CAP * .215).difference(oval(sw_ / 2, sy, sw_ / 2 - sr * 1.9, CAP * .215 - sr * 1.75))
    crook = roll((sw_ * .90 - B * .5, CAP * .855, B * (.72 if fat else .9), 95, 1.9), (sw_ * .50, CAP + O - sr * .8, sr * .8, 180), (sr * 1.5, CAP * .80, sr * 1.12, -90), (sw_ * .55, sy + CAP * .215 - sr * .8, sr * .95, -18))
    half = merge(ring, crook)
    g["§"] = merge(half, rotate(half, 180, origin=(sw_ / 2, sy)))
    g["¶"] = join(oval(W * .32, CAP * .68, W * .32, CAP * .32, 0, 2.2), box(W * .32, CAP - bar * .7, W * .96, CAP),
                  poly([(W * .44, -90), (W * .44 + light * .7, -90), (W * .44 + light * .7, CAP), (W * .44, CAP)], light * .3), poly([(W * .78, -90), (W * .78 + light * .7, -90), (W * .78 + light * .7, CAP), (W * .78, CAP)], light * .3))
    g["µ"] = join(g["u"], stem(0, D, X * .5, swell=1.0, cut=False))
    badge = CAP + 20
    halo = oval(badge / 2, CAP / 2, badge / 2, badge / 2).difference(oval(badge / 2, CAP / 2, badge / 2 - T * 1.4, badge / 2 - T * 1.4))
    for char, base in (("©", "C"), ("®", "R")):
        small = scale(g[base], .50, .50, origin=(0, 0)).buffer(-3 if fat else 8)
        x0, y0, x1, y1 = small.bounds
        g[char] = merge(halo, translate(small, badge / 2 - (x0 + x1) / 2, CAP / 2 - (y0 + y1) / 2))
    small_t, small_m = (scale(g[k], .46, .46, origin=(0, 0)).buffer(-5 if fat else 7) for k in "TM")
    g["™"] = merge(translate(small_t, 0, CAP * .54), translate(small_m, small_t.bounds[2] + 30 - small_m.bounds[0], CAP * .54))

    # Signs the game can use in a line of text
    points = []
    for k in range(10):
        size = CAP * (.56 if k % 2 == 0 else .27)
        points.append((CAP * .56 + sin(k * pi / 5 - .12) * size, CAP * .44 + cos(k * pi / 5 - .12) * size))
    g["★"] = soften(Polygon(points), 40, 20)
    g["☆"] = g["★"].difference(soften(g["★"].buffer(-T * 1.9), 8))
    heart = merge(marble(CAP * .27, CAP * .58, CAP * .27), marble(CAP * .73, CAP * .58, CAP * .27), Polygon([(CAP * .075, CAP * .40), (CAP * .5, -10), (CAP * .925, CAP * .40), (CAP * .5, CAP * .7)]))
    g["♥"] = soften(heart, 30, 30)
    al, at2 = W * 1.25, bar * 1.0
    right = solid(Polygon([(0, MID - at2 * .5), (al * .62, MID - at2 * .5), (al * .46, MID - al * .30), (al * .46 + at2 * 1.25, MID - al * .30), (al, MID), (al * .46 + at2 * 1.25, MID + al * .30), (al * .46, MID + al * .30), (al * .62, MID + at2 * .5), (0, MID + at2 * .5)]), corner=bar * .36)
    g["→"] = right
    for char, angle in (("↑", 90), ("←", 180), ("↓", 270)):
        g[char] = rotate(right, angle, origin=(al / 2, MID))
    g["✓"] = solid(Polygon([(0, CAP * .36), (bar * 1.1, CAP * .48), (W * .40, CAP * .24), (W * .98, CAP * .86), (W * 1.14, CAP * .72), (W * .42, 0)]), corner=bar * .36)
    g["◌"] = merge(*[marble(X / 2 + cos(k * pi / 5) * X * .42, X / 2 + sin(k * pi / 5) * X * .42, T * .8) for k in range(10)])

    # Letters beyond the basic alphabet
    g["ĸ"] = kay(W * .98, X, S, X)
    g["œ"] = merge(g["o"], translate(g["e"], W - c.right * .62))
    ae_a = join(roll((ab + S * .06, X * .768, ab, 90, HOLD), (aw * .47, X + O - hair, hair, 0), (aw - H, X * .60, H, -90), (aw - H, X * .3, H, -90)),
                bowl(0, -O, aw - S * .2, X * (.585 if fat else .605), L=c.left * .84, Rt=S * .66, Tp=T * 1.9, Bt=c.bottom * .78, square=2.1))
    g["æ"] = merge(ae_a, translate(g["e"], aw - S * 1.02))
    g["Œ"] = merge(g["O"], translate(g["E"], OW - c.right * 1.05))
    lean_a = AW * .80
    g["Æ"] = solid(Polygon([(0, 0), (light * 1.25, 0), (lean_a + light * .5, CAP * .93), (lean_a - light * .7, CAP * .93)]), translate(stem(0, 0, CAP * .9, C, swell=1.0, cut=False, corner=0), lean_a - C * .35), translate(top_bar, lean_a - C * .35 - 30),
                   translate(merge(board(C * .5, EW * .87, CAP * .365, c.bar * .92, 0), board(0, EW, 0, c.bar * 1.1, 0, flat=True)), lean_a - C * .35), board(lean_a * .34, lean_a, CAP * .16, c.bar * .92, 0))

    def slash(w, h):
        t = T * .82
        return poly([(-26, -46), (-26 + t * 2.3, -46), (w + 26, h + 46), (w + 26 - t * 2.3, h + 46)], t * .8)

    g["ø"] = merge(g["o"], slash(W, X)) if not fat else merge(g["o"].difference(slash(W, X).buffer(14)), slash(W, X))
    g["Ø"] = merge(g["O"], slash(OW, CAP)) if not fat else merge(g["O"].difference(slash(OW, CAP).buffer(14)), slash(OW, CAP))
    g["þ"] = join(stem(0, D, ASC, swell=1.0), bowl(bx, -O, bw, X + O, L=S - bx))
    thorn = CAP * .16
    g["Þ"] = join(stem(0, 0, CAP, C, cut=True), lobe(C * .3, thorn, PW * .98, thorn + CAP * .64, **hang))
    dash = c.bar * .72
    g["đ"] = merge(g["d"], board(bw - S * 1.45, bw + S * .38, ASC * .775, dash, tilt=.8))
    g["ħ"] = merge(g["h"], board(-S * .38, S * 1.45, ASC * .775, dash, tilt=.8))
    g["Đ"] = g["Ð"] = merge(g["D"], board(-S * .36, DW * .40, CAP * .46, dash, tilt=.8))
    g["Ħ"] = merge(g["H"], board(-S * .32, HW + S * .32, CAP * .735, dash, tilt=.4))
    g["ł"] = merge(g["l"], board(-S * .42, S * 1.42, ASC * .44, dash, tilt=2.6))
    g["Ł"] = merge(g["L"], board(-S * .40, S * 1.62, CAP * .44, dash, tilt=2.6))
    g["ð"] = join(bowl(0, -O, W, X * .90, L=c.left * .95, Rt=c.right * .95, Tp=c.top * .9, Bt=c.bottom * .9), roll((W - rh * .95, X * .44, rh * .95, 90), (W * .30, ASC - T, T * 1.25, 160)), board(W * .26, W * .88, ASC * .80, dash * .8, tilt=1.6))
    sz = W * 1.02
    sharp_s = [roll((H, X * .4, H, 90), (H, ASC * .72, H, 90), (sz * .50, ASC + O - th * .9, th * .9, 0), (sz * .90 - rh * .9, ASC * .755, rh * .82, -90), (sz * .52, X * .735, T * 1.15, -150)),
               roll((sz * .52, X * .735, T * 1.15, -30), (sz - rh * .95, X * .30, rh * .95, -90), (sz * .58, bh * .86 - O, bh * .86, 180), (S * .90, hair, T * 1.1, 178))]
    g["ß"] = join(stem(0, 0, X, cut=False), *sharp_s)
    up_k = CAP / ASC
    g["ẞ"] = scale(g["ß"], 1.08, up_k, origin=(0, 0))

    # More letters
    eng_tail = roll((N - H, X * .5, H, -90), (N - H, 20, H, -90), (N - H - S * .66, D + hair - O, hair, 180), (N - S * 1.42 - B * .3, D + B * .84 - O, B * .84, 178, 2.2))
    g["ŋ"] = join(stem(0, 0, X), roll((min(S * .74, S - T * .8 - 2), X * .60, T * .8, 88), (S + (N - S) * .48, X + O - th, th, 0), (N - H, X * .56, H, -90), (N - H, X * .30, H, -90)), eng_tail,
                  grooves=[cut_at(S * 1.0)])
    g["Ŋ"] = transform(lambda x, y: (x * 1.12, np.where(np.asarray(y) > 0, np.asarray(y) * CAP / X, y)), g["ŋ"])
    g["ŧ"] = merge(g["t"], board(tx - S * .32, tx + S * 1.34, X * .40, dash, tilt=.8))
    g["Ŧ"] = merge(g["T"], board(TW / 2 - C * 1.1, TW / 2 + C * 1.1, CAP * .34, dash, tilt=.8))
    g["ſ"] = join(stem(fx, 0, X, cut=False), roll((fx + H, X * .7, H, 90), (fx + H, X * 1.0, H, 90), (fx + S * 1.15, ASC + O - hair, hair, 0), (fx + S + fb * 1.02, ASC - fb * 1.12, fb, -80, 1.7)),
                  board(0, fx + H, X - c.bar * .94, c.bar * .94))
    near = S * .42 + 24
    g["ĳ"] = merge(g["i"], translate(g["j"], g["i"].bounds[2] + near - g["j"].bounds[0] - (jx if fat else jx * .7)))
    g["Ĳ"] = merge(g["I"], translate(g["J"], g["I"].bounds[2] + near * .8 - g["J"].bounds[0]))
    g["ŀ"] = merge(g["l"], marble(S * 1.1 + dot + 40, X * .52, dot * .9))
    g["Ŀ"] = merge(g["L"], marble(S * 1.1 + dot + 60, CAP * .5, dot * .9))
    g["ŉ"] = merge(translate(nine, -q * 2.9, X - CAP + 90), g["n"])
    hr = T * (1.05 if fat else .95)

    def horn(shape, x, y, start):
        """The Vietnamese horn: a small marble track that leaves the shoulder of a letter."""
        return merge(shape, roll((start[0], start[1], hr, 0), (x - hr * .2, y - hr * .6, hr * 1.25, 74)))

    g["ơ"] = horn(g["o"], W + S * .16, X + S * .46, (W * .80, X * .84))
    g["Ơ"] = horn(g["O"], OW + S * .10, CAP + S * .44, (OW * .82, CAP * .85))
    g["ư"] = horn(g["u"], N + S * .52, X + S * .58, (N - H, X - hr * 1.5))
    g["Ư"] = horn(g["U"], UW + S * .52, CAP + S * .54, (UW - light / 2, CAP - hr * 1.5))

    # Small figures and fractions
    superior = "⁰¹²³⁴⁵⁶⁷⁸⁹"
    for figure, high in zip("0123456789", superior):
        g[high] = shrink(g[figure], .56, CAP + 6, sup)
        g[figure + "low"] = translate(g[high], 0, -CAP * .44 - 6)
        g["₀₁₂₃₄₅₆₇₈₉"[int(figure)]] = translate(g[high], 0, -CAP * .44 - 6 - CAP * .17)
    for plain_, high, low in zip("+−=()", "⁺⁻⁼⁽⁾", "₊₋₌₍₎"):
        g[high] = translate(scale(g[plain_], .60, .60, origin=(0, 0)), 0, CAP * .44 + 4)
        g[low] = translate(g[high], 0, -CAP * .61 - 6)
    g["ⁿ"] = shrink(g["n"], .60, CAP * .90, sup)
    g["⁄"] = diag(0, -10, CAP * .48, CAP + 10, light * .70, light * .70, light * .28)

    def nest(left, right, gap):
        """Slide a shape in from the right until only `gap` is left."""
        x = left.bounds[2] - right.bounds[0] + gap
        while left.distance(translate(right, x - 6)) > gap:
            x -= 6
        return translate(right, x)

    for char, over_, under_ in (("½", "¹", "2"), ("¼", "¹", "4"), ("¾", "³", "4"), ("⅓", "¹", "3"), ("⅔", "²", "3"), ("⅛", "¹", "8"), ("⅜", "³", "8"), ("⅝", "⁵", "8"), ("⅞", "⁷", "8")):
        top_part = g[over_]
        slash_part = nest(top_part, g["⁄"], 24)
        low_part = nest(merge(top_part, slash_part), g[under_ + "low"], 24)
        g[char] = merge(top_part, slash_part, low_part)
    low_zero = translate(pz, pw * 1.22, -CAP - 6 + pz.bounds[3] - pz.bounds[1] - O)
    g["‰"] = merge(g["%"], translate(low_zero, pw * 1.10))

    # Money
    thinbar = bar * .62

    def bars(shape, at, spread=.5, count=2, out=.16, tilt=.5):
        """Level strokes through a letter, with the knobs of a currency sign at each side."""
        x0, _, x1, _ = shape.bounds
        pad = (x1 - x0) * out
        step = thinbar * 2.05
        return merge(shape, *[board(x0 - pad, x1 + pad, CAP * at - k * step, thinbar, tilt=tilt) for k in range(count)])

    def through(shape, slant=0, width=strike, out=70):
        x0, y0, x1, y1 = shape.bounds
        m = (x0 + x1) / 2
        rod = poly([(m - slant - width / 2, y0 - out), (m - slant + width / 2, y0 - out), (m + slant + width / 2, y1 + out), (m + slant - width / 2, y1 + out)], width * .4)
        return shape.difference(rod.buffer(15)).union(rod) if fat else merge(shape, rod)

    g["₡"] = merge(g["C"], *[poly([(x - 60, -66), (x - 60 + strike, -66), (x + 60 + strike, CAP + 66), (x + 60, CAP + 66)], strike * .4) for x in (CW * .34, CW * .34 + strike * 1.9)])
    g["₦"] = bars(g["N"], .52, out=.12)
    g["₨"] = merge(g["R"], translate(scale(g["s"], .86, .86, origin=(0, 0)), g["R"].bounds[2] + 22))
    g["₩"] = bars(g["W"], .50, out=.06)
    sh = W * .58
    hoop = lambda: merge(stem(0, CAP * .0, CAP * .72, S * .84, swell=1.0), roll((S * .42, CAP * .5, S * .42, 90), (sh * .62 + S * .2, CAP * .72 + O - th * .8, th * .8, 0), (sh + S * .42, CAP * .5, S * .42, -90), (sh + S * .42, CAP * .28, S * .42, -90)))
    hoop_l = translate(hoop(), 0, 0)
    g["₪"] = merge(hoop_l, flip(translate(hoop_l, sh * .0), (sh + S * .84) * .5 + S * (.80 if fat else .62), CAP * .36))
    g["₫"] = merge(translate(scale(g["đ"], .88, .88, origin=(0, 0)), 0, CAP * .18), board(W * .04, W * .92, -10, thinbar * 1.1, tilt=0))
    g["₭"] = bars(g["K"], .46, count=1, out=.08)
    g["₮"] = merge(g["T"], *[board(TW / 2 - C * 1.1, TW / 2 + C * 1.1, CAP * y, thinbar, tilt=1.8) for y in (.50, .32)])
    g["₱"] = bars(g["P"], .74, out=.12)
    g["₲"] = through(g["G"])
    g["₴"] = bars(scale(g["S"], -1, 1, origin=(W * .51, 0)), .52, out=.08, tilt=.4)
    g["₵"] = through(g["C"])
    g["₸"] = merge(stem((TW - C) / 2, 0, CAP - c.bar * 1.85, C, cut=False, corner=0), board(0, TW, CAP - c.bar * .9, c.bar * .80, tilt=.5), board(0, TW, CAP - c.bar * 2.25, c.bar * .80, tilt=.5))
    lira = join(stem(S * .46, 0, CAP, S), roll((S * .96, bh * .8 - O, bh * .74, 0), (W * .62, bh * .9, bh * .78, 20), (W * .96 - T, CAP * .42, T * 1.2, 92)))
    g["₺"] = merge(lira, *[board(0, W * .72, CAP * y, thinbar, tilt=2.2) for y in (.62, .44)])
    mw3 = W * 1.16
    g["₼"] = merge(roll((H, H * .8, H, 90), (mw3 * .5, CAP * .80 - th, th, 0), (mw3 - H, H * .8, H, -90)), poly([(mw3 / 2 - strike / 2, 40), (mw3 / 2 + strike / 2, 40), (mw3 / 2 + strike / 2, CAP), (mw3 / 2 - strike / 2, CAP)], strike * .4))
    g["₽"] = merge(g["P"], board(-S * .36, PW * .74, CAP * .16, thinbar, tilt=.5), board(-S * .36, C * .6, CAP * .335, T * 2.0, tilt=.5))
    g["₾"] = merge(roll((W * .96 - H, CAP * .40, H, 95), (W * .52, CAP * .86 - th, th, 180), (lh, CAP * .42, lh, -90), (W * .56, bh, bh, 0)), board(W * .10, W * .98, 0, c.bar * .9, flat=True), *[poly([(x, CAP * .44), (x + strike * .8, CAP * .44), (x + strike * .8, CAP + 20), (x, CAP + 20)], strike * .32) for x in (W * .38, W * .38 + strike * 1.5)])
    nib = lambda x: merge(poly([(x, CAP - 30), (x + strike, CAP - 30), (x + strike, CAP + 84), (x, CAP + 84)], strike * .4), poly([(x, -84), (x + strike, -84), (x + strike, 30), (x, 30)], strike * .4))
    g["₿"] = merge(g["B"], nib(BW * .26), nib(BW * .26 + strike * 1.8))
    g["฿"] = through(g["B"])
    coin = oval(W * .44, MID, W * .32, W * .32).difference(oval(W * .44, MID, W * .32 - T * 1.9, W * .32 - T * 1.9))
    g["¤"] = merge(coin, *[roll((W * .44 + cos(a) * W * .30, MID + sin(a) * W * .30, T * .8, 0), (W * .44 + cos(a) * W * .48, MID + sin(a) * W * .48, T * .9, 0)) for a in (pi / 4, 3 * pi / 4, 5 * pi / 4, 7 * pi / 4)])

    # Maths and marks
    line = lambda points, radius: LineString(points).buffer(radius, quad_segs=24)
    pen = bar * .48
    wave = translate(g["~"], 0, -MID)
    g["≈"] = merge(translate(wave, 0, MID + bar * .82), translate(wave, 0, MID - bar * .82))
    g["≠"] = merge(g["="], line([(mw * .30, MID - mw * .46), (mw * .70, MID + mw * .46)], pen * .9))
    lift = bar * .62
    under_bar = board(0, mw * .9, MID - mw * .46 - bar * .95, bar * .9, tilt=0)
    g["≤"], g["≥"] = merge(translate(chev, 0, lift), under_bar), merge(translate(flip(chev, mw * .45, MID), 0, lift), under_bar)
    er = CAP * .25
    eight = lambda x: oval(x, MID, er, er * .92).difference(oval(x, MID, er - pen * 1.9, er * .92 - pen * 1.9))
    g["∞"] = merge(eight(er), eight(er * 3 - pen * 1.9))
    g["∂"] = join(bowl(0, -O, W * .94, X * .94, L=c.left * .8, Rt=c.right * .8, Tp=c.top * .85, Bt=c.bottom * .85), roll((W * .94 - rh * .8, X * .44, rh * .8, 90), (W * .48, ASC - hair, hair, 180), (B * 1.3, ASC - B * 1.5, B * .8, 215, 1.8)))
    g["∅"] = merge(oval(CAP * .44, CAP * .46, CAP * .44, CAP * .44).difference(oval(CAP * .44, CAP * .46, CAP * .44 - pen * 1.8, CAP * .44 - pen * 1.8)), line([(CAP * .06, CAP * .02), (CAP * .82, CAP * .90)], pen * .8))
    dw3 = W * 1.24
    g["∆"] = solid(Polygon([(0, 0), (dw3, 0), (dw3 * .5 + S * .36, CAP), (dw3 * .5 - S * .36, CAP)])).difference(soften(Polygon([(light * 1.5, c.bar), (dw3 - S * 1.3, c.bar), (dw3 * .5 - S * .05, CAP - S * 1.15)]), 6))
    pw3 = W * 1.16
    g["∏"] = solid(stem(pw3 * .08, D * .5, CAP * .95, C * .9, cut=False, corner=0), stem(pw3 * .92 - C * .9, D * .5, CAP * .95, C * .9, cut=False, corner=0), board(0, pw3, CAP - c.bar * 1.05, c.bar * 1.0, 0, tilt=.4))
    g["π"] = join(solid(board(0, W * 1.10, X - c.bar * 1.0, c.bar * .95, 0, tilt=.5)), stem(W * .16, 0, X * .9, S * .86, cut=False), roll((W * .70 + H * .5, X * .8, H * .84, -90), (W * .70 + H * .5, X * .30, H * .84, -90), (W * 1.04, T * 1.3 - O, T * 1.2, 15)))
    sw = W * 1.02
    g["∑"] = solid(board(0, sw, CAP - c.bar * 1.0, c.bar * .98, 0, tilt=.4), board(0, sw, D * .5, c.bar * .98, 0, tilt=0),
                   Polygon([(0, CAP - c.bar * .4), (S * 1.15, CAP - c.bar * .4), (sw * .66, CAP * .5 + D * .25), (sw * .66 - S * 1.1, CAP * .5 + D * .25)]),
                   Polygon([(0, D * .5 + c.bar * .4), (S * 1.15, D * .5 + c.bar * .4), (sw * .66, CAP * .5 + D * .25), (sw * .66 - S * 1.1, CAP * .5 + D * .25)]))
    g["√"] = merge(line([(pen, CAP * .40), (W * .22, CAP * .44)], pen * .9), line([(W * .22, CAP * .44), (W * .46, 20)], pen * (1.5 if fat else 1.1)), line([(W * .46, 20), (W * .84, CAP + 60), (W * 1.22, CAP + 60)], pen * .85))
    g["∫"] = join(roll((B * .9, D * .5 + B * .8, B * .8, -80, 1.8), (S * 1.05, D * .5 + T - 30, T * 1.1, 0), (W * .44, CAP * .42, H * .92, 90), (W * .44 + S * .75, CAP + 70 - T, T * 1.1, 0), (W * .44 + S * .9 + B * .9, CAP + 40 - B * .6, B * .8, -80, 1.8)))
    g["Ω"] = join(roll((OW * .36, T * 2, T * 1.5, 105), (lh * .98, CAP * .52, lh * .98, 90), (OW * .5, CAP + O - th, th, 0), (OW - rh * 1.02, CAP * .52, rh * 1.02, -90), (OW * .64, T * 2, T * 1.5, -105)),
                  board(OW * .04, OW * .43, 0, c.bar * .9, tilt=0), board(OW * .57, OW * .96, 0, c.bar * .9, tilt=0))
    g["\u2126"] = g["\u03a9"]
    g["℮"] = translate(scale(g["e"], CAP / X * .96, CAP / X * .96, origin=(0, 0)), 0, 0)
    g["ℓ"] = roll((T * 1.2, CAP * .20, T * 1.1, 42), (W * .62 - T, CAP * .74, T * 1.25, 88), (W * .44, CAP + 40 - T * 1.2, T * 1.2, 180), (S * .55 + W * .08, CAP * .50, S * .50, -90), (W * .42, bh * .8 - O, bh * .74, 0), (W * .74, CAP * .18, T * 1.1, 55))
    numero_o = shrink(g["o"], .62, CAP * .80, 0 if fat else 8)
    g["№"] = merge(g["N"], translate(numero_o, NW + 30 - numero_o.bounds[0]), board(NW + 34, NW + 26 + W * .62, CAP * .12, thinbar, tilt=.5))
    prime = poly([(q * .5, CAP + 14), (q * 1.9, CAP + 14), (q * .9, CAP - q * 2.9), (q * .1, CAP - q * 2.9)], q * .36)
    g["′"], g["″"] = prime, merge(prime, translate(prime, pair * .84))
    g["‖"] = merge(g["|"], translate(g["|"], light * 1.9))
    g["¦"] = g["|"].difference(box(-99, CAP * .5 - 95, 999, CAP * .5 + 15))
    dg = W * .78
    dagger = lambda: poly([(dg * .5 - S * .42, CAP + 10), (dg * .5 + S * .42, CAP + 10), (dg * .5 + S * .26, D * .5), (dg * .5 - S * .26, D * .5)], S * .22)
    g["†"] = join(dagger(), board(0, dg, CAP * .66, c.bar * .86, tilt=.6))
    g["‡"] = join(poly([(dg * .5 - S * .36, CAP + 10), (dg * .5 + S * .36, CAP + 10), (dg * .5 + S * .36, D * .5), (dg * .5 - S * .36, D * .5)], S * .26), board(0, dg, CAP * .68, c.bar * .86, tilt=.6), board(0, dg, CAP * .14, c.bar * .86, tilt=.6))
    for char, angle in (("↗", 45), ("↖", 135), ("↙", 225), ("↘", 315)):
        g[char] = rotate(right, angle, origin=(al / 2, MID))
    double = merge(right, rotate(right, 180, origin=(al * .40, MID)))
    g["↔"] = double
    g["↕"] = rotate(double, 90, origin=(al * .4, MID))

    # Plain shapes, as soft as everything else
    edge = T * 1.7
    side_ = CAP * .78
    block = solid(box(0, 0, side_, side_), corner=side_ * .14)
    wedge = soften(Polygon([(0, 0), (side_ * 1.06, 0), (side_ * .53, side_ * .96)]), side_ * .09)
    gem = soften(Polygon([(0, CAP * .40), (CAP * .46, CAP * .86), (CAP * .92, CAP * .40), (CAP * .46, -CAP * .06)]), side_ * .09)
    ball_ = marble(CAP * .40, CAP * .40, CAP * .40)
    hollow = lambda shape: shape.difference(soften(shape.buffer(-edge), 6))
    half_ = lambda shape: translate(scale(shape, .56, .56, origin=(0, 0)), 0, CAP * .18)
    thin_hollow = lambda shape: shape.difference(shape.buffer(-edge * .84))
    g["■"], g["□"], g["▪"], g["▫"] = block, hollow(block), half_(block), thin_hollow(half_(block))
    for full, empty, small_, small_empty, angle in (("▲", "△", "▴", "▵", 0), ("◀", "◁", "◂", "◃", 90), ("▼", "▽", "▾", "▿", 180), ("▶", "▷", "▸", "▹", 270)):
        turned = rotate(wedge, angle, origin=(side_ * .53, side_ * .48))
        g[full], g[empty], g[small_], g[small_empty] = turned, hollow(turned), half_(turned), thin_hollow(half_(turned))
    g["◆"], g["◇"] = gem, hollow(gem)
    lozenge = scale(gem, .68, 1.0, origin=(0, 0))
    g["◊"] = hollow(lozenge)
    g["●"], g["○"] = ball_, hollow(ball_)
    g["◦"] = thin_hollow(half_(ball_))
    angle_w = W * .44
    g["⟨"] = line([(angle_w, CAP + 40), (pen, (CAP - 110) / 2), (angle_w, -150)], pen * .95)
    g["⟩"] = flip(g["⟨"], (angle_w + pen) / 2, (CAP - 110) / 2)
    small_d = scale(g["D"], .50, .50, origin=(0, 0)).buffer(-3 if fat else 8)
    x0, y0, x1, y1 = small_d.bounds
    g["Ⓓ"] = merge(halo, translate(small_d, badge / 2 - (x0 + x1) / 2, CAP / 2 - (y0 + y1) / 2))

    # Accents, drawn over the middle of x = 0 and sitting on y = 0
    a_, n_ = T * 1.45, T * .62
    g["\u0301"] = roll((-a_ * .8, a_ * .55, n_, 50), (a_ * .9, a_ * 2.6, a_, 50))
    g["\u0300"] = roll((a_ * .8, a_ * .55, n_, 130), (-a_ * .9, a_ * 2.6, a_, 130))
    peak = solid(Polygon([(-a_ * 3.0, 0), (-a_ * .8, a_ * 2.9), (a_ * .8, a_ * 2.9), (a_ * 3.0, 0), (a_ * 1.3, 0), (0, a_ * 1.3), (-a_ * 1.3, 0)]), corner=T * .5)
    g["\u0302"], g["\u030c"] = peak, flip(peak, 0, a_ * 1.45)
    nt = T * .92
    g["\u0303"] = roll((-a_ * 2.5, nt * 1.1, nt, 70), (-a_ * 1.0, nt * 2.6, nt, 0), (a_ * 1.0, nt * 1.3, nt, 0), (a_ * 2.5, nt * 2.9, nt, 70))
    g["\u0304"] = board(-a_ * 2.5, a_ * 2.5, a_ * .35, T * 1.9, tilt=.5)
    g["\u0306"] = roll((-a_ * 2.3, a_ * 2.3, T * .9, -80), (0, T * 1.1, T * 1.1, 0), (a_ * 2.3, a_ * 2.3, T * .9, 80))
    dd = B * (.72 if fat else .92)
    g["\u0308"] = merge(marble(-dd * 1.28, dd + 4, dd), marble(dd * 1.28, dd + 18, dd))
    g["\u0307"] = marble(S * .08, idot, idot * .92)
    ro = a_ * 1.9
    g["\u030a"] = oval(0, ro, ro, ro).difference(oval(5, ro + 4, ro * .46, ro * .46))
    g["\u030b"] = merge(translate(g["\u0301"], -a_ * 1.45), translate(g["\u0301"], a_ * 1.45))
    g["\u0326"] = roll((0, -dd * 1.05, dd * .9, -70, 2), (-dd * .5, -dd * 2.6, n_, -125))
    g["\u0327"] = roll((T * .2, 20, T * .8, -90), (T * 1.9, -a_ * 1.6, T * .95, -90), (-a_ * .9, -a_ * 2.5, T * .7, 170))
    g["\u0328"] = roll((T * .8, 20, T * .85, -130), (-T * .4, -a_ * 1.5, T * .9, -90), (a_ * 1.2, -a_ * 2.5, T * .7, 15))
    g["\u0309"] = roll((-a_ * 1.0, a_ * 2.3, T * .72, 70), (a_ * .15, a_ * 3.1, T * .72, 0), (a_ * 1.0, a_ * 2.2, T * .78, -90), (a_ * .05, a_ * 1.2, T * .74, -125), (0, a_ * .45, T * .70, -90))
    g["\u0312"] = translate(rotate(g["\u0326"], 180, origin=(0, 0)), 0, 0)
    g["\u0323"] = marble(0, -dd - 46, dd)
    g["\u031b"] = roll((-S * .5, 0, hr, 0), (0, S * .5, hr * 1.25, 74))
    for spacing, mark in (("`", "\u0300"), ("´", "\u0301"), ("ˆ", "\u0302"), ("ˇ", "\u030c"), ("˜", "\u0303"), ("˘", "\u0306"), ("¨", "\u0308"), ("˙", "\u0307"), ("˚", "\u030a"), ("˝", "\u030b")):
        g[spacing] = translate(g[mark], 0, X + 50)
    g["¸"], g["˛"] = g["\u0327"], g["\u0328"]
    return g
