"""Generates a sculpted 512-point particle cat template for morphing from a human face."""

from __future__ import annotations

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT_JSON = HERE / "mp_cat_template.json"


def _sample_polyline(pts: list[tuple[float, float, float]], n: int, region: int) -> list[list[float]]:
    if len(pts) < 2 or n <= 0:
        return []
    seg_lens = []
    total = 0.0
    for i in range(len(pts) - 1):
        dx = pts[i + 1][0] - pts[i][0]
        dy = pts[i + 1][1] - pts[i][1]
        dz = pts[i + 1][2] - pts[i][2]
        d = math.sqrt(dx * dx + dy * dy + dz * dz)
        seg_lens.append(d)
        total += d
    if total < 1e-8:
        return [[pts[0][0], pts[0][1], pts[0][2], float(region)] for _ in range(n)]
    out = []
    for k in range(n):
        target = (k / max(1, n - 1)) * total if n > 1 else 0.0
        acc = 0.0
        px, py, pz = pts[-1]
        for i, d in enumerate(seg_lens):
            if acc + d >= target or i == len(seg_lens) - 1:
                t = (target - acc) / max(1e-8, d)
                t = max(0.0, min(1.0, t))
                px = pts[i][0] + (pts[i + 1][0] - pts[i][0]) * t
                py = pts[i][1] + (pts[i + 1][1] - pts[i][1]) * t
                pz = pts[i][2] + (pts[i + 1][2] - pts[i][2]) * t
                break
            acc += d
        out.append([round(px, 5), round(py, 5), round(pz, 5), float(region)])
    return out


def _sample_ellipse(cx: float, cy: float, rx: float, ry: float, n: int, region: int, tilt: float = 0.0, z: float = 0.04) -> list[list[float]]:
    ct, st = math.cos(tilt), math.sin(tilt)
    out = []
    for k in range(n):
        ang = (k / max(1, n)) * 2.0 * math.pi
        lx = math.cos(ang) * rx
        ly = math.sin(ang) * ry
        x = cx + lx * ct - ly * st
        y = cy + lx * st + ly * ct
        out.append([round(x, 5), round(y, 5), round(z, 5), float(region)])
    return out


def main() -> None:
    pts: list[list[float]] = []

    # region 0: Head & fluffy cheek silhouette (130 pts)
    head_loop = []
    for k in range(64):
        ang = (k / 64.0) * 2.0 * math.pi
        ca, sa = math.cos(ang), math.sin(ang)
        # Slightly wider cheeks near y = -0.08, sleek crown, gently tapered chin
        rx = 0.40 + 0.075 * math.exp(-((sa + 0.25) / 0.35) ** 2)
        if sa < -0.5:
            rx *= (1.0 - 0.14 * ((-sa - 0.5) / 0.5))
        ry = 0.36
        if sa > 0.35:
            ry *= 0.92
        x = ca * rx
        y = sa * ry
        z = 0.03 * (1.0 - 0.5 * abs(ca))
        head_loop.append((x, y, z))
    head_loop.append(head_loop[0])
    pts.extend(_sample_polyline(head_loop, 114, region=0))

    # Cheek fluff tufts (16 pts)
    for side in (-1.0, 1.0):
        pts.extend(_sample_polyline([
            (side * 0.44, -0.06, 0.01),
            (side * 0.52, -0.10, 0.00),
            (side * 0.43, -0.16, 0.01),
        ], 8, region=0))

    # region 1: Pointed cat ears + inner ear tufts (110 pts)
    for side in (-1.0, 1.0):
        outer_ear = [
            (side * 0.14, 0.30, 0.01),
            (side * 0.28, 0.52, 0.00),
            (side * 0.39, 0.72, -0.01),
            (side * 0.43, 0.44, 0.00),
            (side * 0.39, 0.19, 0.01),
        ]
        pts.extend(_sample_polyline(outer_ear, 37, region=1))
        inner_ear = [
            (side * 0.20, 0.34, 0.02),
            (side * 0.35, 0.61, 0.01),
            (side * 0.36, 0.27, 0.02),
        ]
        pts.extend(_sample_polyline(inner_ear, 18, region=1))

    # region 2: Almond cat eyes + vertical slit pupils (110 pts)
    for side in (-1.0, 1.0):
        ex = side * 0.175
        ey = 0.065
        tilt = side * 0.22
        ct, st = math.cos(tilt), math.sin(tilt)
        # Pointed almond outer contour
        eye_loop = []
        for k in range(32):
            ang = (k / 32.0) * 2.0 * math.pi
            ca, sa = math.cos(ang), math.sin(ang)
            lx = ca * 0.108
            # Pinch corners slightly for crisp feline almond shape
            ly = sa * 0.062 * (0.45 + 0.55 * math.sqrt(max(0.0, 1.0 - ca * ca)))
            x = ex + lx * ct - ly * st
            y = ey + lx * st + ly * ct
            eye_loop.append((x, y, 0.07))
        eye_loop.append(eye_loop[0])
        pts.extend(_sample_polyline(eye_loop, 36, region=2))
        # Glowing vertical slit pupil
        pts.extend(_sample_ellipse(ex, ey, 0.016, 0.048, 19, region=2, tilt=0.0, z=0.08))

    # region 3: Cute inverted triangle nose + "W" mouth (72 pts)
    nose_loop = [
        (-0.055, -0.055, 0.09),
        (0.055, -0.055, 0.09),
        (0.0, -0.105, 0.10),
        (-0.055, -0.055, 0.09),
    ]
    pts.extend(_sample_polyline(nose_loop, 24, region=3))
    # Nose center glow
    pts.extend(_sample_polyline([(-0.025, -0.072, 0.095), (0.025, -0.072, 0.095), (0.0, -0.09, 0.10)], 8, region=3))
    # W-shaped mouth arcs
    left_mouth = [
        (0.0, -0.105, 0.09),
        (0.0, -0.145, 0.085),
        (-0.045, -0.185, 0.08),
        (-0.10, -0.185, 0.075),
        (-0.135, -0.145, 0.07),
    ]
    right_mouth = [
        (0.0, -0.105, 0.09),
        (0.0, -0.145, 0.085),
        (0.045, -0.185, 0.08),
        (0.10, -0.185, 0.075),
        (0.135, -0.145, 0.07),
    ]
    pts.extend(_sample_polyline(left_mouth, 20, region=3))
    pts.extend(_sample_polyline(right_mouth, 20, region=3))

    # region 4: 6 sweeping whiskers (90 pts -> 15 each)
    for side in (-1.0, 1.0):
        whisker_specs = [
            (0.15, -0.09, 0.42, -0.03, 0.66, -0.02),
            (0.16, -0.125, 0.44, -0.13, 0.68, -0.17),
            (0.14, -0.16, 0.39, -0.22, 0.60, -0.31),
        ]
        for x0, y0, x1, y1, x2, y2 in whisker_specs:
            arc = []
            for k in range(12):
                t = k / 11.0
                mt = 1.0 - t
                x = side * (mt * mt * x0 + 2.0 * mt * t * x1 + t * t * x2)
                y = mt * mt * y0 + 2.0 * mt * t * y1 + t * t * y2
                z = 0.075 - 0.09 * t
                arc.append((x, y, z))
            pts.extend(_sample_polyline(arc, 15, region=4))

    assert len(pts) == 512, f"Expected 512 points, got {len(pts)}"
    counts = {}
    for p in pts:
        r = int(p[3])
        counts[r] = counts.get(r, 0) + 1

    data = {"num_points": len(pts), "points": pts}
    OUT_JSON.write_text(json.dumps(data), encoding="utf-8")
    print(f"Wrote {OUT_JSON}: {len(pts)} points")
    print("region_counts:", counts)


if __name__ == "__main__":
    main()
