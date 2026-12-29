"""Exports MediaPipe FaceLandmarker 478-point contour, tesselation, and triangle topology."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import mediapipe as mp
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "models" / "face_landmarker.task"
OUT_JSON = HERE / "mp_face_topology.json"
TEST_IMG = HERE.parent / "gnm_tracker" / "GNM" / "gnm" / "prediction" / "fitter" / "sample_data" / "same_person_images" / "set_01" / "image_01.jpg"


def _chain_edges(idxs: list[int]) -> list[tuple[int, int]]:
    return [(idxs[i], idxs[i + 1]) for i in range(len(idxs) - 1)]


def _dedup_edges(conns) -> list[list[int]]:
    seen = set()
    out = []
    for c in conns:
        if isinstance(c, tuple):
            a, b = int(c[0]), int(c[1])
        else:
            a, b = int(c.start), int(c.end)
        if a == b:
            continue
        key = (a, b) if a < b else (b, a)
        if key not in seen:
            seen.add(key)
            out.append([key[0], key[1]])
    return out


def _reconstruct_triangles(edges: list[list[int]]) -> list[list[int]]:
    adj: dict[int, set[int]] = defaultdict(set)
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)
    tris = []
    for a in sorted(adj):
        nbrs = [n for n in adj[a] if n > a]
        nbr_set = set(nbrs)
        for b in nbrs:
            for c in adj[b]:
                if c > b and c in nbr_set:
                    tris.append([a, b, c])
    return tris


def main() -> None:
    flc = mp.tasks.vision.FaceLandmarksConnections
    nose_bridge = [168, 6, 197, 195, 5, 4, 1, 19, 94, 2]
    nose_left = [195, 45, 220, 115, 48, 64, 98, 97, 2]
    nose_right = [195, 275, 440, 344, 278, 294, 327, 326, 2]
    contour_raw = (
        list(flc.FACE_LANDMARKS_CONTOURS)
        + list(flc.FACE_LANDMARKS_LEFT_IRIS)
        + list(flc.FACE_LANDMARKS_RIGHT_IRIS)
        + _chain_edges(nose_bridge)
        + _chain_edges(nose_left)
        + _chain_edges(nose_right)
    )
    contour_edges = _dedup_edges(contour_raw)
    tesselation_edges = _dedup_edges(flc.FACE_LANDMARKS_TESSELATION)
    triangles = _reconstruct_triangles(tesselation_edges)

    if MODEL_PATH.is_file() and TEST_IMG.is_file():
        model_bytes = MODEL_PATH.read_bytes()
        base_opts = mp.tasks.BaseOptions(model_asset_buffer=model_bytes)
        opts = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=base_opts,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        arr = np.asarray(Image.open(TEST_IMG).convert("RGB"), dtype=np.uint8)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=arr)
        with mp.tasks.vision.FaceLandmarker.create_from_options(opts) as landmarker:
            res = landmarker.detect_for_video(mp_img, 0)
            if res.face_landmarks:
                pts = np.array(
                    [[p.x, 1.0 - p.y, -p.z] for p in res.face_landmarks[0]],
                    dtype=np.float64,
                )
                oriented = []
                flipped = 0
                for a, b, c in triangles:
                    e1 = pts[b] - pts[a]
                    e2 = pts[c] - pts[a]
                    # Positive Z normal points toward camera in TD/OpenGL (+Y up, +Z out)
                    if np.cross(e1, e2)[2] < 0.0:
                        oriented.append([a, c, b])
                        flipped += 1
                    else:
                        oriented.append([a, b, c])
                triangles = oriented
                print(f"Oriented triangles CCW toward camera (flipped {flipped}/{len(triangles)})")
            times = []
            for i in range(1, 11):
                t0 = time.perf_counter()
                res = landmarker.detect_for_video(mp_img, i * 16)
                times.append((time.perf_counter() - t0) * 1000.0)
            print(f"avg_infer_ms: {np.mean(times):.2f} ms (min={np.min(times):.2f}, max={np.max(times):.2f})")
            print(f"landmarks: {len(res.face_landmarks[0]) if res.face_landmarks else 0}")
            print(f"blendshapes: {len(res.face_blendshapes[0]) if res.face_blendshapes else 0}")

    data = {
        "num_landmarks": 478,
        "contour_edges": contour_edges,
        "tesselation_edges": tesselation_edges,
        "triangles": triangles,
    }
    OUT_JSON.write_text(json.dumps(data), encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    print(f"contour_edges: {len(contour_edges)}")
    print(f"tesselation_edges: {len(tesselation_edges)}")
    print(f"triangles: {len(triangles)}")


if __name__ == "__main__":
    main()
