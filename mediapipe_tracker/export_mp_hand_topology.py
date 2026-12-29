"""Exports MediaPipe HandLandmarker 42-point dual-hand edge topology and benchmarks Face+Hands."""

from __future__ import annotations

import concurrent.futures
import json
import time
from pathlib import Path

import mediapipe as mp
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
FACE_MODEL = HERE / "models" / "face_landmarker.task"
HAND_MODEL = HERE / "models" / "hand_landmarker.task"
OUT_JSON = HERE / "mp_hand_topology.json"
TEST_IMG = (
    HERE.parent
    / "gnm_tracker"
    / "GNM"
    / "gnm"
    / "prediction"
    / "fitter"
    / "sample_data"
    / "same_person_images"
    / "set_01"
    / "image_01.jpg"
)


def main() -> None:
    conns = mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS
    single_edges = [[int(c.start), int(c.end)] for c in conns]
    dual_edges = single_edges + [[a + 21, b + 21] for a, b in single_edges]

    data = {
        "num_hand_landmarks": 42,
        "single_hand_edges": single_edges,
        "dual_hand_edges": dual_edges,
    }
    OUT_JSON.write_text(json.dumps(data), encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    print(f"single_hand_edges: {len(single_edges)}, dual_hand_edges: {len(dual_edges)}")

    if FACE_MODEL.is_file() and HAND_MODEL.is_file() and TEST_IMG.is_file():
        f_opts = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=FACE_MODEL.read_bytes()),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        h_opts = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=HAND_MODEL.read_bytes()),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        arr = np.asarray(Image.open(TEST_IMG).convert("RGB"), dtype=np.uint8)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=arr)
        with (
            mp.tasks.vision.FaceLandmarker.create_from_options(f_opts) as flm,
            mp.tasks.vision.HandLandmarker.create_from_options(h_opts) as hlm,
            concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool,
        ):
            flm.detect_for_video(mp_img, 0)
            hlm.detect_for_video(mp_img, 0)
            times = []
            for i in range(1, 11):
                ts = i * 16
                t0 = time.perf_counter()
                ff = pool.submit(flm.detect_for_video, mp_img, ts)
                fh = pool.submit(hlm.detect_for_video, mp_img, ts)
                ff.result()
                fh.result()
                times.append((time.perf_counter() - t0) * 1000.0)
            print(
                f"avg_parallel_ms: {np.mean(times):.2f} ms "
                f"(min={np.min(times):.2f}, max={np.max(times):.2f})"
            )


if __name__ == "__main__":
    main()
