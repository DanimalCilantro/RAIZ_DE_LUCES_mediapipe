"""Real-time CPU TCP facial tracking worker powered by MediaPipe Face Landmarker.

Protocol (little-endian):
  Request:  b'MPFT' + uint32 height + uint32 width + uint32 flags + RGB uint8[H*W*3]
            flags bit 0 = enable_smoothing (light 60 FPS One Euro filters)
            flags bit 1 = reset_tracker
            flags bit 2 = enable_hands (runs 2-hand HandLandmarker in parallel)
  Response: b'MPFR' + uint32 json_len + utf8 json + float32 landmarks[478, 3]
            + float32 hands[42, 3] (when num_hand_landmarks > 0; 0..20=left, 21..41=right)
            landmarks columns = (u, v_td, z_td) with v_td = 1 - y, z_td = -z
            (+Z toward viewer in OpenGL/TD right-handed space).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import json
import logging
import math
import os
import signal
import socket
import struct
import sys
import threading
import time
import traceback
from pathlib import Path

import mediapipe as mp
import numpy as np

REQ_HEADER = struct.Struct('<4sIII')
RESP_HEADER = struct.Struct('<4sI')
REQ_MAGIC = b'MPFT'
RESP_MAGIC = b'MPFR'

FLAG_ENABLE_SMOOTHING = 1 << 0
FLAG_RESET_TRACKER = 1 << 1
FLAG_ENABLE_HANDS = 1 << 2

NUM_LANDMARKS = 478
NUM_HAND_LANDMARKS = 42  # 21 left (0..20) + 21 right (21..41)
PALM_IDXS = (0, 5, 9, 13, 17)
TIP_IDXS = (8, 12, 16, 20)
LOG = logging.getLogger('mp_worker')


def _recv_exact(conn: socket.socket, nbytes: int) -> bytes | None:
  buf = bytearray(nbytes)
  view = memoryview(buf)
  received = 0
  while received < nbytes:
    chunk = conn.recv_into(view[received:], nbytes - received)
    if chunk == 0:
      return None
    received += chunk
  return bytes(buf)


def _start_parent_watchdog(parent_pid: int, stop_event: threading.Event) -> None:
  if parent_pid <= 0:
    return

  def _watch() -> None:
    if sys.platform == 'win32':
      PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
      STILL_ACTIVE = 259
      kernel32 = ctypes.windll.kernel32
      handle = kernel32.OpenProcess(
          PROCESS_QUERY_LIMITED_INFORMATION, False, parent_pid
      )
      if not handle:
        return
      try:
        exit_code = ctypes.c_ulong()
        while not stop_event.is_set():
          ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
          if not ok or exit_code.value != STILL_ACTIVE:
            LOG.info('Parent PID %d exited; shutting down worker.', parent_pid)
            os._exit(0)
          stop_event.wait(2.0)
      finally:
        kernel32.CloseHandle(handle)
    else:
      while not stop_event.is_set():
        try:
          os.kill(parent_pid, 0)
        except OSError:
          os._exit(0)
        stop_event.wait(2.0)

  threading.Thread(target=_watch, daemon=True, name='parent-watchdog').start()


class OneEuroFilter:
  """Lightweight adaptive One Euro Filter for NumPy float32 arrays."""

  def __init__(
      self, min_cutoff: float = 2.2, beta: float = 12.0, d_cutoff: float = 1.0
  ) -> None:
    self.min_cutoff = float(min_cutoff)
    self.beta = float(beta)
    self.d_cutoff = float(d_cutoff)
    self._x_prev: np.ndarray | None = None
    self._dx_prev: np.ndarray | None = None
    self._t_prev: float | None = None

  def reset(self) -> None:
    self._x_prev = None
    self._dx_prev = None
    self._t_prev = None

  @staticmethod
  def _alpha(dt: float, cutoff):
    tau = 1.0 / (2.0 * np.pi * np.maximum(1e-4, cutoff))
    return 1.0 / (1.0 + tau / dt)

  def filter(self, x: np.ndarray, t: float) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if (
        self._x_prev is None
        or self._dx_prev is None
        or self._t_prev is None
        or x.shape != self._x_prev.shape
    ):
      self._x_prev = x.copy()
      self._dx_prev = np.zeros_like(x)
      self._t_prev = float(t)
      return self._x_prev.copy()

    dt = max(1e-3, min(0.5, float(t) - self._t_prev))
    self._t_prev = float(t)
    dx = (x - self._x_prev) / dt
    a_d = self._alpha(dt, self.d_cutoff)
    dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
    cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
    a = self._alpha(dt, cutoff)
    x_hat = a * x + (1.0 - a) * self._x_prev
    self._x_prev = x_hat.astype(np.float32)
    self._dx_prev = dx_hat.astype(np.float32)
    return self._x_prev.copy()


def _matrix_to_pose(mat: np.ndarray) -> dict[str, float]:
  """Extracts translation (m) and Euler angles (deg) from a 4x4 transformation matrix."""
  m = np.asarray(mat, dtype=np.float64)
  tx, ty, tz = float(m[0, 3]), float(m[1, 3]), float(m[2, 3])
  # MediaPipe facial transformation matrix uses centimeters -> convert to meters if large
  if abs(tz) > 5.0:
    tx *= 0.01
    ty *= 0.01
    tz *= 0.01
  r00, r10, r20 = m[0, 0], m[1, 0], m[2, 0]
  r21, r22 = m[2, 1], m[2, 2]
  sy = math.sqrt(r00 * r00 + r10 * r10)
  if sy > 1e-6:
    rx = math.atan2(r21, r22)
    ry = math.atan2(-r20, sy)
    rz = math.atan2(r10, r00)
  else:
    rx = math.atan2(-m[1, 2], m[1, 1])
    ry = math.atan2(-r20, sy)
    rz = 0.0
  return {
      'tx': tx,
      'ty': ty,
      'tz': tz,
      'rx': math.degrees(rx),
      'ry': math.degrees(ry),
      'rz': math.degrees(rz),
  }


def _empty_hand_metrics() -> dict[str, float | int]:
  return {
      'detected': 0,
      'cx': 0.0,
      'cy': 0.0,
      'cz': 0.0,
      'vx': 0.0,
      'vy': 0.0,
      'speed': 0.0,
      'openness': 0.0,
      'pinch': 0.0,
      'index_x': 0.0,
      'index_y': 0.0,
  }


class MediaPipeTrackerEngine:
  """Wraps MediaPipe FaceLandmarker + HandLandmarker in parallel CPU VIDEO mode."""

  def __init__(self, model_path: Path, hand_model_path: Path | None = None) -> None:
    self._model_bytes = model_path.read_bytes()
    self._hand_model_bytes = (
        hand_model_path.read_bytes()
        if hand_model_path is not None and hand_model_path.is_file()
        else None
    )
    self._landmarker = self._create_landmarker()
    self._hand_landmarker = self._create_hand_landmarker() if self._hand_model_bytes else None
    self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)
    self._t_start = time.perf_counter()
    self._last_ts_ms = -1
    self._last_fps_time = time.perf_counter()
    self._fps_ema = 0.0
    self._frame_count = 0
    self._filt_lm = OneEuroFilter(min_cutoff=2.2, beta=12.0, d_cutoff=1.0)
    self._filt_bs = OneEuroFilter(min_cutoff=2.5, beta=15.0, d_cutoff=1.0)
    self._filt_hand = [
        OneEuroFilter(min_cutoff=2.2, beta=15.0, d_cutoff=1.0),
        OneEuroFilter(min_cutoff=2.2, beta=15.0, d_cutoff=1.0),
    ]
    self._prev_palm: list[tuple[float, float, float] | None] = [None, None]
    self._vel_ema = [np.zeros(2, dtype=np.float32), np.zeros(2, dtype=np.float32)]
    LOG.info(
        'MediaPipe FaceLandmarker ready (model=%s, hands=%s).',
        model_path,
        hand_model_path if self._hand_landmarker is not None else 'disabled',
    )

  def _create_landmarker(self):
    base_opts = mp.tasks.BaseOptions(model_asset_buffer=self._model_bytes)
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
    return mp.tasks.vision.FaceLandmarker.create_from_options(opts)

  def _create_hand_landmarker(self):
    base_opts = mp.tasks.BaseOptions(model_asset_buffer=self._hand_model_bytes)
    opts = mp.tasks.vision.HandLandmarkerOptions(
        base_options=base_opts,
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(opts)

  def _reset_hand_slot(self, slot: int) -> None:
    self._filt_hand[slot].reset()
    self._prev_palm[slot] = None
    self._vel_ema[slot][:] = 0.0

  def reset(self) -> None:
    try:
      self._landmarker.close()
    except Exception:
      pass
    if self._hand_landmarker is not None:
      try:
        self._hand_landmarker.close()
      except Exception:
        pass
    self._landmarker = self._create_landmarker()
    if self._hand_model_bytes:
      self._hand_landmarker = self._create_hand_landmarker()
    self._last_ts_ms = -1
    self._t_start = time.perf_counter()
    self._filt_lm.reset()
    self._filt_bs.reset()
    self._reset_hand_slot(0)
    self._reset_hand_slot(1)

  def close(self) -> None:
    try:
      self._executor.shutdown(wait=False, cancel_futures=True)
    except Exception:
      pass
    try:
      self._landmarker.close()
    except Exception:
      pass
    if self._hand_landmarker is not None:
      try:
        self._hand_landmarker.close()
      except Exception:
        pass

  def _parse_hands(
      self, hand_res, enable_smoothing: bool, t_filt: float
  ) -> tuple[np.ndarray, dict]:
    hands_out = np.zeros((NUM_HAND_LANDMARKS, 3), dtype=np.float32)
    slot_metrics = [_empty_hand_metrics(), _empty_hand_metrics()]
    slot_pts: list[np.ndarray | None] = [None, None]

    if hand_res is not None and hand_res.hand_landmarks:
      assigned: dict[int, int] = {}
      for i, hlm in enumerate(hand_res.hand_landmarks[:2]):
        label = ''
        if hand_res.handedness and i < len(hand_res.handedness) and hand_res.handedness[i]:
          label = hand_res.handedness[i][0].category_name.lower()
        pref = 0 if label == 'left' else 1
        slot = pref if pref not in assigned else (1 - pref)
        assigned[slot] = i

        pts21 = np.zeros((21, 3), dtype=np.float32)
        for j in range(min(21, len(hlm))):
          p = hlm[j]
          pts21[j, 0] = p.x
          pts21[j, 1] = 1.0 - p.y
          pts21[j, 2] = -p.z
        if enable_smoothing:
          pts21 = self._filt_hand[slot].filter(pts21, t_filt)
        slot_pts[slot] = pts21

    for slot in (0, 1):
      pts21 = slot_pts[slot]
      if pts21 is None:
        self._reset_hand_slot(slot)
        continue

      hands_out[slot * 21 : (slot + 1) * 21] = pts21
      palm = np.mean(pts21[list(PALM_IDXS), :], axis=0)
      cx, cy, cz = float(palm[0]), float(palm[1]), float(palm[2])
      palm_size = max(1e-4, float(np.linalg.norm(pts21[9, :2] - pts21[0, :2])))

      tip_dists = [float(np.linalg.norm(pts21[idx, :2] - pts21[0, :2])) for idx in TIP_IDXS]
      open_ratio = (sum(tip_dists) / len(tip_dists)) / palm_size
      openness = max(0.0, min(1.0, (open_ratio - 0.85) / 1.15))

      pinch_dist = float(np.linalg.norm(pts21[4, :2] - pts21[8, :2])) / palm_size
      pinch = max(0.0, min(1.0, 1.0 - (pinch_dist / 0.75)))

      prev = self._prev_palm[slot]
      if prev is not None:
        dt = max(1e-3, min(0.5, t_filt - prev[2]))
        inst_vx = (cx - prev[0]) / dt
        inst_vy = (cy - prev[1]) / dt
        self._vel_ema[slot][0] = 0.65 * self._vel_ema[slot][0] + 0.35 * inst_vx
        self._vel_ema[slot][1] = 0.65 * self._vel_ema[slot][1] + 0.35 * inst_vy
      else:
        self._vel_ema[slot][:] = 0.0
      self._prev_palm[slot] = (cx, cy, t_filt)

      vx = float(self._vel_ema[slot][0])
      vy = float(self._vel_ema[slot][1])
      speed = math.sqrt(vx * vx + vy * vy)

      slot_metrics[slot] = {
          'detected': 1,
          'cx': cx,
          'cy': cy,
          'cz': cz,
          'vx': vx,
          'vy': vy,
          'speed': speed,
          'openness': openness,
          'pinch': pinch,
          'index_x': float(pts21[8, 0]),
          'index_y': float(pts21[8, 1]),
      }

    hands_detected = int(slot_metrics[0]['detected']) + int(slot_metrics[1]['detected'])
    hand_distance = 0.0
    if hands_detected == 2:
      dx = float(slot_metrics[1]['cx']) - float(slot_metrics[0]['cx'])
      dy = float(slot_metrics[1]['cy']) - float(slot_metrics[0]['cy'])
      hand_distance = math.sqrt(dx * dx + dy * dy)

    hands_meta = {
        'hands_detected': hands_detected,
        'hand_distance': hand_distance,
        'left': slot_metrics[0],
        'right': slot_metrics[1],
    }
    return hands_out, hands_meta

  def process_frame(
      self,
      rgb: np.ndarray,
      enable_smoothing: bool = True,
      reset_tracker: bool = False,
      enable_hands: bool = True,
  ) -> tuple[dict, np.ndarray, np.ndarray]:
    t0 = time.perf_counter()
    if reset_tracker:
      self.reset()

    ts_ms = int((t0 - self._t_start) * 1000.0)
    if ts_ms <= self._last_ts_ms:
      ts_ms = self._last_ts_ms + 1
    self._last_ts_ms = ts_ms

    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    run_hands = bool(enable_hands and self._hand_landmarker is not None)
    if run_hands:
      f_face = self._executor.submit(self._landmarker.detect_for_video, mp_img, ts_ms)
      f_hand = self._executor.submit(self._hand_landmarker.detect_for_video, mp_img, ts_ms)
      res = f_face.result()
      hand_res = f_hand.result()
    else:
      res = self._landmarker.detect_for_video(mp_img, ts_ms)
      hand_res = None

    t_filt = time.perf_counter()
    hands_out, hands_meta = self._parse_hands(hand_res, enable_smoothing, t_filt)

    landmarks_out = np.zeros((NUM_LANDMARKS, 3), dtype=np.float32)
    if not res.face_landmarks:
      self._filt_lm.reset()
      self._filt_bs.reset()
      meta = self._build_meta(
          face_detected=0,
          status='tracking_hands' if hands_meta['hands_detected'] > 0 else 'searching',
          t0=t0,
          hands=hands_meta,
      )
      return meta, landmarks_out, np.ascontiguousarray(hands_out, dtype=np.float32)

    flm = res.face_landmarks[0]
    npts = min(NUM_LANDMARKS, len(flm))
    for i in range(npts):
      p = flm[i]
      landmarks_out[i, 0] = p.x
      landmarks_out[i, 1] = 1.0 - p.y
      landmarks_out[i, 2] = -p.z

    if enable_smoothing:
      landmarks_out = self._filt_lm.filter(landmarks_out, t_filt)

    u = landmarks_out[:npts, 0]
    v = landmarks_out[:npts, 1]
    x0, x1 = float(np.min(u)), float(np.max(u))
    y0, y1 = float(np.min(v)), float(np.max(v))
    bbox = [x0, y0, x1 - x0, y1 - y0]
    head_center = [0.5 * (x0 + x1), 0.5 * (y0 + y1)]
    head_scale = max(x1 - x0, y1 - y0)

    blendshapes_dict: dict[str, float] | None = None
    if res.face_blendshapes:
      bs_cats = res.face_blendshapes[0]
      names = [c.category_name for c in bs_cats]
      scores = np.array([c.score for c in bs_cats], dtype=np.float32)
      if enable_smoothing:
        scores = self._filt_bs.filter(scores, t_filt)
      blendshapes_dict = {names[i]: float(scores[i]) for i in range(len(names))}

    pose_dict = None
    if res.facial_transformation_matrixes:
      pose_dict = _matrix_to_pose(res.facial_transformation_matrixes[0])

    meta = self._build_meta(
        face_detected=1,
        status='tracking',
        t0=t0,
        bbox=bbox,
        head_center=head_center,
        head_scale=head_scale,
        pose=pose_dict,
        blendshapes=blendshapes_dict,
        hands=hands_meta,
    )
    return (
        meta,
        np.ascontiguousarray(landmarks_out, dtype=np.float32),
        np.ascontiguousarray(hands_out, dtype=np.float32),
    )

  def _build_meta(
      self,
      *,
      face_detected: int,
      status: str,
      t0: float,
      bbox: list[float] | None = None,
      head_center: list[float] | None = None,
      head_scale: float = 0.0,
      pose: dict[str, float] | None = None,
      blendshapes: dict[str, float] | None = None,
      hands: dict | None = None,
  ) -> dict:
    now = time.perf_counter()
    dt = now - self._last_fps_time
    self._last_fps_time = now
    if dt > 1e-4:
      inst_fps = 1.0 / dt
      self._fps_ema = (
          inst_fps if self._fps_ema <= 0.0 else (0.8 * self._fps_ema + 0.2 * inst_fps)
      )
    self._frame_count += 1
    infer_ms = (now - t0) * 1000.0
    return {
        'face_detected': face_detected,
        'status': status,
        'fps': round(self._fps_ema, 2),
        'infer_ms': round(infer_ms, 2),
        'frame_count': self._frame_count,
        'num_landmarks': NUM_LANDMARKS,
        'num_hand_landmarks': NUM_HAND_LANDMARKS,
        'bbox': bbox or [0.0, 0.0, 0.0, 0.0],
        'head_center': head_center or [0.5, 0.5],
        'head_scale': round(float(head_scale), 5),
        'pose': pose,
        'blendshapes': blendshapes,
        'hands': hands,
    }


def serve(args: argparse.Namespace) -> None:
  stop_event = threading.Event()
  _start_parent_watchdog(args.parent_pid, stop_event)

  def _handle_sig(*_sig) -> None:
    stop_event.set()

  signal.signal(signal.SIGINT, _handle_sig)
  signal.signal(signal.SIGTERM, _handle_sig)

  model_path = Path(args.model)
  if not model_path.is_file():
    raise FileNotFoundError(f'MediaPipe model not found: {model_path}')

  hand_model_path = Path(args.hand_model) if args.hand_model else None
  engine = MediaPipeTrackerEngine(model_path, hand_model_path=hand_model_path)

  srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
  srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
  srv.bind((args.host, args.port))
  srv.listen(1)
  srv.settimeout(0.5)
  LOG.info('MediaPipe worker listening on %s:%d', args.host, args.port)
  print(f'READY {args.host}:{args.port}', flush=True)

  try:
    while not stop_event.is_set():
      try:
        conn, addr = srv.accept()
      except socket.timeout:
        continue
      LOG.info('Client connected from %s', addr)
      conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
      conn.settimeout(30.0)
      try:
        while not stop_event.is_set():
          header = _recv_exact(conn, REQ_HEADER.size)
          if header is None:
            break
          magic, h, w, flags = REQ_HEADER.unpack(header)
          if magic != REQ_MAGIC:
            LOG.warning('Bad request magic: %r', magic)
            break
          nbytes = int(h) * int(w) * 3
          raw = _recv_exact(conn, nbytes)
          if raw is None:
            break
          rgb = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 3))
          meta, landmarks, hands = engine.process_frame(
              rgb,
              enable_smoothing=bool(flags & FLAG_ENABLE_SMOOTHING),
              reset_tracker=bool(flags & FLAG_RESET_TRACKER),
              enable_hands=bool(flags & FLAG_ENABLE_HANDS),
          )
          meta_bytes = json.dumps(meta).encode('utf-8')
          lm_bytes = landmarks.tobytes(order='C')
          hands_bytes = hands.tobytes(order='C')
          conn.sendall(RESP_HEADER.pack(RESP_MAGIC, len(meta_bytes)))
          conn.sendall(meta_bytes)
          conn.sendall(lm_bytes)
          conn.sendall(hands_bytes)
      except (OSError, BrokenPipeError, ConnectionResetError):
        pass
      except Exception:  # pylint: disable=broad-except
        LOG.error('Client loop error:\n%s', traceback.format_exc())
      finally:
        try:
          conn.close()
        except OSError:
          pass
  finally:
    engine.close()
    try:
      srv.close()
    except OSError:
      pass


def main() -> None:
  default_model = str(Path(__file__).resolve().parent / 'models' / 'face_landmarker.task')
  default_hand_model = str(Path(__file__).resolve().parent / 'models' / 'hand_landmarker.task')
  ap = argparse.ArgumentParser()
  ap.add_argument('--host', default='127.0.0.1')
  ap.add_argument('--port', type=int, default=13520)
  ap.add_argument('--parent-pid', type=int, default=0)
  ap.add_argument('--model', default=default_model)
  ap.add_argument('--hand-model', default=default_hand_model)
  args = ap.parse_args()
  logging.basicConfig(level=logging.INFO, format='[%(name)s] %(message)s')
  serve(args)


if __name__ == '__main__':
  main()
