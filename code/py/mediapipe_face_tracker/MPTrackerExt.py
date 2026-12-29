"""TouchDesigner extension managing the Python 3.12 MediaPipe Face Landmarker worker."""

import json
import os
import socket
import struct
import subprocess
import threading
import time
import numpy as np

REQ_HEADER = struct.Struct('<4sIII')
RESP_HEADER = struct.Struct('<4sI')
REQ_MAGIC = b'MPFT'
RESP_MAGIC = b'MPFR'

FLAG_ENABLE_SMOOTHING = 1 << 0
FLAG_RESET_TRACKER = 1 << 1
FLAG_ENABLE_HANDS = 1 << 2

NUM_LANDMARKS = 478
NUM_HAND_LANDMARKS = 42

DEFAULT_TRACKING_CHANS = (
	'face_detected',
	'worker_fps',
	'infer_ms',
	'bbox_x',
	'bbox_y',
	'bbox_w',
	'bbox_h',
	'head_cx',
	'head_cy',
	'head_scale',
	'tx',
	'ty',
	'tz',
	'rx',
	'ry',
	'rz',
)

DEFAULT_HAND_METRIC_CHANS = (
	'hands_detected',
	'hand_distance',
	'left_detected',
	'left_cx',
	'left_cy',
	'left_cz',
	'left_vx',
	'left_vy',
	'left_speed',
	'left_openness',
	'left_pinch',
	'left_index_x',
	'left_index_y',
	'right_detected',
	'right_cx',
	'right_cy',
	'right_cz',
	'right_vx',
	'right_vy',
	'right_speed',
	'right_openness',
	'right_pinch',
	'right_index_x',
	'right_index_y',
)


def _recv_exact(sock, nbytes):
	buf = bytearray(nbytes)
	mv = memoryview(buf)
	got = 0
	while got < nbytes:
		chunk = sock.recv_into(mv[got:], nbytes - got)
		if chunk == 0:
			return None
		got += chunk
	return bytes(buf)


class MPTrackerExt:
	"""Controls the external MediaPipe worker and populates TD CHOPs."""

	def __init__(self, ownerComp):
		self.ownerComp = ownerComp
		self._proc = None
		self._thread = None
		self._stop_event = threading.Event()
		self._lock = threading.Lock()
		self._pending_frame = None
		self._latest_result = None
		self._result_seq = 0
		self._applied_seq = -1
		self._status_text = 'Idle'
		self._connected = False
		self._last_send_time = 0.0
		self._reset_queued = False
		self._blendshape_names = []
		self._init_empty_chops()

	def _init_empty_chops(self):
		try:
			tr = self.ownerComp.op('script_tracking')
			if tr is not None:
				tr.clear()
				tr.numSamples = 1
				for name in DEFAULT_TRACKING_CHANS:
					ch = tr.appendChan(name)
					ch[0] = 0.0
			bs = self.ownerComp.op('script_blendshapes')
			if bs is not None:
				bs.clear()
				bs.numSamples = 1
				ch = bs.appendChan('blendshapes_ready')
				ch[0] = 0.0
			lm = self.ownerComp.op('script_landmarks')
			if lm is not None:
				lm.clear()
				lm.numSamples = NUM_LANDMARKS
				for name in ('u', 'v', 'z', 'px', 'py', 'pz'):
					ch = lm.appendChan(name)
					ch.vals = np.zeros(NUM_LANDMARKS, dtype=np.float32)
			h_op = self.ownerComp.op('script_hands')
			if h_op is not None:
				h_op.clear()
				h_op.numSamples = NUM_HAND_LANDMARKS
				hid = np.zeros(NUM_HAND_LANDMARKS, dtype=np.float32)
				hid[21:] = 1.0
				for name in ('u', 'v', 'z', 'px', 'py', 'pz', 'hand_id', 'detected'):
					ch = h_op.appendChan(name)
					ch.vals = hid if name == 'hand_id' else np.zeros(NUM_HAND_LANDMARKS, dtype=np.float32)
			hm_op = self.ownerComp.op('script_hand_metrics')
			if hm_op is not None:
				hm_op.clear()
				hm_op.numSamples = 1
				for name in DEFAULT_HAND_METRIC_CHANS:
					ch = hm_op.appendChan(name)
					ch[0] = 0.0
		except Exception as exc:
			debug('[MPTrackerExt] init_empty_chops error:', exc)

	def _set_status(self, text):
		with self._lock:
			self._status_text = str(text)

	def _sync_status_pars(self, face_detected=None, fps=None):
		try:
			with self._lock:
				st = self._status_text
			if str(self.ownerComp.par.Status.eval()) != st:
				self.ownerComp.par.Status = st
			if face_detected is not None:
				self.ownerComp.par.Facedetected = bool(face_detected)
			if fps is not None:
				self.ownerComp.par.Workerfps = round(float(fps), 2)
		except Exception:
			pass

	@staticmethod
	def _resolve_project_path(raw_path, fallback_rel):
		raw = str(raw_path or '').strip()
		if raw and os.path.isfile(raw):
			return raw
		candidates = []
		if raw and not os.path.isabs(raw):
			candidates.append(os.path.join(project.folder, raw))
		candidates.append(os.path.join(project.folder, fallback_rel))
		candidates.append(os.path.join(project.folder, 'RAÍZ DE LUCES', fallback_rel))
		for c in candidates:
			if os.path.isfile(c):
				return os.path.abspath(c)
		return raw

	def StartWorker(self):
		self.StopWorker()
		py_path = self._resolve_project_path(
			self.ownerComp.par.Pythonpath.eval(),
			os.path.join('mediapipe_tracker', '.venv', 'Scripts', 'python.exe'),
		)
		script_path = self._resolve_project_path(
			self.ownerComp.par.Workerscript.eval(),
			os.path.join('mediapipe_tracker', 'mp_worker.py'),
		)
		port = int(self.ownerComp.par.Port.eval())

		if not os.path.isfile(py_path):
			self._set_status(f'Missing python: {py_path}')
			self._sync_status_pars()
			return
		if not os.path.isfile(script_path):
			self._set_status(f'Missing script: {script_path}')
			self._sync_status_pars()
			return

		cmd = [
			py_path,
			script_path,
			'--host', '127.0.0.1',
			'--port', str(port),
			'--parent-pid', str(os.getpid()),
		]
		creationflags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
		self._stop_event.clear()
		self._connected = False
		self._set_status('Starting worker...')
		try:
			self._proc = subprocess.Popen(
				cmd,
				stdout=subprocess.DEVNULL,
				stderr=subprocess.DEVNULL,
				creationflags=creationflags,
			)
		except Exception as exc:
			self._proc = None
			self._set_status(f'Launch error: {exc}')
			self._sync_status_pars()
			return

		self._thread = threading.Thread(
			target=self._client_loop,
			args=(port,),
			daemon=True,
			name='mp-td-client',
		)
		self._thread.start()

	def StopWorker(self):
		self._stop_event.set()
		self._connected = False
		with self._lock:
			self._pending_frame = None
		if self._thread is not None and self._thread.is_alive():
			self._thread.join(timeout=1.5)
		self._thread = None
		if self._proc is not None:
			try:
				if self._proc.poll() is None:
					self._proc.terminate()
					try:
						self._proc.wait(timeout=2.0)
					except subprocess.TimeoutExpired:
						self._proc.kill()
			except Exception:
				pass
			self._proc = None
		self._set_status('Idle')
		self._sync_status_pars(face_detected=False, fps=0.0)

	def RestartWorker(self):
		self.StopWorker()
		if bool(self.ownerComp.par.Active.eval()):
			self.StartWorker()

	def ResetTracker(self):
		with self._lock:
			self._reset_queued = True

	def onDestroyTD(self):
		self.StopWorker()

	def onParValueChange(self, par, prev):
		name = par.name
		if name == 'Active':
			if bool(par.eval()):
				self.StartWorker()
			else:
				self.StopWorker()
		elif name in ('Port', 'Pythonpath', 'Workerscript'):
			if bool(self.ownerComp.par.Active.eval()):
				self.RestartWorker()

	def onParPulse(self, par):
		name = par.name
		if name == 'Resettracker':
			self.ResetTracker()
		elif name == 'Restartworker':
			self.RestartWorker()

	def _client_loop(self, port):
		sock = None
		try:
			while not self._stop_event.is_set():
				if self._proc is not None and self._proc.poll() is not None:
					self._set_status(f'Worker exited ({self._proc.returncode})')
					self._connected = False
					break

				if sock is None:
					try:
						s = socket.create_connection(('127.0.0.1', port), timeout=1.0)
						s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
						s.settimeout(30.0)
						sock = s
						self._connected = True
						self._set_status('Connected')
					except OSError:
						self._set_status('Loading MediaPipe model...')
						self._stop_event.wait(0.2)
						continue

				item = None
				with self._lock:
					if self._pending_frame is not None:
						item = self._pending_frame
						self._pending_frame = None

				if item is None:
					self._stop_event.wait(0.002)
					continue

				arr, flags = item
				try:
					rgb_f = arr[::-1, :, :3]
					rgb_u8 = np.ascontiguousarray(
						np.clip(rgb_f * 255.0, 0.0, 255.0), dtype=np.uint8
					)
					h, w = rgb_u8.shape[:2]
					hdr = REQ_HEADER.pack(REQ_MAGIC, h, w, flags)
					sock.sendall(hdr)
					sock.sendall(rgb_u8.tobytes(order='C'))

					resp_hdr = _recv_exact(sock, RESP_HEADER.size)
					if resp_hdr is None:
						raise OSError('EOF reading header')
					magic, json_len = RESP_HEADER.unpack(resp_hdr)
					if magic != RESP_MAGIC:
						raise OSError(f'Bad magic: {magic!r}')
					meta_raw = _recv_exact(sock, json_len)
					if meta_raw is None:
						raise OSError('EOF reading meta')
					meta = json.loads(meta_raw.decode('utf-8'))
					npts = int(meta.get('num_landmarks', NUM_LANDMARKS))
					lm_raw = _recv_exact(sock, npts * 3 * 4)
					if lm_raw is None:
						raise OSError('EOF reading landmarks')
					lm = np.frombuffer(lm_raw, dtype=np.float32).reshape((npts, 3)).copy()

					nhpts = int(meta.get('num_hand_landmarks', 0))
					hands = None
					if nhpts > 0:
						h_raw = _recv_exact(sock, nhpts * 3 * 4)
						if h_raw is None:
							raise OSError('EOF reading hands')
						hands = np.frombuffer(h_raw, dtype=np.float32).reshape((nhpts, 3)).copy()

					with self._lock:
						self._result_seq += 1
						self._latest_result = (self._result_seq, meta, lm, hands)
						self._status_text = str(meta.get('status', 'tracking'))
				except (OSError, ValueError):
					try:
						sock.close()
					except OSError:
						pass
					sock = None
					self._connected = False
					self._set_status('Reconnecting...')
					self._stop_event.wait(0.2)
		finally:
			if sock is not None:
				try:
					sock.close()
				except OSError:
					pass

	def _apply_result(self, meta, lm, hands=None):
		tr = self.ownerComp.op('script_tracking')
		bs = self.ownerComp.op('script_blendshapes')
		lm_op = self.ownerComp.op('script_landmarks')
		h_op = self.ownerComp.op('script_hands')
		hm_op = self.ownerComp.op('script_hand_metrics')
		vid = self.ownerComp.op('null_video')

		aspect = 9.0 / 16.0
		if vid is not None and vid.width > 0 and vid.height > 0:
			aspect = float(vid.height) / float(vid.width)

		face_det = float(meta.get('face_detected', 0))
		fps = float(meta.get('fps', 0.0))
		infer_ms = float(meta.get('infer_ms', 0.0))
		bbox = meta.get('bbox') or [0.0, 0.0, 0.0, 0.0]
		hc = meta.get('head_center') or [0.5, 0.5]
		hs = float(meta.get('head_scale', 0.0))
		pose = meta.get('pose') or {}

		vals = {
			'face_detected': face_det,
			'worker_fps': fps,
			'infer_ms': infer_ms,
			'bbox_x': float(bbox[0]),
			'bbox_y': float(bbox[1]),
			'bbox_w': float(bbox[2]),
			'bbox_h': float(bbox[3]),
			'head_cx': float(hc[0]),
			'head_cy': float(hc[1]),
			'head_scale': hs,
			'tx': float(pose.get('tx', 0.0)),
			'ty': float(pose.get('ty', 0.0)),
			'tz': float(pose.get('tz', 0.0)),
			'rx': float(pose.get('rx', 0.0)),
			'ry': float(pose.get('ry', 0.0)),
			'rz': float(pose.get('rz', 0.0)),
		}

		if tr is not None:
			tr.clear()
			tr.numSamples = 1
			for cname in DEFAULT_TRACKING_CHANS:
				ch = tr.appendChan(cname)
				ch[0] = vals.get(cname, 0.0)

		blendshapes = meta.get('blendshapes')
		if bs is not None and blendshapes:
			names = list(blendshapes.keys())
			bs.clear()
			bs.numSamples = 1
			for bname in names:
				ch = bs.appendChan(bname)
				ch[0] = float(blendshapes[bname])
			self._blendshape_names = names
		elif bs is not None and self._blendshape_names and not face_det:
			bs.clear()
			bs.numSamples = 1
			for bname in self._blendshape_names:
				ch = bs.appendChan(bname)
				ch[0] = 0.0

		if lm_op is not None:
			npts = lm.shape[0]
			u = lm[:, 0]
			v = lm[:, 1]
			z = lm[:, 2]
			if face_det > 0.5:
				px = u
				py = v * aspect
				pz = z
			else:
				px = np.full(npts, -10.0, dtype=np.float32)
				py = np.full(npts, -10.0, dtype=np.float32)
				pz = np.zeros(npts, dtype=np.float32)

			lm_op.clear()
			lm_op.numSamples = npts
			for cname, arr_vals in (
				('u', u),
				('v', v),
				('z', z),
				('px', px),
				('py', py),
				('pz', pz),
			):
				ch = lm_op.appendChan(cname)
				ch.vals = arr_vals

		hands_meta = meta.get('hands') or {}
		left_m = hands_meta.get('left') or {}
		right_m = hands_meta.get('right') or {}
		left_det = float(left_m.get('detected', 0))
		right_det = float(right_m.get('detected', 0))

		if hm_op is not None:
			hm_vals = {
				'hands_detected': float(hands_meta.get('hands_detected', 0)),
				'hand_distance': float(hands_meta.get('hand_distance', 0.0)),
			}
			for prefix, src in (('left', left_m), ('right', right_m)):
				for k in (
					'detected', 'cx', 'cy', 'cz', 'vx', 'vy', 'speed',
					'openness', 'pinch', 'index_x', 'index_y',
				):
					hm_vals[f'{prefix}_{k}'] = float(src.get(k, 0.0))
			hm_op.clear()
			hm_op.numSamples = 1
			for cname in DEFAULT_HAND_METRIC_CHANS:
				ch = hm_op.appendChan(cname)
				ch[0] = hm_vals.get(cname, 0.0)

		if h_op is not None:
			if hands is None or hands.shape[0] < NUM_HAND_LANDMARKS:
				hands_arr = np.zeros((NUM_HAND_LANDMARKS, 3), dtype=np.float32)
			else:
				hands_arr = hands[:NUM_HAND_LANDMARKS]
			hu = hands_arr[:, 0]
			hv = hands_arr[:, 1]
			hz = hands_arr[:, 2]
			hpx = np.full(NUM_HAND_LANDMARKS, -10.0, dtype=np.float32)
			hpy = np.full(NUM_HAND_LANDMARKS, -10.0, dtype=np.float32)
			hpz = np.zeros(NUM_HAND_LANDMARKS, dtype=np.float32)
			hdet = np.zeros(NUM_HAND_LANDMARKS, dtype=np.float32)
			hid = np.zeros(NUM_HAND_LANDMARKS, dtype=np.float32)
			hid[21:] = 1.0
			if left_det > 0.5:
				hpx[:21] = hu[:21]
				hpy[:21] = hv[:21] * aspect
				hpz[:21] = hz[:21]
				hdet[:21] = 1.0
			if right_det > 0.5:
				hpx[21:] = hu[21:]
				hpy[21:] = hv[21:] * aspect
				hpz[21:] = hz[21:]
				hdet[21:] = 1.0
			h_op.clear()
			h_op.numSamples = NUM_HAND_LANDMARKS
			for cname, arr_vals in (
				('u', hu),
				('v', hv),
				('z', hz),
				('px', hpx),
				('py', hpy),
				('pz', hpz),
				('hand_id', hid),
				('detected', hdet),
			):
				ch = h_op.appendChan(cname)
				ch.vals = arr_vals

		self._sync_status_pars(face_detected=(face_det > 0.5), fps=fps)

	def TickFrame(self):
		active = bool(self.ownerComp.par.Active.eval())
		if not active:
			if self._proc is not None:
				self.StopWorker()
			return

		if self._proc is None or self._proc.poll() is not None:
			self.StartWorker()
			self._sync_status_pars()
			return

		res = None
		with self._lock:
			if self._latest_result is not None and self._latest_result[0] != self._applied_seq:
				res = self._latest_result
				self._applied_seq = res[0]
		if res is not None:
			self._apply_result(res[1], res[2], res[3])
		else:
			self._sync_status_pars()

		if not self._connected:
			return

		now = time.perf_counter()
		max_fps = max(1.0, float(self.ownerComp.par.Maxfps.eval()))
		if (now - self._last_send_time) < (1.0 / max_fps):
			return

		with self._lock:
			busy = self._pending_frame is not None
		if busy:
			return

		analysis_top = self.ownerComp.op('null_analysis')
		if analysis_top is None or analysis_top.width <= 0 or analysis_top.height <= 0:
			return

		arr = analysis_top.numpyArray(delayed=True)
		if arr is None or arr.ndim != 3 or arr.shape[2] < 3:
			return

		flags = 0
		if bool(self.ownerComp.par.Smoothing.eval()):
			flags |= FLAG_ENABLE_SMOOTHING
		try:
			if bool(self.ownerComp.par.Enablehands.eval()):
				flags |= FLAG_ENABLE_HANDS
		except Exception:
			pass

		with self._lock:
			if self._reset_queued:
				flags |= FLAG_RESET_TRACKER
				self._reset_queued = False
			self._pending_frame = (arr.copy(), flags)
		self._last_send_time = now
