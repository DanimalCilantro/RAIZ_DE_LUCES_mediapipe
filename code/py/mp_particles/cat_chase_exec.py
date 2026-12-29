import math


def _get_chan(chop, name, default=0.0):
	if chop is None:
		return default
	ch = chop.chan(name)
	if ch is None or len(ch) <= 0:
		return default
	return float(ch[0])


def _smoothstep(e0, e1, x):
	t = max(0.0, min(1.0, (x - e0) / max(1e-6, e1 - e0)))
	return t * t * (3.0 - 2.0 * t)


def onFrameEnd(frame):
	comp = parent.MPParticles
	if comp is None:
		return

	state_op = comp.op('script_cat_state')
	if state_op is None:
		return

	tr = comp.op('null_tracking')
	bs = comp.op('null_blendshapes')
	hm = comp.op('null_hand_metrics')
	vid = parent.Project.op('mediapipe_face_tracker/null_video')

	aspect = 9.0 / 16.0
	if vid is not None and vid.width > 0 and vid.height > 0:
		aspect = float(vid.height) / float(vid.width)
	elif int(comp.par.Resw.eval()) > 0:
		aspect = float(comp.par.Resh.eval()) / float(comp.par.Resw.eval())

	dt = max(1.0 / 120.0, min(0.05, 1.0 / max(1.0, me.time.rate)))

	st = comp.storage
	if 'cat_x' not in st:
		st['morph'] = 0.0
		st['auto_morph'] = 0.0
		st['hand_hold'] = 0.0
		st['cat_x'] = 0.5
		st['cat_y'] = 0.5 * aspect
		st['cat_vx'] = 0.0
		st['cat_vy'] = 0.0
		st['cat_tilt'] = 0.0
		st['cat_scale'] = 0.24

	face_det = _get_chan(tr, 'face_detected', 0.0)
	head_cx = _get_chan(tr, 'head_cx', 0.5)
	head_cy = _get_chan(tr, 'head_cy', 0.5)
	head_scale = _get_chan(tr, 'head_scale', 0.34)

	hands_det = _get_chan(hm, 'hands_detected', 0.0)
	l_det = _get_chan(hm, 'left_detected', 0.0)
	r_det = _get_chan(hm, 'right_detected', 0.0)
	l_spd = _get_chan(hm, 'left_speed', 0.0)
	r_spd = _get_chan(hm, 'right_speed', 0.0)
	l_ix = _get_chan(hm, 'left_index_x', 0.5)
	l_iy = _get_chan(hm, 'left_index_y', 0.5)
	r_ix = _get_chan(hm, 'right_index_x', 0.5)
	r_iy = _get_chan(hm, 'right_index_y', 0.5)

	auto_on = bool(comp.par.Automorph.eval())
	chase_on = bool(comp.par.Chasehand.eval())
	manual_morph = max(0.0, min(1.0, float(comp.par.Catmorph.eval())))
	chase_speed = max(0.3, min(2.5, float(comp.par.Chasespeed.eval())))

	# Auto-morph smoothly when a hand appears, hold briefly, then return to face
	auto_m = float(st.get('auto_morph', 0.0))
	hand_hold = float(st.get('hand_hold', 0.0))
	if auto_on and hands_det > 0.5:
		hand_hold = 1.5
		auto_m += (1.0 - auto_m) * min(1.0, dt * 2.8)
	elif auto_on:
		if hand_hold > 0.0:
			hand_hold = max(0.0, hand_hold - dt)
		else:
			auto_m += (0.0 - auto_m) * min(1.0, dt * 1.4)
	else:
		auto_m = 0.0
		hand_hold = 0.0

	morph = max(manual_morph, auto_m)
	st['auto_morph'] = auto_m
	st['hand_hold'] = hand_hold
	st['morph'] = morph

	# Determine target position: face center -> active hand fingertip
	face_tx = head_cx if face_det > 0.5 else 0.5
	face_ty = (head_cy * aspect) if face_det > 0.5 else (0.5 * aspect)
	tx, ty = face_tx, face_ty

	if chase_on and hands_det > 0.5:
		if l_det > 0.5 and r_det > 0.5:
			if l_spd >= r_spd:
				hx, hy = l_ix, l_iy * aspect
			else:
				hx, hy = r_ix, r_iy * aspect
		elif l_det > 0.5:
			hx, hy = l_ix, l_iy * aspect
		else:
			hx, hy = r_ix, r_iy * aspect
		# Playful hover offset slightly above fingertip when resting
		hy += 0.03
		w_hand = _smoothstep(0.2, 0.85, morph)
		tx = face_tx + (hx - face_tx) * w_hand
		ty = face_ty + (hy - face_ty) * w_hand

	# Playful feline spring-damper physics
	cx = float(st['cat_x'])
	cy = float(st['cat_y'])
	vx = float(st['cat_vx'])
	vy = float(st['cat_vy'])

	k = 28.0 * chase_speed
	damp = 6.2 * math.sqrt(chase_speed)
	ax = (tx - cx) * k - vx * damp
	ay = (ty - cy) * k - vy * damp
	vx += ax * dt
	vy += ay * dt
	cx += vx * dt
	cy += vy * dt

	tilt = max(-0.42, min(0.42, -vx * 0.55))
	target_scale = max(0.16, min(0.36, head_scale * 0.78)) if face_det > 0.5 else 0.24
	cat_scale = float(st['cat_scale']) + (target_scale - float(st['cat_scale'])) * min(1.0, dt * 4.0)

	st['cat_x'] = cx
	st['cat_y'] = cy
	st['cat_vx'] = vx
	st['cat_vy'] = vy
	st['cat_tilt'] = tilt
	st['cat_scale'] = cat_scale

	# Live feline expressions from ARKit blendshapes
	blink_l = _get_chan(bs, 'eyeBlinkLeft', 0.0)
	blink_r = _get_chan(bs, 'eyeBlinkRight', 0.0)
	cat_blink = max(0.0, min(1.0, 0.5 * (blink_l + blink_r)))
	cat_jaw = max(0.0, min(1.0, _get_chan(bs, 'jawOpen', 0.0)))
	brow = _get_chan(bs, 'browInnerUp', 0.0)
	cat_ear_perk = max(0.0, min(1.0, brow + max(l_spd, r_spd) * 0.35))
	visible = 1.0 if (face_det > 0.5 or hands_det > 0.5 or morph > 0.02) else 0.0

	state_op.clear()
	state_op.numSamples = 1
	for cname, val in (
		('morph', morph),
		('cat_x', cx),
		('cat_y', cy),
		('cat_vx', vx),
		('cat_vy', vy),
		('cat_tilt', tilt),
		('cat_scale', cat_scale),
		('cat_blink', cat_blink),
		('cat_jaw', cat_jaw),
		('cat_ear_perk', cat_ear_perk),
		('visible', visible),
	):
		ch = state_op.appendChan(cname)
		ch[0] = float(val)
	return
