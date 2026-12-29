uniform vec4 uSim;         // x=dt, y=time, z=life, w=rise
uniform vec4 uField;       // x=curl, y=drag, z=handForce, w=baseSize
uniform vec4 uLeftHand;    // x=cx, y=cy_aspect, z=openness, w=detected
uniform vec4 uLeftVel;     // x=vx, y=vy_aspect, z=pinch, w=speed
uniform vec4 uRightHand;   // x=cx, y=cy_aspect, z=openness, w=detected
uniform vec4 uRightVel;    // x=vx, y=vy_aspect, z=pinch, w=speed
uniform vec4 uColorFace;   // rgb=faceColor, w=mirrorX
uniform vec4 uColorHand;   // rgb=handColor, w=emitScale
uniform vec4 uColorAccent; // rgb=accentColor, w=aspect
uniform vec4 uCatPose;     // x=cat_x, y=cat_y, z=cat_tilt, w=cat_scale
uniform vec4 uCatState;    // x=morph, y=cat_blink, z=cat_jaw, w=cat_ear_perk
uniform vec4 uCatVel;      // x=cat_vx, y=cat_vy, z=faceRead, w=visible
uniform vec4 uCatColor;    // rgb=catEyeColor, w=unused

float hash11(float p) {
	p = fract(p * 0.1031);
	p *= p + 33.33;
	p *= p + p;
	return fract(p);
}

vec3 hash31(float p) {
	vec3 p3 = fract(vec3(p) * vec3(0.1031, 0.1030, 0.0973));
	p3 += dot(p3, p3.yzx + 33.33);
	return fract((p3.xxy + p3.yzz) * p3.zyx);
}

vec3 curlField(vec3 p, float t) {
	vec3 q = p * 6.5 + vec3(t * 0.45, -t * 0.35, t * 0.25);
	float sx = sin(q.y + cos(q.z * 1.13 + t * 0.3));
	float sy = sin(q.z + cos(q.x * 1.07 - t * 0.27));
	float sz = sin(q.x + cos(q.y * 1.19 + t * 0.21));
	return vec3(sy - sz, sz - sx, sx - sy);
}

vec3 applyHandForce(vec3 pos, vec4 hPos, vec4 hVel, float mirrorX, float strength) {
	if (hPos.w < 0.5 || strength <= 0.0)
		return vec3(0.0);
	float hx = (mirrorX > 0.5) ? (1.0 - hPos.x) : hPos.x;
	vec2 d = pos.xy - vec2(hx, hPos.y);
	float r2 = dot(d, d);
	float w = exp(-r2 / 0.035);
	if (w < 0.005)
		return vec3(0.0);

	float hvx = (mirrorX > 0.5) ? -hVel.x : hVel.x;
	vec2 hv = vec2(hvx, hVel.y);
	vec2 f = hv * 0.55;
	vec2 tang = vec2(-d.y, d.x);
	f += tang * 0.55;
	float dist = sqrt(max(r2, 1e-6));
	vec2 dir = d / dist;
	if (hVel.z > 0.45) {
		f -= dir * hVel.z * 0.65;
	} else if (hPos.z > 0.45) {
		f += dir * hPos.z * 0.35;
	}
	return vec3(f * w * strength, 0.0);
}

vec3 evalCatPoint(int idx, out int region) {
	ivec2 cSz = textureSize(sCat, 0);
	if (cSz.x <= 0) {
		region = 0;
		return vec3(-10.0, -10.0, 0.0);
	}
	vec4 cp = texelFetch(sCat, ivec2(idx % cSz.x, 0), 0);
	vec3 lp = cp.xyz;
	region = int(cp.w + 0.5);

	float blink = uCatState.y;
	float jaw = uCatState.z;
	float earPerk = uCatState.w;

	if (region == 1) {
		// Perking ears
		float earLift = smoothstep(0.22, 0.70, lp.y);
		lp.y += earPerk * 0.075 * earLift;
	} else if (region == 2) {
		// Live blink on almond cat eyes
		lp.y = 0.065 + (lp.y - 0.065) * (1.0 - 0.85 * blink);
	} else if (region == 3 && lp.y < -0.115) {
		// Expressive jaw opening
		lp.y -= jaw * 0.065;
	} else if (region == 4) {
		// Whiskers sweep slightly behind chase velocity
		float tip = smoothstep(0.16, 0.65, abs(lp.x));
		lp.xy -= uCatVel.xy * (0.08 * tip);
	}

	float tilt = uCatPose.z;
	if (uColorFace.w > 0.5)
		tilt = -tilt;
	float ct = cos(tilt);
	float st = sin(tilt);
	vec2 rot = vec2(lp.x * ct - lp.y * st, lp.x * st + lp.y * ct);

	float cx = (uColorFace.w > 0.5) ? (1.0 - uCatPose.x) : uCatPose.x;
	float s = uCatPose.w;
	return vec3(cx + rot.x * s, uCatPose.y + rot.y * s, lp.z * s);
}

void main() {
	const uint id = TDIndex();
	if (id >= TDNumElements())
		return;

	float dt = clamp(uSim.x, 0.001, 0.05);
	float t = uSim.y;
	float lifeBase = max(0.25, uSim.z);
	float mirrorX = uColorFace.w;
	float emitScale = max(0.1, uColorHand.w);
	float morph = clamp(uCatState.x, 0.0, 1.0);
	float faceRead = clamp(uCatVel.z, 0.0, 1.0);
	bool visible = (uCatVel.w > 0.5);

	vec3 pos = P[id];
	vec4 v = vel[id];

	// 60% sculptural anchored portrait / cat particles
	bool isAnchored = (id % 10u) < 6u;
	if (isAnchored) {
		if (!visible) {
			P[id] = vec3(-10.0, -10.0, 0.0);
			vel[id] = vec4(0.0);
			Color[id] = vec4(0.0);
			PointScale[id] = 0.0;
			return;
		}

		// Human contour target
		ivec2 fSz = textureSize(sFace, 0);
		ivec2 eSz = textureSize(sFaceEdges, 0);
		vec3 humanPos = vec3(-10.0, -10.0, 0.0);
		bool humanValid = false;
		if (fSz.x > 0 && eSz.x > 0) {
			int eIdx = int(id) % eSz.x;
			vec4 edge = texelFetch(sFaceEdges, ivec2(eIdx, 0), 0);
			int ia = clamp(int(edge.x + 0.5), 0, fSz.x - 1);
			int ib = clamp(int(edge.y + 0.5), 0, fSz.x - 1);
			vec4 pa = texelFetch(sFace, ivec2(ia, 0), 0);
			vec4 pb = texelFetch(sFace, ivec2(ib, 0), 0);
			if (pa.x > -1.0 && pb.x > -1.0) {
				float et = hash11(float(id) * 2.137);
				vec3 lp = mix(pa.xyz, pb.xyz, et);
				if (mirrorX > 0.5)
					lp.x = 1.0 - lp.x;
				humanPos = lp;
				humanValid = true;
			}
		}

		// Cat silhouette target
		int catRegion = 0;
		vec3 catPos = evalCatPoint(int(id), catRegion);

		// Choose target blending cleanly between human & cat
		float mSmooth = smoothstep(0.0, 1.0, morph);
		vec3 target = catPos;
		if (humanValid) {
			target = mix(humanPos, catPos, mSmooth);
		}

		// Swirling vortex burst mid-morph
		float midSwirl = sin(mSmooth * 3.14159265);
		if (midSwirl > 0.01) {
			float ang = float(id) * 0.19 + t * 5.5;
			float rad = (0.04 + 0.11 * hash11(float(id) * 0.91)) * midSwirl;
			target.xy += vec2(cos(ang), sin(ang)) * rad;
		}

		// Gentle living shimmer
		float shimmerAmp = mix(0.0028, 0.0012, faceRead);
		vec3 shim = (hash31(float(id) * 0.53 + floor(t * 24.0) * 0.37) - 0.5) * shimmerAmp;
		target += shim;

		// Snap if freshly acquired from parked state, otherwise agile spring pull
		if (pos.x < -1.0) {
			pos = target;
			v = vec4(0.0, 0.0, 0.0, 1.0);
		} else {
			float kPull = clamp(dt * (12.0 + 12.0 * faceRead), 0.12, 0.72);
			pos = mix(pos, target, kPull);
			v.w = 1.0;
		}

		// Feature-aware neon coloring
		vec3 humanCol = mix(uColorFace.rgb, vec3(0.85, 1.0, 1.0), 0.35 * faceRead);
		vec3 catCol = mix(uColorFace.rgb, uColorAccent.rgb, 0.35);
		if (catRegion == 1) {
			catCol = mix(uColorAccent.rgb, uColorHand.rgb, 0.45);
		} else if (catRegion == 2) {
			catCol = uCatColor.rgb; // bright golden-amber almond cat eyes
		} else if (catRegion == 3) {
			catCol = uColorHand.rgb; // glowing pink cat nose & mouth
		} else if (catRegion == 4) {
			catCol = mix(vec3(1.0), uColorHand.rgb, 0.35); // electric neon whiskers
		}

		vec3 col = mix(humanCol, catCol, mSmooth);
		float regionBoost = (catRegion == 2 || catRegion == 3) ? 1.25 : (catRegion == 4 ? 1.15 : 1.0);
		float szBoost = mix(1.0, regionBoost, mSmooth);

		P[id] = pos;
		vel[id] = v;
		Color[id] = vec4(col * szBoost, 0.95);
		PointScale[id] = uField.w * mix(0.62, 0.78, mSmooth) * szBoost;
		return;
	}

	// 40% ambient drifting canopy pollen + cat stardust + hand trails
	bool isHandParticle = (id % 10u) >= 8u; // 20% fingertips, 20% face/cat pollen

	if (v.w <= 0.0) {
		float phase = fract(hash11(float(id) * 1.37) + t * 0.34);
		float gate = clamp(0.11 * emitScale, 0.02, 0.5);
		if (phase < gate) {
			vec3 rnd = hash31(float(id) * 0.73 + t * 17.13);
			if (!isHandParticle) {
				if (morph > 0.45) {
					// Stardust trailing behind the chasing cat
					int dummyR = 0;
					vec3 cp = evalCatPoint(int(rnd.x * 512.0), dummyR);
					if (cp.x > -1.0) {
						pos = cp + (rnd - 0.5) * 0.02;
						v.xyz = (rnd - 0.5) * 0.06 - vec3(uCatVel.xy * 0.25, 0.0) + vec3(0.0, uSim.w * 0.4, 0.0);
						v.w = 1.0;
					}
				} else {
					ivec2 fSz = textureSize(sFace, 0);
					if (fSz.x > 0) {
						int idx = int(rnd.x * float(fSz.x)) % fSz.x;
						vec4 lm = texelFetch(sFace, ivec2(idx, 0), 0);
						if (lm.x > -1.0) {
							float px = (mirrorX > 0.5) ? (1.0 - lm.x) : lm.x;
							pos = vec3(px, lm.y, lm.z) + (rnd - 0.5) * vec3(0.015, 0.015, 0.02);
							v.xyz = (rnd - 0.5) * vec3(0.05, 0.04, 0.03) + vec3(0.0, uSim.w * 0.55, 0.0);
							v.w = 1.0;
						}
					}
				}
			} else {
				ivec2 hSz = textureSize(sHands, 0);
				if (hSz.x >= 42) {
					bool lDet = (uLeftHand.w > 0.5);
					bool rDet = (uRightHand.w > 0.5);
					int slot = -1;
					if (lDet && rDet) {
						slot = (rnd.z < 0.5) ? 0 : 1;
					} else if (lDet) {
						slot = 0;
					} else if (rDet) {
						slot = 1;
					}
					if (slot >= 0) {
						int localIdx = (rnd.x < 0.65) ? (4 + (int(rnd.y * 5.0) % 5) * 4) : (int(rnd.y * 21.0) % 21);
						vec4 hp = texelFetch(sHands, ivec2(slot * 21 + localIdx, 0), 0);
						if (hp.x > -1.0 && hp.w > 0.5) {
							float px = (mirrorX > 0.5) ? (1.0 - hp.x) : hp.x;
							vec4 hv = (slot == 0) ? uLeftVel : uRightVel;
							float hvx = (mirrorX > 0.5) ? -hv.x : hv.x;
							pos = vec3(px, hp.y, hp.z) + (rnd - 0.5) * vec3(0.015, 0.015, 0.02);
							v.xyz = vec3(hvx * 0.35, hv.y * 0.35, 0.0) + (rnd - 0.5) * 0.07;
							v.w = 1.0;
						}
					}
				}
			}
		}
		if (v.w <= 0.0) {
			P[id] = vec3(-10.0, -10.0, 0.0);
			vel[id] = vec4(0.0);
			Color[id] = vec4(0.0);
			PointScale[id] = 0.0;
			return;
		}
	} else {
		vec3 acc = curlField(pos, t) * uField.x;
		acc.y += uSim.w;
		acc += applyHandForce(pos, uLeftHand, uLeftVel, mirrorX, uField.z);
		acc += applyHandForce(pos, uRightHand, uRightVel, mirrorX, uField.z);

		v.xyz += acc * dt;
		v.xyz *= exp(-max(0.05, uField.y) * dt);
		pos += v.xyz * dt;

		float lifeJitter = 0.6 + 0.75 * hash11(float(id) * 3.17);
		v.w -= dt / (lifeBase * lifeJitter);
	}

	float lifeNorm = clamp(v.w, 0.0, 1.0);
	float fade = sin(lifeNorm * 3.14159265);
	float age = 1.0 - lifeNorm;

	vec3 col;
	if (!isHandParticle) {
		vec3 baseC = mix(uColorFace.rgb, uCatColor.rgb, morph * 0.5);
		col = mix(baseC, uColorAccent.rgb, smoothstep(0.2, 0.9, age));
	} else {
		float speedGlow = clamp((uLeftVel.w + uRightVel.w) * 0.4, 0.0, 1.0);
		col = mix(uColorHand.rgb, uCatColor.rgb, clamp(age * 0.55 + speedGlow * 0.45, 0.0, 1.0));
	}

	P[id] = pos;
	vel[id] = v;
	Color[id] = vec4(col, fade * 0.85);
	PointScale[id] = uField.w * (0.45 + 0.95 * fade);
}
