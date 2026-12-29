uniform float uDepthScale;
uniform float uMirrorX;

void main() {
	const uint id = TDIndex();
	if (id >= TDNumElements())
		return;

	ivec2 sz = textureSize(sLM, 0);
	if (sz.x <= 0 || sz.y <= 0 || int(id) >= sz.x)
		return;

	vec4 lm = texelFetch(sLM, ivec2(int(id), 0), 0);
	vec3 pos = lm.xyz;
	if (pos.x > -1.0) {
		if (uMirrorX > 0.5) {
			pos.x = 1.0 - pos.x;
		}
		pos.z *= uDepthScale;
	}
	P[id] = pos;
}
