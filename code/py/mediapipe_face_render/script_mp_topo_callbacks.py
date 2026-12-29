import json
from pathlib import Path


def onSetupParameters(scriptOp):
	return


def onPulse(par):
	return


def onCook(scriptOp):
	scriptOp.clear()
	comp = parent.MPFaceRender
	rel = str(comp.par.Topofile.eval()).strip()
	if not rel:
		return
	path = Path(rel)
	if not path.is_absolute():
		path = Path(project.folder) / path
	if not path.exists():
		raise FileNotFoundError(f'MediaPipe topology JSON not found: {path}')

	data = json.loads(path.read_text(encoding='utf-8'))
	n_pts = int(data.get('num_landmarks', 478))

	pts = []
	for _ in range(n_pts):
		pt = scriptOp.appendPoint()
		pt.x = 0.5
		pt.y = 0.5
		pt.z = 0.0
		pts.append(pt)

	if 'mesh' in scriptOp.name:
		for a, b, c in data.get('triangles', []):
			if 0 <= a < n_pts and 0 <= b < n_pts and 0 <= c < n_pts:
				poly = scriptOp.appendPoly(3, closed=True, addPoints=False)
				poly[0].point = pts[a]
				poly[1].point = pts[b]
				poly[2].point = pts[c]
	else:
		for a, b in data.get('contour_edges', []):
			if 0 <= a < n_pts and 0 <= b < n_pts:
				poly = scriptOp.appendPoly(2, closed=False, addPoints=False)
				poly[0].point = pts[a]
				poly[1].point = pts[b]


def onGetCookLevel(scriptOp):
	return CookLevel.AUTOMATIC
