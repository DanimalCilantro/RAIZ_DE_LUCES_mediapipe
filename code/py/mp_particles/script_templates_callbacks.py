import json
from pathlib import Path


def onSetupParameters(scriptOp):
	return


def onPulse(par):
	return


def onCook(scriptOp):
	scriptOp.clear()
	if 'cat' in scriptOp.name:
		path = Path(project.folder) / 'RAÍZ DE LUCES/mediapipe_tracker/mp_cat_template.json'
		data = json.loads(path.read_text(encoding='utf-8'))
		pts = data['points']
		scriptOp.numSamples = len(pts)
		for ci, cname in enumerate(('cx', 'cy', 'cz', 'region')):
			ch = scriptOp.appendChan(cname)
			ch.vals = [float(p[ci]) for p in pts]
	else:
		path = Path(project.folder) / 'RAÍZ DE LUCES/mediapipe_tracker/mp_face_topology.json'
		data = json.loads(path.read_text(encoding='utf-8'))
		edges = data['contour_edges']
		scriptOp.numSamples = len(edges)
		ch_a = scriptOp.appendChan('a')
		ch_b = scriptOp.appendChan('b')
		ch_a.vals = [float(e[0]) for e in edges]
		ch_b.vals = [float(e[1]) for e in edges]


def onGetCookLevel(scriptOp):
	return CookLevel.AUTOMATIC
