def _reset_sim():
	fb = parent.MPParticles.op('geo_particles/feedback_sim')
	if fb is not None:
		fb.par.initializepulse.pulse()
		fb.par.startpulse.pulse()


def onValueChange(par, prev):
	if par.name == 'Numparticles':
		_reset_sim()
	return


def onPulse(par):
	if par.name == 'Reset':
		_reset_sim()
	return
