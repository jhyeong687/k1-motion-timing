"""Check branch replay and published window definitions on the Dance1 discovery case."""
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiment"))

from run import CFG, DEFAULT_ASSETS, phase_ticks
from sim import Runner, Variant, clock_shape

assert len(phase_ticks("development_anchors_s"))==40
assert len(phase_ticks("confirmation_anchors_s"))==24
for v in (-.04,.04):
    for t in np.linspace(0,.48,100):
        g,gdot=clock_shape(t,.16,.16)
        assert 0<=g<=1 and .60<1+v*gdot<1.40
    assert clock_shape(0,.16,.16)==clock_shape(.48,.16,.16)==(0.,0.)

exp=Runner(CFG,"dance1",DEFAULT_ASSETS,Variant(),1.,0.,0.)
snaps,mu=exp.checkpoints([66,68])
assert mu==1.0 and set(snaps)=={66,68}
heading,last,pending,previous=exp.reset()
world=math.radians(90.)
pulse=560.*np.array([math.cos(world),math.sin(world)])
qpos=[]
qvel=[]
for tick in range(len(exp.sim.ref_q)):
    if tick>=66:
        qpos.append(exp.sim.data.qpos.copy())
        qvel.append(exp.sim.data.qvel.copy())
    if tick<len(exp.sim.ref_q)-1:
        last,pending,previous=exp.step(tick,heading,last,pending,previous,0.,0.,
                                      pulse if 66<=tick<71 else (0.,0.))
_, trace=exp.trial(snaps[66],66,560.,90.,0,trace=True)
np.testing.assert_allclose([line[8] for line in trace],qpos,rtol=0,atol=1e-10)
np.testing.assert_allclose([line[9] for line in trace],qvel,rtol=0,atol=1e-10)
a,_=exp.trial(snaps[66],66,560.,90.,0)
b,_=exp.trial(snaps[66],66,560.,90.,-40)
c,_=exp.trial(snaps[68],68,560.,90.,-40)
assert a["acute_fall"] and not a["terminal_rejoin"]
assert not b["full_fall"] and b["terminal_rejoin"] and b["first_rejoin_s"]>=.68
assert c["late_fall"] and not c["acute_fall"] and not c["terminal_rejoin"]
print("Checkpoint equivalence verified on all position/velocity samples; acute/late/rejoin fixtures pass.")
