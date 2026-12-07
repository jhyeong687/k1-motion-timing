"""Executable checks for causal branching, detectors and the new scene split."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiment'))
from adaptive_control import TimingRunner, alarm_tick, triggers
from adaptive_study import config, OUT
from run import CFG, DEFAULT_ASSETS, phase_ticks
from sim import Runner, Variant


def phase_split():
    c=config()
    train=set(c['train']['ticks'])
    validation=set(c['validate']['ticks'])
    confirm=set(c['confirm']['ticks'])
    assert not any([train & validation, train & confirm, validation & confirm,
                    confirm & set(phase_ticks('confirmation_anchors_s'))])
    for low,high in [(52,61),(104,118),(169,183),(212,223)]:
        assert len(confirm & set(range(low,high+1)))==4
        assert not set(range(low,high+1)) & (train | validation)
    for low,high in [(41,45),(78,81),(145,149),(188,192)]:
        assert not set(range(low,high+1)) & train
    assert set(c['robustness']['ticks']) <= confirm


def main():
    phase_split()
    sample=TimingRunner(CFG,'dance2',DEFAULT_ASSETS,Variant(),1.,0.,0.)
    nominal=sample.nominal()
    tick=90
    original=Runner(CFG,'dance2',DEFAULT_ASSETS,Variant(),1.,0.,0.)
    branch,_=original.checkpoints([tick])
    expected,trace=original.trial(branch[tick],tick,560,90,0,trace=True)
    actual,_,_,base,start=sample.rollout(nominal,tick,560,90,trace=True)
    assert start==tick and expected==actual
    for base_frame,old_frame in zip(base,trace):
        np.testing.assert_array_equal(base_frame[8],old_frame[8])
        np.testing.assert_array_equal(base_frame[9],old_frame[9])
    scheduled=tick+4
    values,_,features,adapted,_=sample.rollout(nominal,tick,560,90,decision=scheduled,offset=-40,trace=True)
    assert features and features['phase']==sample.phase[scheduled].tolist()
    for a,b in zip(adapted[:6],base[:6]):
        np.testing.assert_array_equal(a[8],b[8])
    assert any(not np.array_equal(a[8],b[8]) for a,b in zip(adapted[6:],base[6:]))
    if values['first_rejoin_s'] is not None:
        assert values['first_rejoin_s']>=.56
    detector=json.loads((OUT/'detector.json').read_text())['detector']
    actual,detected,measured,probe,start=sample.rollout(nominal,tick,560,90,detector=detector,trace=True)
    assert detected is not None
    outcome,_,other,live,_=sample.rollout(nominal,tick,560,90,decision=detected,offset=40,trace=True)
    assert measured==other
    for a,b in zip(probe[:detected-start+2],live[:detected-start+2]):
        np.testing.assert_array_equal(a[8],b[8])
    # The first trigger agrees online and in the nominal no-push cache.
    online=[t for t in range(len(nominal.groups)-1)
            if triggers(nominal.groups[max(0,t-5):t+1],t,detector)]
    assert (online[0] if online else None)==alarm_tick(nominal.groups[:-1],detector)
    print('Phase splits, legacy parity, exact sensor/prefix equality and alarm clocks passed.')
if __name__=='__main__':
    main()
