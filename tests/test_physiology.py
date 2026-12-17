import numpy as np
import pytest
from synapses.physiology import members, spikes, rate, report
from synapses.clock_check import compare


def test_clock_check_does_not_assume_onset_or_break_ties():
    rows=np.zeros((12,100))
    rows[:,[41,60,61,81]]=10
    result=compare(rows)
    assert result["peak_bins_ms"]==[[4100],[6000,6100],[8100]]
    assert result["means"]["4000_2000"]==[5,10,5]
    assert result["means"]["5000_2000"]==[0,0,0]
    assert result["means"]["4000_1800"]==[5,0,0]


def test_matlab_indices_and_sensor_sign():
    a=dict(t=np.arange(6)*.001,imagingRate=1000,DetectedSpikes=np.array([2,5]),
           HighpassedTrace=np.array([0,-2,1,0,-1,0]))
    assert spikes(a,6,-1)==[1,4]
    with pytest.raises(AssertionError):
        spikes(a,6,1)
    with pytest.raises(AssertionError):
        spikes(dict(a,DetectedSpikes=np.array([1.5])),6,-1)


def test_boundary_counts_and_within_fly_subtraction():
    assert rate(np.array([4999,5000,5199,5200]),5000,5200)==10
    trials={}
    for name,cell,cohort,fly,trial,duration in members():
        times=[10,29,49,300]
        if cohort=="CS+" and trial=="5min" and cell=="MBON12":
            times=[10,29]
        trials[name]=dict(spikes_ms=times)
    s=report(trials)
    assert s["records"]==474
    assert s["rest"]["PPL103"][0]==[.8,.25]
    assert s["cue"]["PPL103"][0]["contrast"]==[0]*4
    assert s["cue"]["MBON12"][0]["contrast"]==[0,0,.4,0]
    assert s["stimulus"]["sucrose"][0]==[.8,0,0,0]
    trials.pop(name)
    with pytest.raises(AssertionError):
        report(trials)
