"""Relative optical arrival timing from unique, slowly changing marker IDs.

No absolute exposure clock is inferred. Intervals include sampling and
capture delay; browser timer values are never used as reference times.
"""
import math
import numpy as np

STATES=72
def brackets(samples,*,max_gap=.40):
    """(arrival time, optical ID) -> edge ID: (last old, first new).
    Reject skipped IDs, reverse sequences, ambiguous or overly wide edges.
    IDs are unique within one run; no wraparound or matching by count.
    """
    out={};last=None;previous_time=-math.inf
    for t,k in samples:
        if not math.isfinite(t) or t<=previous_time:raise ValueError('non-monotonic samples')
        previous_time=t
        if k is None:continue
        if type(k) is not int or not 0<=k<STATES:raise ValueError('invalid marker ID')
        if last is not None:
            if k<last[1]:raise ValueError('marker sequence reversed; use one run only')
            if k==last[1]+1 and t-last[0]<=max_gap:out[k]=(last[0],t)
        last=(t,k)
    return out

def _consensus(lo,hi):
    # Closed interval overlap. Choose the narrowest connected region with
    # maximum support; retain ambiguity rather than claim false precision.
    endpoints=np.unique(np.r_[lo,hi])
    support=np.array([np.count_nonzero((lo<=x)&(x<=hi)) for x in endpoints])
    best=int(support.max());winners=endpoints[support==best]
    return float(winners[0]),float(winners[-1]),best/len(lo)

def analyze(front,side):
    a,b=brackets(front),brackets(side)
    ids=sorted(a.keys()&b.keys())
    result={'version':1,'kind':'relative_optical_host_arrival','front_edges':len(a),'side_edges':len(b),
            'common_edges':len(ids),'accepted':False,'exposure_sync_verified':False,
            'interpretation':'side arrival minus front arrival; not exposure timestamps'}
    if len(ids)<16:
        result['reason']='need at least 16 matched transitions';return result
    intervals=np.array([(b[k][0]-a[k][1],b[k][1]-a[k][0]) for k in ids])
    train=np.array([i%4!=0 for i in range(len(ids))]);test=~train
    lo,hi,support=_consensus(*intervals[train].T)
    estimate=(lo+hi)/2
    residual=np.maximum(intervals[:,0]-estimate,estimate-intervals[:,1]).clip(0)
    held_coverage=float(np.mean(residual[test]<=.020))
    half=len(ids)//2
    first=_consensus(*intervals[:half].T);second=_consensus(*intervals[half:].T)
    drift_gap=max(0.,second[0]-first[1],first[0]-second[1])
    result.update({'estimate_ms':estimate*1000,'consensus_interval_ms':[lo*1000,hi*1000],
                   'training_support':support,'holdout_edges':int(sum(test)),
                   'holdout_support_with_20ms_slack':held_coverage,
                   'median_edge_bracket_width_ms':float(np.median(intervals[:,1]-intervals[:,0])*1000),
                   'holdout_p90_outside_interval_ms':float(np.quantile(residual[test],.90)*1000),
                   'half_run_interval_gap_ms':drift_gap*1000,
                   'front_frame_period_ms':_period(front),'side_frame_period_ms':_period(side),
                   'matched_ids':ids})
    # Only a descriptive constant-lag estimate; never a runtime correction.
    result['accepted']=bool(support>=.80 and held_coverage>=.80 and hi-lo<=.060 and drift_gap<=.020)
    result['reason']='repeatable arrival-lag candidate' if result['accepted'] else 'insufficiently repeatable or bounded arrival lag'
    return result

def _period(samples):
    return float(np.median(np.diff([t for t,_ in samples]))*1000) if len(samples)>1 else None
