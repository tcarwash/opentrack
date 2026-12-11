"""Frame-local multi-person association with conservative ambiguity rejection.

Not persistent identity tracking. A candidate must have a unique reciprocal
match in each included view. Ambiguous views are omitted, not guessed.
"""
from itertools import combinations
from association import compatible,select_views
from spatial import JointObservation,reconstruct_skeleton

def associate_people(cal,views,anchor):
    if anchor not in views:return []
    if len(views)>8 or any(len(v)>4 for v in views.values()):
        raise ValueError('bounded to eight cameras and four people per camera')
    groups=[]
    for ai,a in enumerate(views[anchor]):
        candidates={anchor:a}
        for cid,people in views.items():
            if cid==anchor:continue
            matches=[j for j,b in enumerate(people) if compatible(cal.by_id[anchor],a,cal.by_id[cid],b)]
            if len(matches)!=1:continue
            j=matches[0];b=people[j]
            reciprocal=[k for k,p in enumerate(views[anchor]) if compatible(cal.by_id[anchor],p,cal.by_id[cid],b)]
            if reciprocal==[ai]:candidates[cid]=b
        selected=select_views(cal,candidates,anchor)
        if selected:groups.append((ai,selected))
    return groups

def reconstruct_people(cal,views,anchor,times,uncertainties,*,max_skew=.012):
    if anchor not in views:return []
    eligible={cid:v for cid,v in views.items() if cid==anchor or
        abs(times[cid]-times[anchor])+uncertainties[cid]+uncertainties[anchor]<=max_skew}
    result=[]
    for ai,group in associate_people(cal,eligible,anchor):
        # Enforce full pairwise timing budget, not merely anchor proximity.
        if any(abs(times[a]-times[b])+uncertainties[a]+uncertainties[b]>max_skew
               for a,b in combinations(group,2)):continue
        joints={}
        for cid,points in group.items():
            c=cal.by_id[cid];names=list(points)
            if not names:continue
            pixels=c.undistort([points[n].pixel for n in names])
            for n,p in zip(names,pixels):
                joints.setdefault(n,[]).append(JointObservation(c.camera,tuple(p),times[cid],points[n].confidence))
        estimates=reconstruct_skeleton(joints,max_skew_s=max_skew,depth_blend=0.)
        if sum(e is not None for e in estimates.values())>=5:
            result.append((ai,tuple(group),estimates))
    return result
