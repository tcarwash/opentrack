"""Optional personalized anatomical overlay with a separate frozen calibration phase."""
import numpy as np
from kinematic_fit import calibrate,fit

class AnatomySession:
    def __init__(self,frames=30):
        if type(frames) is not int or not 8<=frames<=300:
            raise ValueError('calibration frames must be 8–300')
        self.frames=frames;self.samples=[];self.priors=None
    def update(self,estimates):
        if self.priors is None:
            # Do not learn from weak predictions or a missing subject.
            if sum(e is not None and e.kind=='triangulated' and len(e.camera_ids)>=3
                   for e in estimates.values())>=6:
                self.samples.append(dict(estimates))
            if len(self.samples)>=self.frames:
                self.priors=calibrate(self.samples)
                self.samples.clear()
            return {},self.status()
        if not self.priors:return {},self.status()
        fitted=fit(estimates,self.priors)
        supported={n for edge in self.priors if all(estimates.get(k) is not None for k in edge) for n in edge}
        return {n:{'p':v.position_m.tolist(),'kind':'constrained','original_kind':v.original_kind}
                for n,v in fitted.items() if n in supported},self.status()
    def status(self):
        return {'state':'calibrating' if self.priors is None else 'ready' if self.priors else 'insufficient',
                'collected':len(self.samples) if self.priors is None else self.frames,
                'required':self.frames,'segments':len(self.priors or {})}
