"""Presentation-only sample-and-hold. Never consumed by tracking or input."""
from dataclasses import dataclass

@dataclass
class DisplaySample:
    value: object
    stamp: float
    missing: bool = False

class DisplayHold:
    def __init__(self,hold=1.5,fresh=.5):
        self.hold=hold;self.fresh=fresh;self.sample=None
    def update(self,value,stamp,now,valid=True):
        if valid and 0<=now-stamp<=self.fresh:
            self.sample=DisplaySample(value,stamp)
        elif self.sample is not None:
            self.sample.missing=True
    def get(self,now):
        s=self.sample
        if s is None:return None,'WAITING',None
        age=max(0.,now-s.stamp)
        if age>self.hold:
            self.sample=None
            return None,'LOST',age
        return s.value,('HELD' if s.missing or age>self.fresh else 'FRESH'),age
