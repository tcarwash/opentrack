"""Bounded, local image-coordinate target requests; no identity recognition."""
from threading import Lock
import math

class TargetMailbox:
    def __init__(self):
        self.lock=Lock();self.pending=None
    def put(self,sequence,x,y):
        if type(sequence) is not int or sequence<0 or not all(type(v) in (int,float) and math.isfinite(v) and 0<=v<1 for v in (x,y)):
            raise ValueError('invalid target request')
        with self.lock:self.pending=(sequence,float(x),float(y))
    def take(self,current_sequence,max_age_frames=5):
        with self.lock:
            r=self.pending;self.pending=None
        if r is None or not 0<=current_sequence-r[0]<=max_age_frames:return None
        return r
