"""Spatial continuity of a selected image region, not person identification."""
import numpy as np

def center(box):
    b=np.asarray(box,float)
    return b[:2]+b[2:]/2

def area(box):
    return float(box[2]*box[3])

class HeadSelection:
    def __init__(self,*,hold_s=.6):
        if not np.isfinite(hold_s) or hold_s<=0:raise ValueError('invalid hold')
        self.hold_s=hold_s;self.box=None;self.seen=None;self.last=None
        self.state='searching';self.generation=0
    def choose(self,boxes,t,width,height,*,target=None):
        if not np.isfinite(t) or (self.last is not None and t<self.last):raise ValueError('invalid time')
        self.last=t
        if self.seen is not None and t-self.seen>self.hold_s:self.box=None;self.seen=None
        chosen=None
        if target is not None:
            x,y=target
            hits=[i for i,b in enumerate(boxes) if b[0]<=x<b[0]+b[2] and b[1]<=y<b[1]+b[3]]
            if len(hits)!=1:
                self.state='click_ambiguous_or_missed';return None
            chosen=hits[0];self.state='acquired'
        elif self.box is not None:
            old=self.box;size=max(old[2],old[3])
            options=[]
            for i,b in enumerate(boxes):
                distance=np.linalg.norm(center(b)-center(old))/size
                scale=area(b)/area(old)
                if distance<=.65 and .45<=scale<=2.2:
                    options.append((distance+.3*abs(np.log(scale)),i))
            options.sort()
            if options and (len(options)==1 or options[1][0]-options[0][0]>.18):
                chosen=options[0][1]
            self.state='locked' if chosen is not None else 'occluded_or_ambiguous'
        elif boxes:
            # At startup favor a clearly more central region; abstain on ties.
            mid=np.array([width/2,height/2])
            scores=sorted((float(np.linalg.norm((center(b)-mid)/[width,height])),i) for i,b in enumerate(boxes))
            if len(scores)==1 or scores[1][0]-scores[0][0]>.06:chosen=scores[0][1]
            self.state='acquired' if chosen is not None else 'ambiguous_start'
        else:self.state='searching'
        if chosen is not None:
            if self.state=='acquired':self.generation+=1
            self.box=np.asarray(boxes[chosen],float).copy();self.seen=t
        return chosen
