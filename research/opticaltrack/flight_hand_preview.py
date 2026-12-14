"""Draw checked, frame-aligned multi-hand landmarks; delayed detections inset."""
import cv2
import numpy as np
from hand_live import EDGES
COLORS=((80,230,100),(255,175,65),(225,100,230),(65,200,255))

def _draw(image,hand,scale=1.,offset=(0,0),label=True):
    h,w=image.shape[:2]
    points={}
    for key,value in hand.get('points',{}).items():
        try:
            p=np.asarray(value,float)*scale+offset
            if p.shape==(2,) and np.isfinite(p).all() and 0<=p[0]<w and 0<=p[1]<h:
                points[int(key)]=tuple(p.round().astype(int))
        except (ValueError,TypeError):continue
    ident=int(hand.get('hand_id',0))
    color=COLORS[(ident-1)%len(COLORS)]
    for a,b in EDGES:
        if a in points and b in points:cv2.line(image,points[a],points[b],color,2,cv2.LINE_AA)
    for i,p in points.items():cv2.circle(image,p,3 if i in (4,8,12,16,20) else 2,color,-1,cv2.LINE_AA)
    if label and 0 in points:
        cv2.putText(image,f'Hand {ident} ({len(points)}/21)',points[0],cv2.FONT_HERSHEY_SIMPLEX,.45,color,1,cv2.LINE_AA)
    return len(points)

def draw_hands(image,preview):
    current=preview.get('current',[])
    delayed=preview.get('delayed',[])
    for hand in current:_draw(image,hand)
    # Show a separately labeled miniature view when some detected hands
    # cannot be aligned with the latest camera frame. Never draw them as
    # current positions or feed the inset into gesture output.
    ids={h.get('hand_id') for h in current}
    missing=[h for h in delayed if h.get('hand_id') not in ids]
    h,w=image.shape[:2]
    if missing and h>=200 and w>=320:
        iw,ih=w//4,h//4
        panel=np.full((ih+18,iw,3),24,np.uint8)
        for hand in missing:_draw(panel,hand,.25,(0,18),False)
        cv2.putText(panel,'Delayed hands',(3,12),cv2.FONT_HERSHEY_SIMPLEX,.35,(210,210,210),1)
        image[h-ih-18:h,w-iw:w]=panel
    return len(current)
