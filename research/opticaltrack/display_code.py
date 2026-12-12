"""Manually stepped optical sequence ID, not a clock or measured light timestamp.

Eight by six cells; 16-bit sequence and CRC-8, with asymmetric border.
Caller supplies ordered image corners (TL, TR, BR, BL) from independent
spatial registration. Mixed/low-contrast cells fail closed.
"""
import numpy as np

def crc8(value):
    crc=0
    for byte in (value>>8,value&255):
        crc^=byte
        for _ in range(8):crc=((crc<<1)^7)&255 if crc&128 else (crc<<1)&255
    return crc

def pattern(sequence):
    if type(sequence) is not int or not 0<=sequence<=65535:raise ValueError('sequence must be uint16')
    a=np.zeros((6,8),np.uint8);a[0,:]=[1,1,1,0,1,0,0,0];a[-1,:]=[0,1,0,1,0,0,1,1]
    a[1:-1,0]=[1,0,1,0];a[1:-1,-1]=[0,0,1,1]
    bits=(sequence<<8)|crc8(sequence)
    a[1:-1,1:-1]=np.array([(bits>>i)&1 for i in range(23,-1,-1)],np.uint8).reshape(4,6)
    return a

def decode(rgb,corners,*,min_contrast=60,margin=.20):
    import cv2
    from vision import gray
    p=np.asarray(corners,np.float32)
    if p.shape!=(4,2) or not np.isfinite(p).all() or not cv2.isContourConvex(p) or cv2.contourArea(p,oriented=True)<400 or not np.isfinite([min_contrast,margin]).all() or min_contrast<=0 or not 0<margin<.5:
        raise ValueError('invalid oriented code corners or thresholds')
    g=gray(rgb);h,w=g.shape
    if np.any(p<0) or np.any(p[:,0]>=w) or np.any(p[:,1]>=h):return None
    dst=np.array([[0,0],[159,0],[159,119],[0,119]],np.float32)
    warp=cv2.warpPerspective(g,cv2.getPerspectiveTransform(p,dst),(160,120))
    # Central patch, away from cell boundaries.
    vals=np.array([[np.median(warp[y*20+5:y*20+15,x*20+5:x*20+15]) for x in range(8)] for y in range(6)])
    border=np.ones((6,8),bool);border[1:-1,1:-1]=False
    reference=pattern(0);low=float(np.median(vals[border&(reference==0)]));high=float(np.median(vals[border&(reference==1)]))
    if high-low<min_contrast:return None
    normalized=(vals-low)/(high-low)
    if np.any((normalized>.5-margin)&(normalized<.5+margin)):return None
    bits=(normalized>=.5).astype(np.uint8)
    if not np.array_equal(bits[border],reference[border]):return None
    value=0
    for b in bits[1:-1,1:-1].flat:value=(value<<1)|int(b)
    seq,checksum=value>>8,value&255
    return seq if crc8(seq)==checksum else None
