"""Native Linux MJPEG capture with driver metadata; no automatic sync claims."""
import ctypes as C
import os
from pathlib import Path
import numpy as np
import cv2
LIB=Path(__file__).resolve().parent/'.local-models/native/libotv4l2.so'
TIMESTAMP_MASK=0xe000
MONOTONIC=0x2000
SOURCE_MASK=0x70000
SOE=0x10000
class Metadata(C.Structure):
    _fields_=[('timestamp_us',C.c_uint64),('arrival_ns',C.c_uint64),('sequence',C.c_uint32),('flags',C.c_uint32),('bytes',C.c_uint32)]

def timestamp_kind(flags):
    if flags&TIMESTAMP_MASK!=MONOTONIC:return 'unverified-clock'
    return 'monotonic-soe' if flags&SOURCE_MASK==SOE else 'monotonic-other-source'

class NativeCamera:
    def __init__(self,device,size=(640,480),fps=30):
        if not LIB.is_file():raise RuntimeError('build native camera backend: sh native/build_v4l2.sh')
        self.lib=C.CDLL(str(LIB),use_errno=True)
        self.lib.ot_open.argtypes=[C.c_char_p,C.c_uint,C.c_uint,C.c_uint];self.lib.ot_open.restype=C.c_void_p
        self.lib.ot_close.argtypes=[C.c_void_p];self.lib.ot_close.restype=None
        self.lib.ot_read.argtypes=[C.c_void_p,C.c_void_p,C.c_size_t,C.POINTER(Metadata),C.c_int];self.lib.ot_read.restype=C.c_int
        self.buffer=np.empty(4*1024*1024,np.uint8)
        self.size=size;self.last_stamp=None;self.last_seq=None
        self.handle=self.lib.ot_open(os.fsencode(device),*size,fps)
        if not self.handle:raise OSError(C.get_errno(),os.strerror(C.get_errno()),device)
    def read(self):
        if not self.handle:raise RuntimeError('camera closed')
        m=Metadata()
        r=self.lib.ot_read(self.handle,self.buffer.ctypes.data,self.buffer.nbytes,C.byref(m),250)
        if r<0:raise OSError(C.get_errno(),os.strerror(C.get_errno()))
        if not r:return None
        im=cv2.imdecode(self.buffer[:m.bytes],cv2.IMREAD_COLOR)
        if im is None or im.shape[1::-1]!=self.size:raise RuntimeError('invalid MJPEG frame')
        stamp=m.timestamp_us/1e6;arrival=m.arrival_ns/1e9;kind=timestamp_kind(m.flags)
        if kind=='monotonic-soe' and (not 0<=arrival-stamp<=2. or (self.last_stamp is not None and stamp<=self.last_stamp)):
            raise RuntimeError('invalid monotonic SOE timestamp')
        self.last_stamp=stamp;self.last_seq=int(m.sequence)
        return im,stamp,arrival,int(m.sequence),kind,int(m.flags)
    def release(self):
        if self.handle:self.lib.ot_close(self.handle);self.handle=None
