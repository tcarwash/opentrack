/* Minimal single-plane MJPEG capture. Linux UAPI determines struct layouts. */
#include <errno.h>
#include <fcntl.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

struct mapped { void *ptr; size_t len; };
struct camera { int fd, streaming; unsigned count; struct mapped buffers[8]; };
struct metadata { uint64_t timestamp_us, arrival_ns; uint32_t sequence, flags, bytes; };

static int xioctl(int fd, unsigned long request, void *arg) {
    int r;
    do { r=ioctl(fd,request,arg); } while(r<0 && errno==EINTR);
    return r;
}
void ot_close(struct camera *c) {
    if(!c)return;
    if(c->streaming){enum v4l2_buf_type type=V4L2_BUF_TYPE_VIDEO_CAPTURE;xioctl(c->fd,VIDIOC_STREAMOFF,&type);}
    for(unsigned i=0;i<c->count;i++)if(c->buffers[i].ptr && c->buffers[i].ptr!=MAP_FAILED)munmap(c->buffers[i].ptr,c->buffers[i].len);
    if(c->fd>=0)close(c->fd);
    free(c);
}
struct camera *ot_open(const char *path, unsigned width, unsigned height, unsigned fps) {
    struct camera *c=calloc(1,sizeof(*c)); if(!c)return NULL;
    c->fd=open(path,O_RDWR|O_NONBLOCK|O_CLOEXEC);
    if(c->fd<0)goto fail;
    struct v4l2_capability cap={0};
    if(xioctl(c->fd,VIDIOC_QUERYCAP,&cap)<0)goto fail;
    uint32_t caps=cap.capabilities & V4L2_CAP_DEVICE_CAPS ? cap.device_caps:cap.capabilities;
    if(!(caps&V4L2_CAP_VIDEO_CAPTURE)||!(caps&V4L2_CAP_STREAMING)){errno=ENOTSUP;goto fail;}
    struct v4l2_format fmt={0};fmt.type=V4L2_BUF_TYPE_VIDEO_CAPTURE;
    fmt.fmt.pix.width=width;fmt.fmt.pix.height=height;fmt.fmt.pix.pixelformat=V4L2_PIX_FMT_MJPEG;
    fmt.fmt.pix.field=V4L2_FIELD_ANY;
    if(xioctl(c->fd,VIDIOC_S_FMT,&fmt)<0)goto fail;
    if(fmt.fmt.pix.width!=width||fmt.fmt.pix.height!=height||fmt.fmt.pix.pixelformat!=V4L2_PIX_FMT_MJPEG){errno=ENOTSUP;goto fail;}
    struct v4l2_streamparm parm={0};parm.type=V4L2_BUF_TYPE_VIDEO_CAPTURE;
    parm.parm.capture.timeperframe.numerator=1;parm.parm.capture.timeperframe.denominator=fps;
    if(xioctl(c->fd,VIDIOC_S_PARM,&parm)<0)goto fail;
    struct v4l2_requestbuffers req={0};req.count=4;req.type=fmt.type;req.memory=V4L2_MEMORY_MMAP;
    if(xioctl(c->fd,VIDIOC_REQBUFS,&req)<0)goto fail;
    if(req.count<2||req.count>8){errno=ENOTSUP;goto fail;} c->count=req.count;
    for(unsigned i=0;i<c->count;i++){
        struct v4l2_buffer b={0};b.type=req.type;b.memory=req.memory;b.index=i;
        if(xioctl(c->fd,VIDIOC_QUERYBUF,&b)<0)goto fail;
        c->buffers[i].len=b.length;c->buffers[i].ptr=mmap(NULL,b.length,PROT_READ|PROT_WRITE,MAP_SHARED,c->fd,b.m.offset);
        if(c->buffers[i].ptr==MAP_FAILED)goto fail;
        if(xioctl(c->fd,VIDIOC_QBUF,&b)<0)goto fail;
    }
    enum v4l2_buf_type type=req.type;
    if(xioctl(c->fd,VIDIOC_STREAMON,&type)<0)goto fail;
    c->streaming=1;return c;
fail: {int saved=errno;ot_close(c);errno=saved;return NULL;}
}
/* 1 frame, 0 timeout/retry, -1 error. Copy before returning buffer to driver. */
int ot_read(struct camera *c, unsigned char *dst, size_t capacity, struct metadata *m, int timeout_ms) {
    struct pollfd p={.fd=c->fd,.events=POLLIN};
    int r=poll(&p,1,timeout_ms);
    if(r<0 && errno==EINTR)return 0;
    if(r<=0)return r;
    if(p.revents&(POLLERR|POLLHUP|POLLNVAL)){errno=EIO;return -1;}
    struct v4l2_buffer b={0};b.type=V4L2_BUF_TYPE_VIDEO_CAPTURE;b.memory=V4L2_MEMORY_MMAP;
    if(xioctl(c->fd,VIDIOC_DQBUF,&b)<0){if(errno==EAGAIN)return 0;return -1;}
    struct timespec t;
    int valid=clock_gettime(CLOCK_MONOTONIC,&t)==0;
    valid=valid && b.index<c->count && b.bytesused>0 && b.bytesused<=capacity &&
        b.bytesused<=c->buffers[b.index].len && !(b.flags&V4L2_BUF_FLAG_ERROR) &&
        b.timestamp.tv_sec>=0 && b.timestamp.tv_usec>=0 && b.timestamp.tv_usec<1000000;
    if(valid){
        memcpy(dst,c->buffers[b.index].ptr,b.bytesused);
        m->bytes=b.bytesused;m->sequence=b.sequence;m->flags=b.flags;
        m->timestamp_us=(uint64_t)b.timestamp.tv_sec*1000000+b.timestamp.tv_usec;
        m->arrival_ns=(uint64_t)t.tv_sec*1000000000+t.tv_nsec;
    }
    if(xioctl(c->fd,VIDIOC_QBUF,&b)<0)return -1;
    if(!valid){errno=EIO;return -1;}
    return 1;
}
