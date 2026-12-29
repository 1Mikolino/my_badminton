"""Local two-camera preview for Windows. No frame recording or robot control."""
import os
os.environ.setdefault('OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS','0')
import argparse
import threading
import time
from pathlib import Path
import cv2
import numpy as np
cv2.setNumThreads(2)

parser = argparse.ArgumentParser()
parser.add_argument('--side', type=int, required=True, help='Media Foundation index for USB camera')
parser.add_argument('--laptop', type=int, required=True, help='Media Foundation index for laptop')
args=parser.parse_args()
if args.side==args.laptop: parser.error("Select two distinct cameras")
title='Badminton | USB + Laptop | Stereo capture | 1 / 2 rotate   Q / Esc close'
stop=threading.Event()
latest=[None,None]
messages=['Opening USB camera...', 'Opening laptop camera...']
def read_cam(slot,idx):
    while not stop.is_set():
        cap=cv2.VideoCapture(idx,cv2.CAP_MSMF)
        try:
            times=[]
            count=0
            while cap.isOpened() and not stop.is_set():
                ok,frame=cap.read()
                if not ok or frame is None: break
                if frame.shape[:2]!=(480,640):
                    print("Unexpected camera size",frame.shape,flush=True)
                    stop.set();return
                now=time.monotonic()
                count+=1
                times=(times+[now])[-45:]
                fps=(len(times)-1)/max(.001,times[-1]-times[0])
                latest[slot]=(frame,now,fps,count)
        except cv2.error as error:
            print(error,flush=True)
        finally:
            cap.release()
        messages[slot]='Reconnecting...'
        stop.wait(2)
def label(view,text,x,y,color=(228,234,245),size=.56):
    cv2.putText(view,text,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)
import json
from collections import deque

folder=Path(__file__).resolve().parents[1]/"artifacts"/"stereo"/time.strftime("%Y%m%d-%H%M%S")
check=(0,(False,False),"SHOW BOARD",0)
def detect_board(frame):
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    ok,pts=cv2.findChessboardCornersSB(gray,(8,5),flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        ok,pts=cv2.findChessboardCornersSB(gray,(8,5),flags=cv2.CALIB_CB_ACCURACY | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok: return None
    # Index both views from the same black corner of a 9 by 6 square grid.
    p=pts.reshape(5,8,2)
    centers=(p[1:,1:]+p[:-1,:-1]+p[1:,:-1]+p[:-1,1:])*.25
    u,v=np.rint(centers).astype(int).transpose(2,0,1)
    even=(np.indices(u.shape).sum(axis=0)%2)==0
    values=gray[v,u].astype(float)
    contrast=values[~even].mean()-values[even].mean()
    if abs(contrast)<24: return None
    if contrast<0: p=p[::-1,::-1]
    return p.reshape(40,2).copy()

def distance(a,b):
    return np.sqrt(np.mean(np.sum((a-b)**2,axis=-1),axis=-1)).max()

def check_pair():
    global check
    poses=[]
    recent=deque(maxlen=3)
    last=-1.
    while not stop.wait(.1):
        pair=tuple(latest)
        if any(p is None for p in pair):continue
        stamps=[p[1] for p in pair]
        t=min(stamps)
        if time.monotonic()-t>.3 or max(stamps)-t>.07 or t<=last:
            recent.clear()
            continue
        if t-last>.8:recent.clear()
        last=t
        corners=[detect_board(item[0]) for item in pair]
        flags=tuple(p is not None for p in corners)
        msg="TURN TO USB" if flags==(False,True) else ("TURN TO LAPTOP" if flags==(True,False) else "SHOW BOARD")
        if not all(flags):
            recent.clear()
        else:
            xy=np.stack(corners)
            recent.append(xy)
            msg="HOLD STILL"
            if len(recent)==3 and max(distance(xy,prev) for prev in recent)<2.25:
                mean=np.mean(recent,axis=0)
                if any(distance(mean,q)<13 and distance(mean-mean.mean(1,keepdims=True),q-q.mean(1,keepdims=True))<4 for q in poses):
                    msg="CHANGE POSE"
                else:
                    record=dict(corners_px=mean.tolist(),host_gap_ms=round(1000*(max(stamps)-t),2),
                                frames=[p[3] for p in pair],time=time.time())
                    with (folder/"pairs.jsonl").open("a",encoding="utf8") as f:
                        f.write(json.dumps(record)+"\n")
                    poses.append(mean)
                    recent.clear()
                    print("SAVED",len(poses),mean.mean(1).round(1).tolist(),flush=True)
                    msg="SAVED"
        check=(t,flags,msg,len(poses))
def main():
    folder.mkdir(parents=True,exist_ok=False)
    print(folder,flush=True)
    (folder/"setup.json").write_text(json.dumps(dict(indices=[args.side,args.laptop],
        frame_size=[640,480],backend="MSMF",grid=[8,5],square_mm=20,
        pixel_coordinates="raw unrotated, top left origin, side then laptop")),encoding="utf8")
    cv2.namedWindow(title,cv2.WINDOW_NORMAL|cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(title,1030,454)
    workers=[threading.Thread(target=read_cam,args=(s,i),daemon=True) for s,i in enumerate((args.side,args.laptop))]
    workers.append(threading.Thread(target=check_pair,daemon=True))
    for t in workers:t.start()
    turns=[1,0]
    log_at=0
    try:
        while True:
            view=np.full((546,1240,3),(23,20,18),np.uint8)
            now=time.monotonic()
            stats=[]
            ts,flags,msg,total=check
            if stop.is_set() or not workers[-1].is_alive():break
            for slot,name in enumerate(('SIDE   /   USB','LAPTOP   /   HD')):
                x=14+slot*614
                label(view,name,x+1,31,size=.62)
                view[48:498,x:x+598]=(13,11,9)
                item=latest[slot]
                if item is None:
                    label(view,messages[slot],x+35,275)
                    stats.append('waiting')
                    continue
                frame,stamp,fps,count=item
                h,w=frame.shape[:2]
                if turns[slot]:
                    frame=cv2.rotate(frame,[None,cv2.ROTATE_90_COUNTERCLOCKWISE,cv2.ROTATE_180,cv2.ROTATE_90_CLOCKWISE][turns[slot]])
                ph,pw=frame.shape[:2]
                scale=min(598/pw,450/ph)
                ww,hh=round(pw*scale),round(ph*scale)
                left=x+(598-ww)//2
                top=48+(450-hh)//2
                view[top:top+hh,left:left+ww]=cv2.resize(frame,(ww,hh))
                age=max(0,now-stamp)
                sample=frame[::10,::10]
                placeholder= (sample.max()<=5 or ((sample.max(axis=2)<5).mean()>.96 and sample.mean()<7))
                active=age<1 and not placeholder
                color=(165,226,88) if active else (83,162,251)
                label(view,'LIVE' if active else ('DARK' if placeholder else 'STALE'),x+435,31,color)
                good=active and flags[slot] and now-ts<.85
                banner="40/40" if good else "SHOW BOARD"
                label(view,banner,x+231,31,(165,226,88) if good else (99,188,255),.49)
                if placeholder:
                    label(view,'Check lens / privacy shutter',x+164,407,color)
                label(view,f'{fps:.0f} fps',x,526,(195,193,181),.51)
                if slot==0:label(view,f'SAVED   {total}   /   20+',x+150,527,(165,226,88),.67)
                else:label(view,msg if now-ts<1 else "WAIT",x+141,527,(118,216,255),.67)
                if now>=log_at:
                    thumb=frame[::12,::12]
                    stats.append(f'{name} {w}x{h} fps={fps:.1f} frames={count} age={age:.2f} mean={thumb.mean():.1f} std={thumb.std():.1f}')
            if now>=log_at:
                print(time.strftime('%H:%M:%S'),flags,msg,total,*stats,sep=' | ',flush=True)
                log_at=now+4
            cv2.imshow(title,view)
            key=cv2.waitKey(25)&255
            if key in (49,50): turns[key-49]=(turns[key-49]+1)%4
            if key in (27,ord('q'),ord('Q')) or cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)<1:break
    finally:
        stop.set()
        cv2.destroyAllWindows()
        for t in workers:t.join(1)
if __name__=='__main__':main()

