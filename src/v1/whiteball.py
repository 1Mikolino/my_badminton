"""White ping-pong ball proposals in an upright frame under overhead lighting."""
import cv2
import numpy as np


def shaded_balls(frame,change):
    # A diffuse white ball is brighter on top and shaded below. Find that
    # gradient even when the wall is as bright as the ball or it is held still.
    h,w = frame.shape[:2]
    tiny = cv2.resize(frame,(w//3,h//3),interpolation=cv2.INTER_AREA)
    b,g,r = cv2.split(tiny)
    centers = cv2.inRange(tiny,(128,155,132),(255,255,255))
    centers[cv2.absdiff(b,r)>36] = 0
    centers[cv2.subtract(r,g)>9] = 0
    centers[cv2.absdiff(b,g)>36] = 0
    centers[cv2.subtract(g,b)<7] = 0
    centers[g<180] = 0
    Y,X = np.nonzero(centers)
    Y,X = Y.astype(np.int32),X.astype(np.int32)
    proposals = []
    for radius in (3,4,5,6,7,8):
        k = max(2,round(.64*radius))
        ok = (X>=radius)&(Y>=radius)&(X<tiny.shape[1]-radius)&(Y<tiny.shape[0]-radius)
        y,x=Y[ok],X[ok]
        mid = g[y,x].astype(np.int16)
        top = g[y-k,x].astype(np.int16)
        low = g[y+k,x].astype(np.int16)
        keep = ((top>=185)&(low>=110)&(top-mid>=7)&(mid-low>=10)&
                (top-low>=29)&(top-low<=115)&(np.abs(top+low-2*mid)<=30))
        if keep.any():
            proposals.append(np.column_stack((x[keep],y[keep],np.full(keep.sum(),radius))))
    if not proposals:
        return []
    x,y,rad=np.vstack(proposals).T
    # Sample concentric rings. Require a smooth, neutral interior and a
    # silhouette on several sides. One side may blend into a bright wall.
    a=np.arange(16)*np.pi/8
    dx,dy=np.cos(a),np.sin(a)
    def ring(scale):
        u=x[:,None]+np.rint(rad[:,None]*scale*dx).astype(int)
        v=y[:,None]+np.rint(rad[:,None]*scale*dy).astype(int)
        return tiny[v.clip(0,len(tiny)-1),u.clip(0,tiny.shape[1]-1)].astype(np.int16)
    inner=ring(.7)
    outer=ring(1.2)
    green=inner[:,:,1]
    mean=green.mean(axis=1)
    grad=-2*(green*dy).mean(axis=1)
    noise=np.abs(green-mean[:,None]+grad[:,None]*dy).mean(axis=1)
    neutral=((inner.max(2)-inner.min(2)<42)&(inner[:,:,2]-green<15)).mean(axis=1)
    boundary=(np.abs(outer-inner).max(2)>28).mean(axis=1)
    edge=(np.abs(outer[:,:,1]-mean[:,None]+1.35*grad[:,None]*dy)>33).mean(axis=1)
    score=boundary+edge+neutral-noise/20
    fingers=((outer[:,:,2]-outer[:,:,1])>9).sum(axis=1)>=4
    valid=((neutral>=.81)&(grad>16)&(noise<11)&(edge>=.30)&(boundary>=.37)&
           (mean>191)&(score>np.where(fingers,1.31,1.66))&(np.abs(mean-g[y,x])<15)&
           ((green-inner[:,:,0]).mean(1)>9))
    picks=[]
    for i in np.argsort(-score):
        if not valid[i]:
            continue
        u,v=(x[i]+.5)*w/tiny.shape[1],(y[i]+.5)*h/tiny.shape[0]
        radius=rad[i]*3
        if not fingers[i] and not moving(change,u,v,radius):
            continue
        if all((u-p[0])**2+(v-p[1])**2>(radius+np.sqrt(p[2]/np.pi))**2 for p in picks):
            picks.append((u,v,np.pi*radius**2,.9))
        if len(picks)>=3:
            break
    return picks


def moving(change,x,y,r):
    k=max(2,int(.65*r))
    patch=change[max(0,int(y)-k):int(y)+k,max(0,int(x)-k):int(x)+k]
    return patch.size>0 and np.mean(patch>16)>.24


def near_hand(frame,x,y,r):
    k=int(r*1.8)
    patch=frame[max(0,y-k):y+k,max(0,x-k):x+k]
    b,g,red=cv2.split(patch)
    return np.mean((cv2.subtract(red,g)>10)&(cv2.subtract(red,b)>12)&(red>65))>.055


def white_candidates(frame,light,background):
    # Bright balls on dark regions, including motion blur and flat lighting.
    change=cv2.absdiff(light,background)
    balls=shaded_balls(frame,change)
    b,g,r=cv2.split(frame)
    mask=cv2.inRange(frame,(105,125,110),(255,255,255))
    mask[(cv2.subtract(r,g)>10)|(cv2.absdiff(b,r)>40)|(cv2.absdiff(b,g)>39)|
         (cv2.subtract(light,background)<18)] = 0
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    for c in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        area=cv2.contourArea(c)
        if not 55<=area<=3000:
            continue
        (x,y),radius=cv2.minEnclosingCircle(c)
        if not 5<=radius<=32 or min(x,y,frame.shape[1]-x,frame.shape[0]-y)<radius:
            continue
        fill=area/(np.pi*radius**2)
        if fill<.46 or 4*np.pi*area<.68*cv2.arcLength(c,True)**2:
            continue
        _,(w,h),_=cv2.minAreaRect(c)
        if min(w,h)<.5*max(w,h) or area>.92*w*h:
            continue
        if any((x-u)**2+(y-v)**2<(radius+np.sqrt(a/np.pi))**2 for u,v,a,_ in balls):
            continue
        k=int(radius*.42)
        core=frame[int(y)-k:int(y)+k,int(x)-k:int(x)+k]
        if core[:,:,1].mean()<166 or core[:,:,1].std()>32 or near_hand(frame,int(x),int(y),radius):
            continue
        balls.append((x,y,area,fill))
    return balls
