"""Downward fit shared by the display and a separate observation-only gate."""
from collections import deque
import cv2
import numpy as np
from .arc import Arc


class DropPreview:
    def __init__(self):
        self.history = deque(maxlen=10)
        self.arc = self.template = self.ball = None
        self.radius = 0
        self.observed = -np.inf

    def confirmed_crossing(self,t,line):
        """Use only on a separate instance fed exclusively fresh detections."""
        arc=self.arc
        if (arc is None or arc.stamp!=t or self.observed!=t or self.ball is not None
                or arc.rms>7 or arc.state[4]<=0 or arc.span<.08):
            return None
        fresh=[p for p in self.history if p[0]>=t-arc.span-1e-6]
        if len(fresh)<5 or any(b[0]-a[0]>.07 or b[2]<a[2]-2
                              for a,b in zip(fresh,fresh[1:])):
            return None
        if abs(arc.state[2])>.45*arc.state[3]:
            return None
        return arc.crossing(line)

    def recover(self, frame, dt):
        # Search only near an established downward track, using the ball's
        # interior rather than a complete circular outline during motion blur.
        if self.template is None or self.arc is None or not 0 < dt <= .11:
            return None
        u,v = np.rint(self.arc.at(dt)).astype(int)
        k = self.template.shape[0]//2
        reach = int(self.radius+100*dt)
        x,y = max(0,u-k-reach),max(0,v-k-2*reach)
        if u<k or u>=frame.shape[1]-k or v>=frame.shape[0]+reach:
            return None
        roi = frame[y:v+k+2*reach+1,x:u+k+reach+1]
        if min(roi.shape[:2])<2*k+1:
            return None
        matches = cv2.matchTemplate(roi[:,:,1],self.template,cv2.TM_CCOEFF_NORMED)
        j,i = np.indices(matches.shape)
        distance = np.hypot((i+x+k-u)/reach,(j+y+k-v)/(2*reach))
        score = matches-.24*distance
        _,best,_,(dx,dy) = cv2.minMaxLoc(score)
        if best < .68 or y+dy+k <= self.history[-1][2]:
            return None
        patch = roi[dy:dy+2*k+1,dx:dx+2*k+1]
        b,g,r = patch.mean((0,1))
        if g<155 or r-g>10 or abs(b-r)>40 or patch[:,:,1].std()<10:
            return None
        return x+dx+k,y+dy+k,self.radius

    def update(self,frame,t,ball,status):
        self.ball = None
        if self.arc is not None and t-self.arc.stamp > .65:
            self.arc = None
        dt = t-self.history[-1][0] if self.history else 0
        if self.history and not 0<dt<=.115:
            self.history.clear()
            self.template = None
        if status=="AMBIGUOUS":
            self.history.clear()
            self.template = self.arc = None
            return
        if ball is None:
            if self.history and self.arc is not None and t-self.observed<=.11:
                ball = self.recover(frame,dt)
                self.ball = ball
            if ball is None:
                return
        x,y,r = ball
        if self.history:
            _,px,py,pr = self.history[-1]
            if abs(x-px)>max(14,r) or y<py-5 or y-py>4200*dt+10 or not .6<=r/pr<=1.65:
                self.history.clear()
                self.arc = self.template = None
        self.history.append((t,x,y,r))
        if self.ball is None:
            self.observed=t
            k=max(3,round(.62*r))
            patch=frame[max(0,y-k):y+k+1,max(0,x-k):x+k+1,1]
            self.template=patch.copy() if patch.shape==(2*k+1,2*k+1) and patch.std()>10 else None
        if len(self.history)<4:
            return
        points = list(self.history)
        # Trim stationary frames before release, retaining the last resting point.
        while len(points)>4 and points[1][2]-points[0][2]<3:
            points.pop(0)
        dy = points[-1][2]-points[0][2]
        if dy<max(18,r) or dy<2*abs(x-points[0][1]) or y<=points[-2][2]:
            return
        arc=Arc(points,r)
        if arc.valid and arc.state[3]>100 and arc.rms<8:
            self.arc,self.radius=arc,r

    def draw(self,img,t):
        arc=self.arc
        if arc is None:
            return
        age=t-arc.stamp
        history=np.int32(arc.at(np.linspace(-arc.span,0,60)))
        cv2.polylines(img,[history],False,(25,220,255),3,cv2.LINE_AA)
        for stamp,x,y,_ in self.history:
            if stamp>=arc.stamp-arc.span:
                cv2.circle(img,(x,y),3,(255,158,40),-1)
        if t-self.observed<=.11:
            end=min(.20,arc.span*1.5)
            pred=np.int32(arc.at(np.linspace(0,end,61)))
            for i in range(0,60,6):
                cv2.polylines(img,[pred[i:i+4]],False,(255,90,211),3,cv2.LINE_AA)
            if self.ball:
                x,y,r=self.ball
                cv2.circle(img,(x,y),r,(255,230,0),2)
            elif age>0 and self.history and self.history[-1][0]==arc.stamp:
                cv2.circle(img,tuple(np.int32(arc.at(age))),self.radius,(0,160,255),2)
        label = "DROP / preview only" if t-self.observed<=.11 else "DROP / last track"
        cv2.putText(img,label,(10,69),0,.55,(25,220,255),2,cv2.LINE_AA)
