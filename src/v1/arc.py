"""Short projectile arcs under weak perspective. Time in s, distances in pixels."""
import cv2
import numpy as np


class Arc:
    def __init__(self, samples, radius):
        ts, x, y, _ = np.array(samples).T
        self.stamp = ts[-1]
        u = ts - self.stamp
        self.span = -u[0]
        # State at the last observation: x,y,vx,vy,g. Use the actual time
        # of each observation; the window resets at launch and catch.
        z = np.column_stack((x,y))
        scale = max(2.,radius*.12)
        def fit(weights, gravity):
            state = np.zeros(5)
            cov = np.diag([1e7,1e7,1e9,1e9,1e10 if gravity else 0.])
            for t,obs,w in zip(u,z,weights):
                H = np.array([[1,0,t,0,0],[0,1,0,t,t*t/2]])
                noise = np.eye(2)*(scale**2/w)
                gain = np.linalg.solve(H@cov@H.T+noise,H@cov).T
                state += gain@(obs-H@state)
                A = np.eye(5)-gain@H
                cov = A@cov@A.T+gain@noise@gain.T
            return state,cov
        gravity = len(u)>=5 and self.span>=.06
        weights = np.ones(len(u))
        for _ in range(2):
            self.state,cov = fit(weights,gravity)
            residual = np.linalg.norm(z-self.at(u),axis=1)
            weights = np.minimum(1.,2*scale/np.maximum(residual,.001))
        g = self.state[4]
        if gravity and not (max(100.,.8*np.sqrt(cov[4,4])) < g < 32000):
            self.state,cov = fit(weights,False)
        self.rms = float(np.sqrt(np.mean(np.sum((z-self.at(u))**2,axis=1))))
        self.speed = float(np.linalg.norm(self.state[2:4]))
        self.valid = self.rms <= max(9.,radius*.38) and (self.speed>95 or
                     (self.state[4]>0 and np.ptp(y)>25))
        self.apex = None
        if self.valid and self.state[4]>0:
            tau = -self.state[3]/self.state[4]
            if -self.span <= tau <= .35:
                self.apex = self.at(tau)
        self.quality = "LOW"
        if self.valid:
            self.quality = "MEDIUM"
            if len(u)>=7 and self.rms<scale and self.state[4]>0:
                self.quality = "HIGH"

    def at(self,t):
        x,y,vx,vy,g = self.state
        return np.stack([x+vx*t,y+vy*t+.5*g*t*t],axis=-1)

    def crossing(self,line):
        _,y,_,vy,g = self.state
        disc = vy*vy+2*g*(line-y)
        if disc<=0:
            return None
        if g>0:
            eta=(np.sqrt(disc)-vy)/g
        elif vy>100:
            eta=(line-y)/vy
        else:
            return None
        if 0<eta<=.45:
            return float(eta),float(self.at(eta)[0])


def overlay(frame,flight,result,t,fps,live=False,armed=False):
    img=frame.copy()
    h,w=img.shape[:2]
    blue,yellow,purple,green=(255,158,40),(25,220,255),(255,90,211),(75,255,105)
    arc=flight.arc
    x,y,r=flight.x,flight.y,flight.radius
    ends = ((x,y-r),(x,y+r)) if flight.horizontal else ((x-r,y),(x+r,y))
    cv2.line(img,*ends,green,2,cv2.LINE_AA)
    for _,u,v,_ in flight.samples:
        cv2.circle(img,(round(u),round(v)),4,blue,-1,cv2.LINE_AA)
    if flight.ball:
        u,v,r=flight.ball
        cv2.circle(img,(u,v),r+3,green,2,cv2.LINE_AA)
    elif flight.ghost:
        u,v,r=flight.ghost
        cv2.circle(img,(u,v),r,(0,160,255),2)
    target="PING PONG" if flight.color=="pingpong" else "ORANGE"
    mode=("ARMED" if armed else "DISARMED | A: one shot") if live else "VISION ONLY"
    title=f"{target}  {fps:.0f} fps  {result.status} / {mode}"
    if armed:
        cv2.rectangle(img,(0,0),(w-1,h-1),(0,40,255),5)
    detail="Waiting for a throw"
    footer="Blue: samples    Yellow: fit    Pink: forecast"
    if result.status=="HELD":
        detail="Ball near hand - tracking only"
        footer="Held samples excluded from flight prediction"
    if arc and arc.valid:
        dt=t-arc.stamp
        history=arc.at(np.linspace(-arc.span,0,120))
        cv2.polylines(img,[np.int32(history)],False,yellow,2,cv2.LINE_AA)
        end=result.impact-arc.stamp if result.impact else min(.32,arc.span*1.5)
        pred=arc.at(np.linspace(0,end,101))
        for i in range(0,100,8):
            cv2.polylines(img,[np.int32(pred[i:i+5])],False,purple,2,cv2.LINE_AA)
        if arc.apex is not None:
            top=tuple(np.int32(arc.apex))
            cv2.drawMarker(img,top,yellow,cv2.MARKER_DIAMOND,14,2)
            cv2.putText(img,"TOP",(top[0]+8,top[1]-6),0,.48,yellow,1,cv2.LINE_AA)
        vx,vy=arc.state[2:4]
        direction=("R" if vx>100 else "L" if vx< -100 else "")+(" UP" if vy< -100 else " DOWN" if vy>100 else "")
        detail=f"{arc.speed:.0f} px/s {direction}    RMS {arc.rms:.1f}px    Fit {arc.quality}"
        footer="No crossing in 450 ms"
        if result.impact is not None:
            cv2.drawMarker(img,(round(result.x),round(result.y)),(40,45,255),cv2.MARKER_CROSS,24,3)
            footer=f"Hit ({result.x:.0f},{result.y:.0f})   ETA {(result.impact-t)*1000:.0f} ms"
        if flight.last_error is not None:
            footer+=f"    Prior error {flight.last_error:.1f}px"
    for yy,line in [(22,title),(45,detail),(h-15,footer)]:
        for ink,width in [((12,10,8),3),((254,254,238),1)]:
            cv2.putText(img,line,(10,yy),0,min(.55,w/1030),ink,width,cv2.LINE_AA)
    return img
