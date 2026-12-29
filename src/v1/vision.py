"""Fixed camera, downward feeds. All coordinates are displayed pixels, time in seconds."""
from collections import deque
from dataclasses import dataclass
import math

from .arc import Arc
from .drop_preview import DropPreview
from .whiteball import near_hand, white_candidates
import cv2
import numpy as np


@dataclass
class Estimate:
    status: str
    point: tuple = None
    impact: float = None
    x: float = None
    error: float = None
    fire: bool = False
    y: float = None


class Flight:
    """Short-horizon fit in image coordinates. Never trigger on extrapolated frames."""
    def __init__(self, zone, lead, color="white", feed="down"):
        self.horizontal = color=="pingpong" and feed=="left_to_right"
        self.vertical_drop = color=="pingpong" and feed=="drop"
        self.x, self.y, self.radius = zone
        self.lead, self.color = lead, color
        self.bg = None
        self.round_ball = color in ("orange","pingpong")
        self.reset()

    def reset(self):
        self.drop = DropPreview() if self.vertical_drop else None
        self.ball = self.ghost = self.last_error = None
        self.arc = None
        self.velocity = np.zeros(2)
        self.samples = deque(maxlen=24 if self.round_ball else 12)
        self.last_prediction = None
        self.consumed = False

    def candidates(self, frame):
        if self.round_ball:
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            white = self.color == "pingpong"
            if white:
                light = hsv[:,:,2]
                if self.bg is None:
                    self.bg = light.astype(np.float32)
                balls = white_candidates(frame,light,cv2.convertScaleAbs(self.bg))
                cv2.accumulateWeighted(light,self.bg,.035)
                return balls
            else:
                mask = cv2.inRange(hsv, (2,97,65), (25,255,255))
            mask = cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
            mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
            balls = []
            for c in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
                (x,y),r = cv2.minEnclosingCircle(c)
                area = cv2.contourArea(c)
                fill = area/(math.pi*r*r)
                if 5 <= r <= min(frame.shape[:2])*.48 and fill>.21:
                    (_, _),(w,h),_ = cv2.minAreaRect(c)
                    if min(w,h)>5 and area/(w*h)>.42:
                        balls.append((x,y,area,fill))
            return balls
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.bg is None:
            self.bg = gray.astype(np.float32)
            return []
        diff = cv2.absdiff(gray, cv2.convertScaleAbs(self.bg))
        cv2.accumulateWeighted(gray, self.bg, .035)
        limits = {"white": ((0, 0, 108), (179, 112, 255)),
                  "yellow": ((17, 75, 80), (44, 255, 255)),
                  "blue": ((95, 85, 50), (133, 255, 255))}
        mask = cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), *limits[self.color])
        mask[diff < 24] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        points = []
        for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv2.boundingRect(c)
            a = cv2.contourArea(c)
            if 12 <= a <= 4500 and 3 <= w <= 96 and 3 <= h <= 116 and a > .17*w*h:
                points.append((x+w/2, y+h/2, a))
        return points

    def toss(self, pts, t, age):
        """Full-frame bidirectional tracking. Predictions never become observations."""
        s = self.samples
        self.ball = self.ghost = self.last_error = None
        if s:
            dt = t-s[-1][0]
            expected = np.array(s[-1][1:3])+self.velocity*dt
            if self.arc and self.arc.valid:
                expected = self.arc.at(dt)
            radius = math.sqrt(s[-1][3]/math.pi)
        ranked = []
        white = self.color=="pingpong"
        for x,y,area,fill in pts:
            cost = -math.log(area)-2*fill
            if s:
                dist = math.dist((x,y),expected)
                gate = 34+radius+3100*dt
                if area<(55 if white else 145) or dist>gate or not .18<area/s[-1][3]<5:
                    continue
                cost += 4*dist/gate+1.4*abs(math.log(area/s[-1][3]))
            elif fill<(.42 if white else .29) or area<(75 if white else 330):
                continue
            ranked.append((cost,x,y,area))
        if not ranked:
            self.last_prediction = None
            if len(s)>=3 and dt<=.105:
                self.ghost = (*np.rint(expected).astype(int),round(radius))
                return Estimate("COAST")
            return Estimate("WAIT")
        _,x,y,area = min(ranked)
        if s:
            if self.arc and self.arc.valid:
                self.last_error = float(math.dist(expected,(x,y)))
            v = np.subtract((x,y),s[-1][1:3])/dt
            if len(s)>=3 and (np.linalg.norm(v-self.velocity)>max(900,dt*20000)
                              or (self.last_error or 0)>max(38,1.35*radius)
                              or (np.linalg.norm(self.velocity)<125 and np.linalg.norm(v)>470)):
                # Launch or catch: discard the stationary portion.
                while len(s)>1:
                    s.popleft()
                self.arc = self.last_prediction = None
                self.consumed = False
            self.velocity = v if len(s)==1 else .7*v+.3*self.velocity
        s.append((t,x,y,area))
        point = round(x),round(y)
        self.ball = (*point,round(math.sqrt(area/math.pi)))
        if len(s)<4 or t-s[0][0]<.04:
            return Estimate("TRACK",point)
        while len(s)>5 and t-s[0][0]>.60:
            s.popleft()
        self.arc = arc = Arc(s,self.ball[2])
        if not arc.valid and len(s)>=8:
            # Re-acquire after a change of direction without distorting the old arc.
            tail = Arc(list(s)[-5:],self.ball[2])
            if tail.valid and tail.rms < .5*arc.rms:
                while len(s)>5:
                    s.popleft()
                self.arc = arc = tail
                self.last_prediction = None
        if not arc.valid:
            self.last_prediction = None
            return Estimate("TRACK",point,error=arc.rms)
        speed = arc.state[2 if self.horizontal else 3]
        if speed < -100:
            self.consumed = False
        if self.horizontal:
            eta = (self.x-arc.state[0])/speed if speed>100 else 0
            cross = (eta,arc.at(eta)[1]) if 0<eta<=.45 else None
            target = self.y
            approaching = s[-2][1]<x<self.x
        else:
            cross = arc.crossing(self.y)
            target = self.x
            approaching = s[-2][2]<y<self.y
        if cross is None:
            self.last_prediction = None
            return Estimate("FLIGHT",point,error=arc.rms)
        eta,hit = cross
        rms = arc.rms
        prior = self.last_prediction
        self.last_prediction = t+eta, hit
        status = "PREDICT"
        if abs(hit-target)+(2*rms if white else 0)>self.radius:
            status = "OUTSIDE"
        elif white and (age>.06 or eta-age-self.lead<-.025):
            status = "LATE"
        elif white and (len(s)<5 or rms>7 or not approaching
                        or eta>.38 or self.last_error is None or self.last_error>20
                        or not prior or abs(prior[0]-t-eta)>=.035
                        or abs(prior[1]-hit)>=self.radius*.55):
            status = "VERIFY"
        elif (prior and abs(prior[0]-t-eta)<.04 and abs(prior[1]-hit)<30
              and speed>100 and abs(eta-age-self.lead)<.025 and age<.06 and not self.consumed):
            status = "STRIKE"
            self.consumed = True
        hx,hy = (self.x,hit) if self.horizontal else (hit,self.y)
        return Estimate(status,point,float(t+eta),float(hx),float(rms),status=="STRIKE",float(hy))

    def step(self, frame, t, age=0):
        pts = self.candidates(frame)
        s = self.samples
        if s and (t <= s[-1][0] or t-s[-1][0] > .115):
            self.reset()
            s = self.samples
        if self.color=="pingpong" and pts:
            # The strongest shaded-ball proposal can be displayed while held.
            # Neither held nor ambiguous frames may seed a flight trajectory.
            x,y,area,_=pts[0]
            point=round(x),round(y)
            radius=round(math.sqrt(area/math.pi))
            if near_hand(frame,*point,radius):
                self.reset()
                self.ball=(*point,radius)
                return Estimate("HELD",point)
            if len(pts)>1:
                self.reset()
                return Estimate("AMBIGUOUS")
        if self.round_ball:
            result = self.toss(pts,t,age)
            if self.vertical_drop:
                if not self.ball:
                    self.drop = DropPreview()
                else:
                    self.drop.update(frame,t,self.ball,result.status)
                    if result.fire:
                        # Both independent windows must agree. No extrapolated
                        # template matches or HELD observations enter this fit.
                        cross=self.drop.confirmed_crossing(t,self.y)
                        if (cross is None or abs(t+cross[0]-result.impact)>.025
                                or abs(cross[1]-result.x)>self.radius*.4
                                or abs(cross[1]-self.x)+2*self.drop.arc.rms>self.radius
                                or abs(cross[0]-age-self.lead)>=.025):
                            result.fire=False
                            result.status="VERIFY"
                            self.consumed=False
                        else:
                            result.impact,result.x=t+cross[0],cross[1]
            return result
        if self.consumed:
            if not pts:
                self.reset()
            return Estimate("HOLD")
        if len(s) >= 2:
            dt = t-s[-1][0]
            v = np.subtract(s[-1][1:3], s[-2][1:3]) / (s[-1][0]-s[-2][0])
            expected = np.array(s[-1][1:3])+dt*v
        ranked = []
        for x, y, area in pts:
            if abs(x-self.x) > max(self.radius*3, 110) or y >= self.y:
                continue
            cost = abs(x-self.x)*.25 - min(14, math.sqrt(area))
            if s:
                delta = t-s[-1][0]
                if y < s[-1][2]-5 or y-s[-1][2] > 6500*delta+12:
                    continue
                cost += 10*abs(math.log(area/s[-1][3]))
                if len(s) >= 2:
                    d = math.dist(expected, (x, y))
                    if d > 24+850*dt:
                        continue
                    cost += d
                else:
                    cost += abs(x-s[-1][1])
            ranked.append((cost, x, y, area))
        if not ranked:
            self.last_prediction = None
            return Estimate("GAP" if s else "WAIT")
        ranked.sort()
        if len(ranked)>1 and ranked[1][0]-ranked[0][0] < 8:
            self.reset()
            return Estimate("AMBIGUOUS")
        _, x, y, area = ranked[0]
        s.append((t, x, y, area))
        point = (round(x), round(y))
        if len(s)<4 or t-s[0][0]<.035 or y-s[0][2]<24:
            return Estimate("TRACK", point)
        times, xs, ys, _ = np.array(s).T
        times -= t
        vx, x0 = np.polyfit(times, xs, 1)
        vy, y0 = np.polyfit(times, ys, 1)
        a = 0.
        # A short, noisy arc has poor curvature observability. Fall back to linear.
        if len(s)>=5 and -times[0] >= .067:
            quad = np.polyfit(times, ys, 2)
            if 0 < quad[0] < 9000:
                a, vy, y0 = quad
        rms = np.sqrt(np.mean((xs-x0-vx*times)**2+(ys-y0-vy*times-a*times**2)**2))
        if rms > 7 or vy < 100 or self.y <= y0:
            self.last_prediction = None
            return Estimate("UNSTABLE", point)
        dy = self.y-y0
        eta = 2*dy/(vy+math.sqrt(vy**2+4*a*dy))
        hit_x = x0+vx*eta
        prior = self.last_prediction
        self.last_prediction = (t+eta, hit_x)
        stable = prior and abs(prior[0]-t-eta)<.035 and abs(prior[1]-hit_x)<self.radius*.55
        wait = eta-self.lead-age
        if abs(hit_x-self.x)+2*rms > self.radius:
            state = "OUTSIDE"
        elif eta > .38 or not stable:
            state = "VERIFY"
        elif age > .06 or wait < -.027:
            state = "LATE"
        elif wait > min(.024, np.median(np.diff(times))*.65):
            state = "AIM"
        else:
            state = "STRIKE"
            self.consumed = True
        return Estimate(state, point, float(t+eta), float(hit_x), float(rms), state=="STRIKE")

