"""Offline V1 tests. Never opens a camera or serial port."""
from pathlib import Path
import json
import sys
import unittest
from unittest.mock import Mock, patch
from contextlib import ExitStack
import tempfile

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import play
from v1.vision import Flight
from v1 import arm


def flight(fps=30, v=900, a=0, lead=.12, x=320, gap=-1, age=0, reverse=False):
    f = Flight((320,360,45),lead)
    shots = []
    for i in range(36):
        t=(i-3)/fps
        img=np.full((480,640,3),36,np.uint8)
        if i>=3 and i!=gap:
            y=round(20+v*t+a*t*t)
            cv2.circle(img,(x,400-y if reverse else y),10,(235,235,235),-1)
            img=cv2.blur(img,(1,15))
        event=f.step(img,t,age)
        if event.fire:
            shots.append(event)
    return shots


class Vision(unittest.TestCase):
    def test_preview_drop_after_held_and_gap(self):
        preview=play.DropPreview()
        frame=np.zeros((640,480,3),np.uint8)
        for i,y in enumerate([185,185,185,197,212,239]):
            preview.update(frame,i*.032,(34,y,15),"HELD")
        self.assertTrue(preview.arc.valid)
        preview.update(frame,.192,None,"WAIT")
        preview.draw(frame,.192)
        self.assertTrue(frame.any())
        preview.update(frame,.88,None,"WAIT")
        self.assertIsNone(preview.arc)

    def test_local_recovery_is_short_and_visual_only(self):
        preview=play.DropPreview()
        for i in range(10):
            frame=np.full((640,480,3),50,np.uint8)
            y=80+3*i*i
            for j in range(-15,16):
                k=round(np.sqrt(225-j*j))
                frame[y+j,200-k:201+k]=[193-3*j,209-3*j,206-3*j]
            if i>=5:
                frame=cv2.blur(frame,(1,11))
            preview.update(frame,i*.032,(200,y,15) if i<5 else None,"HELD" if i<5 else "WAIT")
            if i==5:
                self.assertIsNotNone(preview.ball)
                self.assertLess(abs(preview.ball[1]-y),9)
        self.assertIsNone(preview.ball)

    def test_held_ball_against_light_wall(self):
        f=Flight((320,260,45),.12,"pingpong","left_to_right")
        wall=np.full((480,640,3),(221,235,230),np.uint8)
        y,x=np.ogrid[-20:21,-20:21]
        disk=x*x+y*y<=400
        for i in range(10):
            frame=wall.copy()
            u=120+i*14
            cv2.ellipse(frame,(u,300),(42,34),0,0,360,(115,123,162),-1)
            self.assertFalse(f.candidates(frame))
            roi=frame[240:281,u-20:u+21]
            shade=np.clip(np.array([205,222,217])-y[:,:,None]*2.6,0,255)
            roi[disk]=np.broadcast_to(shade,roi.shape)[disk]
            result=f.step(frame,i/30)
            self.assertEqual(result.status,"HELD")
            self.assertFalse(result.fire)
            self.assertLess(np.linalg.norm(np.subtract(result.point,(u,260))),8)
            self.assertFalse(f.samples)

    def test_horizontal_rejections(self):
        for reverse,offset in [(True,0),(False,100),(False,0)]:
            f=Flight((320,360,45),.12,"pingpong","left_to_right")
            shots=[]
            for j in range(20):
                x=600-j*20 if reverse else 30+j*20
                e=f.toss([(x,335+offset+.6*(j-8)**2,240,.8)],j/30,0)
                if e.fire:
                    shots.append(e)
            self.assertEqual(len(shots),int(not reverse and not offset))
            if shots:
                self.assertEqual(shots[0].x,320)
                self.assertLess(abs(shots[0].y-360),45)
    def test_sideways_arc(self):
        from v1.arc import overlay
        for direction in (1,-1):
            tracker = Flight((320,360,45),.12,"orange")
            errors = []
            for i in range(17):
                t = i/30 + .003*(i%2)
                frame = np.zeros((480,640,3),np.uint8)
                center = (round(320+direction*(t-.26)*800)+i%3-1,
                          round(85+4100*(t-.26)**2)+(-1)**i)
                if i!=7:
                    cv2.circle(frame,center,19,(0,130,255),-1)
                event = tracker.step(frame,t)
                self.assertEqual(overlay(frame,tracker,event,t,30).shape,frame.shape)
                if tracker.last_error is not None:
                    errors.append(tracker.last_error)
                if i==11:
                    self.assertAlmostEqual(event.impact,.26+np.sqrt(275/4100),delta=.012)
                    self.assertAlmostEqual(event.x,320+direction*800*np.sqrt(275/4100),delta=10)
                    self.assertLess(np.linalg.norm(tracker.arc.apex-[320,85]),5)
                    self.assertEqual(event.status,"OUTSIDE")
            self.assertGreaterEqual(len(errors),10)
            self.assertLess(np.median(errors),5)

    def test_orange_toss(self):
        tracker = Flight((320,360,45),.12,"orange")
        results = []
        for i in range(18):
            img = np.zeros((480,640,3),np.uint8)
            if i not in (6,7):
                cv2.ellipse(img,(320,60+5*(i-8)**2),(14,36 if abs(i-8)>4 else 15),
                            0,0,360,(0,130,255),-1)
            results.append(tracker.step(img,i/30))
        self.assertTrue(all(e.point for e in results[:6]))
        self.assertEqual([e.status for e in results[6:8]],["COAST","COAST"])
        shot, = [e for e in results if e.fire]
        self.assertAlmostEqual(shot.impact,(8+np.sqrt(60))/30,delta=.01)

    def test_kinematics(self):
        for fps,v,a,lead in [(30,900,0,.12),(60,2100,0,.07),(120,3400,0,.05),
                             (30,200,3200,.1),(60,250,3000,.12)]:
            with self.subTest(fps=fps,v=v):
                shot, = flight(fps,v,a,lead)
                self.assertAlmostEqual(shot.impact,680/(v+np.sqrt(v*v+4*a*340)),delta=.012)

    def test_gap(self):
        self.assertEqual(len(flight(gap=8)),1)

    def test_no_shot(self):
        for case in [dict(x=400),dict(reverse=True),dict(age=.1),dict(v=0),dict(v=3000)]:
            with self.subTest(case=case):
                self.assertFalse(flight(**case))

    def test_multiple(self):
        f=Flight((320,360,50),.1)
        for i in range(20):
            img=np.zeros((480,640,3),np.uint8)
            if i:
                for x in (297,343):
                    cv2.circle(img,(x,i*25),10,(200,200,200),-1)
            self.assertFalse(f.step(img,i/30).fire)


class Hardware(unittest.TestCase):
    def setUp(self):
        self.hw,self.spec=[yaml.safe_load((ROOT/f"config/{key}.yaml").read_text(encoding="utf-8-sig"))
                           for key in ("hardware","play")]
        self.hw["allow_motion"]=False
        self.spec.update(verified=False,gripper_xyz=[94,50,112],gripper_g=110,
                         paddle_xyz=[80,16,70],paddle_g=25,sweep_deg=6,speed=10)
        self.mc=Mock()
        self.mc.is_power_on.return_value=self.mc.is_all_servo_enable.return_value=1
        self.mc.is_moving.return_value=0
        self.q=[0,-80,110,20,70,110]  # synthetic fixture, no commands to hardware
        self.end=[6,*self.q[1:]]
        self.mc.get_angles.return_value=self.q

    def test_path(self):
        plan=arm.check_path(self.hw,self.spec,self.q)
        self.mc.get_coords.return_value=plan["flange"]+[0,0,0]
        self.assertEqual(arm.inspect_arm(self.mc,self.hw,self.spec)["end"],self.end)
        self.mc.send_angle.assert_not_called()

    def test_reject(self):
        for change in [dict(gripper_g=235),dict(paddle_xyz=[800,20,60]),
                       dict(speed=100),dict(sweep_deg=np.nan),dict(gripper_xyz=[250,250,200])]:
            with self.assertRaises(ValueError):
                arm.check_path(self.hw,{**self.spec,**change},self.q)
        with self.assertRaises(ValueError):
            arm.check_path(self.hw,self.spec,[0]*6)

    def test_disabled(self):
        for h,s in [(False,True),(True,False)]:
            with self.assertRaises(PermissionError):
                arm.move(self.mc,{**self.hw,"allow_motion":h},{**self.spec,"verified":s},self.q,self.end)
        self.assertFalse(self.mc.mock_calls)

    def test_abort_and_stop(self):
        self.hw["allow_motion"]=self.spec["verified"]=True
        with self.assertRaises(RuntimeError):
            arm.move(self.mc,self.hw,self.spec,self.q,self.end,lambda:True)
        self.mc.send_angle.assert_not_called()
        self.mc.get_angles.side_effect=[self.q,[24,*self.q[1:]]]
        with self.assertRaises(RuntimeError):
            arm.move(self.mc,self.hw,self.spec,self.q,self.end)
        self.mc.stop.assert_called_once()

    def test_dry_timeout_trace(self):
        self.hw["allow_motion"]=self.spec["verified"]=True
        self.mc.get_angles.side_effect=[self.q,[5.63,*self.q[1:]]]
        self.mc.is_moving.side_effect=[0,1]
        with tempfile.TemporaryDirectory() as folder, patch.object(play,"OUT",Path(folder)), patch.object(
                play,"confirm"), patch("time.perf_counter",side_effect=[0,0,0,0,.1,3.1]):
            with self.assertRaisesRegex(RuntimeError,"空挥去程.*仍反馈运动中"):
                play.exercise(self.mc,self.hw,self.spec,dict(start=self.q,end=self.end))
            trace=json.loads(next(Path(folder).glob("dry-*.json")).read_text(encoding="utf8"))
            self.assertEqual(trace["outbound"][0]["moving"],1)
            self.assertEqual(trace["returning"],[])
            self.mc.stop.assert_called_once()
            self.mc.send_angle.assert_called_once()

    def test_late_stop_only_in_target_band(self):
        self.hw["allow_motion"]=self.spec["verified"]=True
        self.mc.get_angles.side_effect=[self.q,self.end,self.end]
        self.mc.is_moving.side_effect=[0,1,0]
        with patch("time.perf_counter",side_effect=[0,0,.01,.13,2.55,2.57,2.58]):
            self.assertEqual(arm.move(self.mc,self.hw,self.spec,self.q,self.end),130.)
        self.mc.send_angle.assert_called_once()
        self.mc.stop.assert_not_called()

    def test_late_stop_drift(self):
        self.hw["allow_motion"]=self.spec["verified"]=True
        self.mc.get_angles.side_effect=[self.q,self.end,[6,-80,110,18,70,110]]
        self.mc.is_moving.side_effect=[0,1]
        with patch("time.perf_counter",side_effect=[0,0,.01,.13,2.55,2.57]):
            with self.assertRaisesRegex(RuntimeError,"J4"):
                arm.move(self.mc,self.hw,self.spec,self.q,self.end)
        self.mc.stop.assert_called_once()

    def test_delayed_drift_cancels_return(self):
        self.hw["allow_motion"]=self.spec["verified"]=True
        self.mc.get_angles.side_effect=[self.q,self.end,self.end,[6,-80,110,16.4,70,110]]
        with tempfile.TemporaryDirectory() as folder, patch.object(play,"OUT",Path(folder)), patch.object(
                play,"confirm"), patch("time.sleep"):
            with self.assertRaisesRegex(RuntimeError,"回位前检查.*J4"):
                play.exercise(self.mc,self.hw,self.spec,dict(start=self.q,end=self.end))
            trace=json.loads(next(Path(folder).glob("dry-*.json")).read_text(encoding="utf8"))
            self.assertEqual(len(trace["before_return"]),2)
            self.assertFalse(trace["returning"])
            self.mc.send_angle.assert_called_once()

    def test_drift_after_return_is_not_success(self):
        self.hw["allow_motion"]=self.spec["verified"]=True
        self.mc.get_angles.side_effect=[self.q]+[self.end]*5+[self.q,self.q,[0,-80,110,20,68.86,110]]
        with tempfile.TemporaryDirectory() as folder, patch.object(play,"OUT",Path(folder)), patch.object(
                play,"confirm"), patch("time.sleep"):
            with self.assertRaisesRegex(RuntimeError,"回位后检查.*J5"):
                play.exercise(self.mc,self.hw,self.spec,dict(start=self.q,end=self.end))
            self.assertEqual(self.mc.send_angle.call_count,2)

    def test_drift_stop_order(self):
        self.hw["allow_motion"]=self.spec["verified"]=True
        first=[5.54,-80,110,20,68.86,110]
        stopped=[5.54,-80,110,16.4,68.86,110]
        self.mc.get_angles.side_effect=[self.q,first,stopped,stopped,stopped]
        self.mc.get_encoders.return_value=[2000]*6
        diag,rows={},[]
        with patch("time.sleep"), self.assertRaisesRegex(RuntimeError,"J5"):
            arm.move(self.mc,self.hw,self.spec,self.q,self.end,samples=rows,diagnostic=diag)
        self.assertEqual(rows[0]["delta_deg"][3:5],[0,-1.14])
        self.assertEqual(diag["after_stop"][0]["delta_deg"][3:5],[-3.6,-1.14])
        calls=[c[0] for c in self.mc.mock_calls]
        self.assertEqual(calls[calls.index("send_angle"):][:4],["send_angle","get_angles","stop","is_moving"])
        self.mc.send_angle.assert_called_once()

    def test_only_joint_one(self):
        self.hw["allow_motion"]=self.spec["verified"]=True
        self.mc.get_angles.side_effect=[self.q,self.end,self.end,self.q]
        arm.move(self.mc,self.hw,self.spec,self.q,self.end)
        arm.move(self.mc,self.hw,self.spec,self.end,self.q)
        self.assertEqual([c.args for c in self.mc.send_angle.call_args_list],[(1,6.,10),(1,0.,10)])

    def test_full_loop_fake_devices(self):
        # No camera, serial port or GUI. Use the actual CLI orchestration and HAL.
        self.hw["allow_motion"]=self.spec["verified"]=True
        plan=arm.check_path(self.hw,self.spec,self.q)
        self.mc.get_coords.return_value=plan["flange"]+[0,0,0]
        self.mc.get_angles.side_effect=[self.q,self.q]+([self.q]+[self.end]*5+[self.q]*4)*2
        clock=[10.]
        def command(*args,**kwargs):
            clock[0]+=.085
        self.mc.send_angle.side_effect=command
        class Camera:
            done=False
            def __iter__(self):
                for stamp,frame in play.stream.demo():
                    clock[0]=10+stamp
                    yield clock[0],frame
            def close(self):
                pass
        with ExitStack() as ctx:
            ctx.enter_context(patch.object(play,"OUT",Path(ctx.enter_context(tempfile.TemporaryDirectory()))))
            ctx.enter_context(patch.object(play.stream,"Camera",return_value=Camera()))
            ctx.enter_context(patch("hal.real_backend.RealBackend._open",return_value=self.mc))
            ctx.enter_context(patch.object(play,"confirm"))
            ctx.enter_context(patch.object(play.time,"perf_counter",side_effect=lambda:clock[0]))
            ctx.enter_context(patch.object(sys,"argv",["play","--mode","real"]))
            for key in ("imshow","namedWindow","destroyAllWindows","setMouseCallback"):
                ctx.enter_context(patch.object(cv2,key))
            ctx.enter_context(patch.object(cv2,"getWindowProperty",return_value=1))
            ctx.enter_context(patch.object(cv2,"waitKey",side_effect=lambda n:ord("a") if clock[0]==10 else -1))
            stats=play.run(play.options(),self.hw,{**self.spec,"camera_delay_ms":35},ctx)
            self.assertEqual(stats["STRIKE"],1)
            self.assertEqual([c.args[1] for c in self.mc.send_angle.call_args_list],[6.,0.,6.,0.])


if __name__=="__main__":
    unittest.main(verbosity=2)

