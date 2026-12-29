"""Full guided workflow, synthetic camera and stub serial; no real devices."""
from contextlib import ExitStack
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
import yaml

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import play
from v1 import guide


class Guided(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        folder = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        (folder/"config").mkdir()
        self.hw,self.spec = [yaml.safe_load((play.ROOT/f"config/{n}.yaml").read_text(encoding="utf-8-sig"))
                              for n in ("hardware","play")]
        self.hw["allow_motion"]=True
        self.spec.update(guide_rotate=0,pingpong_feed="down")
        stack.enter_context(patch("play.stream.camera_index",side_effect={"USB Camera":0,"HD Webcam":1}.__getitem__))
        self.spec.update(gripper_xyz=[94,50,112],gripper_g=110,
                         paddle_xyz=[80,16,70],paddle_g=25,sweep_deg=6,speed=10,camera_delay_ms=35)
        (folder/"config/hardware.yaml").write_text(yaml.safe_dump(self.hw))
        self.mc=mc=Mock()
        mc.is_power_on.return_value=mc.is_all_servo_enable.return_value=1
        mc.is_moving.return_value=mc.is_gripper_moving.return_value=0
        mc.get_gripper_value.return_value=30
        mc.is_torque_gripper.return_value=40
        mc.get_HTS_gripper_torque.return_value=500
        def torque(n):
            mc.get_HTS_gripper_torque.return_value=n
            return 1
        mc.set_HTS_gripper_torque.side_effect=torque
        def grip(flag,*rest):
            mc.get_gripper_value.return_value=100 if flag==0 else 30
        mc.set_gripper_state.side_effect=grip
        q=[-108,31,40,-71,30,79]  # Moving links also fit the workspace.
        mc.get_angles.return_value=q
        mc.get_coords.return_value=play.arm.check_path(self.hw,self.spec,q)["flange"]+[0]*3
        clock=[10.]
        def command(j,angle,*a,**kw):
            mc.get_angles.return_value=[angle,*q[1:]]
            clock[0]+=.085
        mc.send_angle.side_effect=command
        self.source = play.stream.demo
        owner = self
        class Camera:
            done=False
            history=[]
            def __init__(self,*args):
                pass
            def __iter__(self):
                for i,(stamp,frame) in enumerate(owner.source()):
                    clock[0]=10+stamp
                    if i==1:
                        mouse.call_args.args[1](cv2.EVENT_LBUTTONDOWN,320,360,None,None)
                    yield clock[0],frame
            def close(self):
                pass
        def mock(target,**kwargs):
            return stack.enter_context(patch(target,**kwargs))
        mock("serial.tools.list_ports.comports",return_value=[Mock(device=self.hw["port"])])
        mock("hal.real_backend.RealBackend._open",return_value=mc)
        mock("sys.stdin.isatty",return_value=True)
        mock("sys.argv",new=["play","--mode","guide"])
        mock("play.OUT",new=folder/"output")
        mock("v1.guide.ROOT",new=folder)
        mock("play.stream.Camera",new=Camera)
        mock("time.perf_counter",side_effect=lambda:clock[0])
        mock("time.sleep")
        for key in ("imshow","namedWindow","destroyAllWindows"):
            mock("cv2."+key)
        mouse=mock("cv2.setMouseCallback")
        mock("cv2.getWindowProperty",return_value=1)
        mock("cv2.waitKey",side_effect=lambda n:32 if n==0 else ord("a") if 10.09<clock[0]<10.11 else -1)
        self.args=play.options()

    def test_end_to_end(self):
        answers=["1","1","opne","open","grip","2","Firm","3","","","size","dry","live","1","OPEN","restore"]
        with patch("builtins.input",side_effect=answers):
            play.guided(self.args,self.hw,self.spec)
        self.assertEqual([c.args[1] for c in self.mc.send_angle.call_args_list],[-102,-108,-102,-108])
        self.assertEqual([c.args[0] for c in self.mc.set_gripper_state.call_args_list],[0,1,1,0])
        self.assertEqual(self.mc.get_HTS_gripper_torque(),500)
        self.assertFalse(guide.record_path(self.hw).exists())
        self.mc.close.assert_called_once()

    def test_interlock(self):
        path=guide.ROOT/"config/hardware.yaml"
        path.write_text(yaml.safe_dump(dict(self.hw,allow_motion=False)))
        with patch("builtins.input",side_effect=["1","3","1","3","","","SIZE","q"]):
            with self.assertRaises(RuntimeError):
                play.guided(self.args,self.hw,self.spec)
        self.mc.send_angle.assert_not_called()
        self.mc.set_gripper_state.assert_not_called()

    def play_pingpong(self, x, extra=False):
        def camera():
            for i in range(32):
                frame=np.full((480,640,3),35,np.uint8)
                cv2.circle(frame,(100,100),20,(250,250,250),-1)
                j=i-8
                if 0<=j<=16 and j!=7:
                    y=60+5*(j-8)**2
                    cv2.circle(frame,(x+3*(j-12),y),12,(240,240,240),-1)
                    if extra:
                        cv2.circle(frame,(x+100,y),12,(240,240,240),-1)
                yield i/30,frame
        self.source=camera
        with patch("builtins.input",side_effect=["4","3","1","3","","","SIZE","DRY","LIVE","2"]):
            play.guided(self.args,self.hw,self.spec)
        self.assertEqual(self.args.color,"pingpong")
        return [c.args[1] for c in self.mc.send_angle.call_args_list]

    def test_white_ball_arc_to_arm(self):
        self.assertEqual(self.play_pingpong(310),[-102,-108,-102,-108])
        log=next(play.OUT.glob("*.jsonl")).read_text()
        self.assertIn('"gravity_px_s2"',log)
        self.assertIn('"status": "COAST"',log)
        self.assertIn('"motion": "return_complete"',log)

    def test_drop_out_of_range_before_grip(self):
        self.mc.get_coords.return_value=[44.8,-45,421.1,13.05,-73.2,-169.04]
        with patch("builtins.input",side_effect=["6","r","q"]),self.assertRaises(RuntimeError):
            play.guided(self.args,self.hw,self.spec)
        self.assertEqual(self.mc.get_coords.call_count,2)
        self.mc.set_gripper_state.assert_not_called()
        self.mc.send_angle.assert_not_called()

    def test_drop_guide(self):
        def camera():
            for i in range(28):
                frame=np.full((480,640,3),35,np.uint8)
                j=i-7
                if 0<=j<=15:
                    cv2.circle(frame,(320,60+round(1.5*j*j)),14,(240,240,240),-1)
                yield i/30,frame
        self.source=camera
        with patch("builtins.input",side_effect=["6","3","1","3","","","SIZE","DRY","LIVE","2"]):
            play.guided(self.args,self.hw,self.spec)
        self.assertEqual(self.args.feed,"drop")
        self.assertEqual([c.args[1] for c in self.mc.send_angle.call_args_list],[-102,-108,-102,-108])

    def test_white_ball_outside_only_dry(self):
        self.assertEqual(self.play_pingpong(480),[-102,-108])

    def test_white_ball_ambiguous_only_dry(self):
        self.assertEqual(self.play_pingpong(310,True),[-102,-108])

    def test_cardboard_preview(self):
        for steps in (["2"],["1",""]):
            with patch("builtins.input",side_effect=["1","3","1",*steps,"2"]), patch(
                    "play.arm.inspect_arm",return_value={"clearance_mm":12}) as inspect:
                play.guided(self.args,self.hw,self.spec)
                spec = inspect.call_args.args[2]
                self.assertFalse(spec["verified"])
                self.assertIsNone(spec["paddle_g"])
                self.assertGreater(spec["paddle_rear_mm"],0)
                self.mc.send_angle.assert_not_called()

    def test_cardboard_weight(self):
        with patch("builtins.input",side_effect=["1","nan","141","18","size"]):
            spec = guide.dimensions(self.spec,play.confirm)
        self.assertTrue(spec["verified"])
        self.assertEqual(spec["paddle_g"],18)
        self.assertEqual(spec["paddle_xyz"],[130,130,250])
        hw = dict(self.hw,workspace=dict(self.hw["workspace"],**{
            f"{axis}_{bound}":value for axis in "xyz" for bound,value in (("min",-800),("max",800))}))
        q = self.mc.get_angles()
        plan = play.arm.check_path(hw,spec,q)
        original = play.arm.check_path(hw,dict(spec,paddle_rear_mm=0),q)
        self.assertAlmostEqual(np.linalg.norm(np.subtract(plan["path_mm"][0],original["path_mm"][0])),40,delta=.02)

    def test_slip(self):
        with self.assertRaises(RuntimeError):
            guide.check_grip(self.mc,40)

    def setup_near_edge(self):
        self.spec["guide_site"]="bounded"
        self.mc.get_angles.return_value=[-100,31,40,-71,30,79]
        model=play.arm.tool_model(self.hw,self.spec)
        def coords():
            pose=np.array(self.mc.get_angles.return_value)
            return play.arm.check_samples(self.hw,model,pose[None])["flange"]+[0]*3
        self.mc.get_coords.side_effect=coords
        return ["1","3","1","3","","","size"]

    def test_prepare_to_live(self):
        answers=self.setup_near_edge()+["ready","dry","live","2"]
        with patch("builtins.input",side_effect=answers):
            play.guided(self.args,self.hw,self.spec)
        commands=self.mc.send_angle.call_args_list
        self.assertEqual(commands[0].args,(1,-102.,5))
        self.assertEqual([c.args[1] for c in commands[1:]],[-96,-102,-96,-102])
        self.assertTrue((play.OUT/"ready-1.png").is_file())

    def test_cancel_before_ready(self):
        answers=self.setup_near_edge()+["q"]
        with patch("builtins.input",side_effect=answers),self.assertRaises(RuntimeError):
            play.guided(self.args,self.hw,self.spec)
        self.mc.send_angle.assert_not_called()

    def test_reported_start_rejected(self):
        self.mc.get_angles.return_value=[-169.36,.26,6.94,2.46,12.12,-75.67]
        self.mc.get_coords.return_value=[-28.4,49.4,418.3,0,0,0]
        with patch("builtins.input",side_effect=["4","3","1","1","20","SIZE"]),self.assertRaises(ValueError) as err:
            play.guided(self.args,self.hw,self.spec)
        self.assertIn("J1",str(err.exception))
        self.assertIn("418.3",str(err.exception))
        self.mc.send_angle.assert_not_called()

    def test_open_table_cardboard(self):
        spec = dict(self.spec,paddle_rear_mm=40,paddle_xyz=[130,130,250],paddle_g=20)
        with self.assertRaises(ValueError):
            play.arm.check_path(self.hw,spec,[0]*6)
        model = play.arm.tool_model(self.hw,dict(spec,open_table=True))
        plan = play.arm.check_samples(self.hw,model,play.arm.stroke([0]*6,spec))
        self.assertGreater(plan["flange"][2],405)
        self.assertGreater(plan["path_mm"][30][0],100)
        with self.assertRaisesRegex(ValueError,"桌面"):
            play.arm.check_site(self.hw,model,{"flange":[[0,0,200]],"paddle":[[300,0,3]]},8)
        with self.assertRaisesRegex(ValueError,"SDK"):
            play.arm.check_site(self.hw,model,{"flange":[[0,0,418.3]]},8)

    def test_open_table_guided(self):
        self.mc.get_angles.return_value=[0]*6
        self.mc.get_coords.return_value=[48.6,-64.62,411.14,0,0,0]
        with patch("builtins.input",side_effect=["1","3","1","1","20","SIZE","q"]),self.assertRaisesRegex(RuntimeError,"已取消"):
            play.guided(self.args,self.hw,self.spec)
        self.mc.send_angle.assert_not_called()
        self.assertTrue((play.OUT/"check.json").exists())

    def test_clearance_retry_releases_port(self):
        self.mc.get_angles.return_value=[1.14,-36.29,81.21,-55.54,112.76,-90.08]
        self.mc.get_coords.return_value=[-5.4,-21.4,365.1,-67.05,-79.44,.95]
        answers=iter(["1","3","1","1","20","size","r","q"])
        def answer(prompt):
            value=next(answers)
            if value=="r":
                self.assertIn("复查起点",prompt)
                self.assertTrue((play.OUT/"candidate-only.png").exists())
                self.mc.close.assert_called_once()
                self.mc.get_angles.return_value=[0]*6
                self.mc.get_coords.return_value=[48.6,-64.62,411.14,0,0,0]
            if value=="q":
                self.assertIn("DRY",prompt)
            return value
        with patch("builtins.input",side_effect=answer),self.assertRaisesRegex(RuntimeError,"已取消"):
            play.guided(self.args,self.hw,self.spec)
        self.assertEqual(self.mc.close.call_count,2)
        self.mc.send_angle.assert_not_called()
        self.mc.set_gripper_state.assert_not_called()

    def test_ready_slip(self):
        answers=iter(self.setup_near_edge()+["ready"])
        def ask(prompt):
            if "READY" in prompt:
                self.mc.get_gripper_value.return_value=75
            return next(answers)
        with patch("builtins.input",side_effect=ask),self.assertRaisesRegex(RuntimeError,"滑脱"):
            play.guided(self.args,self.hw,self.spec)
        self.mc.send_angle.assert_not_called()

    def test_unexpected_joint_on_ready(self):
        answers=self.setup_near_edge()+["ready"]
        def drift(*args,**kwargs):
            self.mc.get_angles.return_value=[-101,35,40,-71,30,79]
        self.mc.send_angle.side_effect=drift
        with patch("builtins.input",side_effect=answers),self.assertRaisesRegex(RuntimeError,"偏离"):
            play.guided(self.args,self.hw,self.spec)
        self.mc.stop.assert_called_once()
        self.mc.send_angle.assert_called_once()

    def test_recovery_only(self):
        with patch("builtins.input",side_effect=["2","1","OPEN"]):
            play.guided(self.args,self.hw,self.spec)
        self.mc.send_angle.assert_not_called()
        self.mc.set_gripper_state.assert_called_once_with(0,20)

    def test_unloaded_offline_only(self):
        import json
        play.OUT.mkdir()
        pose = [12.39,3.77,.26,-19.33,85.6,-91.23]
        rows = [dict(name="get_angles",value=pose)]*3
        (play.OUT/"read-only-1.json").write_text(json.dumps(rows))
        with patch("builtins.input",side_effect=["7","q"]),patch("hal.real_backend.RealBackend._open") as connect:
            play.guided(self.args,self.hw,self.spec)
        connect.assert_not_called()
        self.assertFalse(self.mc.mock_calls)
        report=json.loads((play.OUT/"unloaded-simulation.json").read_text())
        self.assertTrue(report["completed"])
        self.assertTrue(report["simulation_only"])
        self.assertEqual(report["tool_threshold_mm"],4)
        self.assertEqual(report["sweep_deg"],30)
        self.assertFalse(report["legs"]["prepare"]["pass_original_gap"])
        self.assertAlmostEqual(report["legs"]["outbound"]["seconds"],1.6)
        self.assertLess(max(report["legs"]["return"]["end_error_deg"]),.6)
        self.assertEqual(self.spec["sweep_deg"],6)
        model=play.arm.tool_model(self.hw,dict(self.spec,open_table=True),gripper_only=True)
        self.assertEqual(model[0].ngeom,8)
        with self.assertRaises(play.arm.ToolClearanceError):
            play.arm.check_samples(self.hw,model,[pose])

    def test_unloaded_capture_reads_only(self):
        from v1.unloaded import last_observation
        with patch("builtins.input",side_effect=["8","r","q"]),patch("v1.unloaded.run_offline") as simulate:
            play.guided(self.args,self.hw,self.spec)
        self.mc.close.assert_called_once()
        simulate.assert_called_once()
        _,q=last_observation(play.OUT,simulate.call_args.kwargs["record"])
        np.testing.assert_allclose(q,self.mc.get_angles.return_value)
        self.assertTrue(all(c[0] in {"get_angles","get_coords","is_power_on","is_moving",
                                     "is_all_servo_enable","close"} for c in self.mc.mock_calls))

    def test_unloaded_no_port_no_fallback(self):
        with patch("builtins.input",side_effect=["8","q"]),patch(
                "serial.tools.list_ports.comports",return_value=[]),patch("v1.unloaded.run_offline") as simulate:
            play.guided(self.args,self.hw,self.spec)
        simulate.assert_not_called()
        self.assertFalse(self.mc.mock_calls)

    def test_orange_returns_without_hardware(self):
        with patch("builtins.input",side_effect=["3","3","q"]), patch(
                "play.run",side_effect=[RuntimeError("busy"),None]) as run:
            play.guided(self.args,self.hw,self.spec)
        self.assertEqual(run.call_count,2)
        preview=run.call_args.args[0]
        self.assertEqual((preview.mode,preview.index,preview.color,preview.fps,preview.record),
                         ("vision",1,"orange",30,False))
        self.assertEqual((self.args.mode,self.args.index,self.args.color),("guide",None,"white"))
        self.assertFalse(self.mc.mock_calls)

    def test_horizontal_usb(self):
        self.spec.update(guide_rotate=90,pingpong_feed="left_to_right")
        def camera():
            for i in range(32):
                frame=np.full((640,480,3),34,np.uint8)
                if 7<=i<=25:
                    j=i-7
                    cv2.circle(frame,(30+20*j,335+round(.6*(j-8)**2)),10,(244,244,244),-1)
                yield i/30,np.ascontiguousarray(np.rot90(frame,-1))
        self.source=camera
        with patch("builtins.input",side_effect=["4","3","1","3","","","SIZE","DRY","LIVE","2"]):
            play.guided(self.args,self.hw,self.spec)
        self.assertEqual((self.args.index,self.args.rotate),(0,90))
        self.assertEqual(self.mc.send_angle.call_count,4)


if __name__=="__main__":
    unittest.main(verbosity=2)
