"""No hardware needed."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock,patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from grip_racket import run


class Grip(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)/"test.json"
        self.mc=Mock()
        self.mc.is_power_on.return_value=1
        self.mc.is_moving.return_value=self.mc.is_gripper_moving.return_value=0
        self.mc.get_gripper_value.return_value=30
        self.mc.is_torque_gripper.return_value=40
        self.mc.get_HTS_gripper_torque.return_value=500
        def write(n):
            self.mc.get_HTS_gripper_torque.return_value=n
            return 1
        self.mc.set_HTS_gripper_torque.side_effect=write

    def act(self,name):
        with patch("grip_racket.time.sleep"):
            run(self.mc,name,self.path,lambda _:name.upper())

    def test_cycle(self):
        for name in ("open","grip","firm"):
            self.act(name)
        self.assertEqual(self.mc.get_HTS_gripper_torque(),520)
        self.mc.set_gripper_state.assert_called_with(1,20,1,1)
        with self.assertRaises(RuntimeError):
            self.act("firm")
        self.act("open")
        self.act("restore")
        self.assertEqual(self.mc.get_HTS_gripper_torque(),500)
        self.assertFalse(self.path.exists())
        self.mc.send_angles.assert_not_called()
        self.mc.send_angle.assert_not_called()

    def test_errors(self):
        for n in [-1,980,None]:
            self.mc.get_HTS_gripper_torque.return_value=n
            with self.assertRaises(RuntimeError):
                self.act("firm")
        self.mc.is_torque_gripper.return_value=9
        with self.assertRaises(RuntimeError):
            self.act("firm")
        self.mc.set_HTS_gripper_torque.assert_not_called()
        self.mc.set_gripper_state.assert_not_called()

    def test_readback(self):
        self.mc.set_HTS_gripper_torque.side_effect=lambda n:1
        with self.assertRaises(RuntimeError):
            self.act("firm")
        self.mc.set_gripper_state.assert_not_called()
        self.act("restore")

    def test_cancel(self):
        with self.assertRaises(RuntimeError):
            run(self.mc,"firm",self.path,lambda _:"")
        self.mc.set_HTS_gripper_torque.assert_not_called()
        self.mc.set_gripper_state.assert_not_called()

if __name__=="__main__":
    unittest.main()
