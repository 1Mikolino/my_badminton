"""现场向导。复用独立夹爪工具，与击球控制共享串口。"""
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import grip_racket as grip


def choose(prompt, options):
    while True:
        key = input(prompt+" [Q 退出] > ").strip().lower()
        if key == "q" or not key:
            raise RuntimeError("取消，未自动松爪或回位。")
        if key in options:
            return key
        print("请输入菜单中的选项。")


def record_path(hw):
    return ROOT/"artifacts"/("grip-"+str(hw["port"])+".json")


def release(mc, record):
    print("请先确认已停稳，使用支架托好拍子。不会自动松爪。")
    action = choose("1 松开取拍   2 保持原状   3 已取拍，仅恢复加力前的设定", "123")
    if action == "2":
        return
    # 'restore' requires a separate confirmation after removal.
    if action == "1":
        grip.run(mc, "open", record, input)
        if grip.snapshot(mc)<90:
            raise RuntimeError("未确认已张开，请检查现场。")
    if record.exists():
        print("先取下拍子，确认是原夹爪，再恢复原力矩。")
        grip.run(mc, "restore", record, input)


def grasp(mc, record):
    print("\n[1/6] 夹持。检查夹爪张开空间，支架托住拍柄，手和线缆远离夹口。")
    grip.run(mc, "status", record)
    while True:
        key = choose("1 张开后夹拍   2 已放好，直接夹紧   3 已夹好，保留当前开度", "123")
        if key == "1":
            grip.run(mc,"open",record,input)
        if key != "3":
            print("用支架将拍柄放进夹口，手离开后再确认闭合。")
            grip.run(mc,"grip",record,input)
        gap = grip.snapshot(mc)
        if gap in (0,100):
            print("开度在极限，无法判断是否空夹。检查拍柄后重试。")
            continue
        key = choose("1 已夹牢   2 再加紧一点（仅力控夹爪）   3 重夹", "123")
        if key == "3":
            continue
        if key == "2":
            if record.exists() or mc.is_torque_gripper()!=40:
                print("已有加力记录或不能确认力控，不追加力度。")
                continue
            grip.run(mc,"firm",record,input)
            gap = grip.snapshot(mc)
            if gap in (0,100):
                raise RuntimeError("开度异常，请检查有无空夹。")
        check_grip(mc,gap)
        return gap


def check_grip(mc, expected):
    value = grip.snapshot(mc)
    if value in (0,100) or abs(value-expected)>2:
        raise RuntimeError("夹爪开度改变，检查拍柄是否滑脱。停止后重新夹拍检查。")


def cardboard(spec, corner, confirm):
    # Unknown roll about the tool axis. Enclose both transverse directions.
    # All distances are bounds relative to the tip, not measured dimensions.
    rear = 50 if corner else 40
    forward = 110 if corner else 210
    radius = 220 if corner else 65
    print("原厂自适应夹爪，当前配置（毫米、克）", spec["gripper_xyz"], spec["gripper_g"])
    print(f"从指尖算，板子向手腕最多 {rear/10:g} cm，向外最多 {forward/10:g} cm，"
          f"离夹爪中心线最远 {radius/10:g} cm（含固定件）。")
    result = dict(spec, verified=False, paddle_rear_mm=rear,
                  paddle_xyz=[2*radius,2*radius,rear+forward], paddle_g=None)
    if corner:
        print("偏角方向未知，横向按 44 cm 的范围检查，可能大于工作区。仅预览，不挥拍。"
              "要试挥请先托住板子，按流程松爪，改夹 10 cm 短边正中。")
        return result
    while True:
        line = input("板子和固定件总重（克），不知道就回车只检查，Q 退出 > ").strip()
        if not line:
            return result
        if line.lower()=="q":
            raise RuntimeError("已取消")
        try:
            mass = float(line)
            if 0 < mass <= 250-float(spec["gripper_g"]):
                break
        except ValueError:
            pass
        print("请填实际克数，含夹爪总重不能超过 250 克。")
    confirm("请核对夹爪型号、重量及上述范围。短边正中夹牢，板子不滑、不弯折才确认。","SIZE")
    result.update(paddle_g=mass, verified=True)
    return result


def dimensions(spec, confirm):
    print("\n[2/6] 核对夹拍方式。10 × 20 cm 硬纸板可选预设，无需输入 XYZ。")
    mode = choose("1 原厂夹爪夹住 10 cm 短边正中，长边沿手指向外   2 像地图板那样夹角（仅检查）   3 自定义尺寸", "123")
    if mode != "3":
        return cardboard(spec, mode=="2", confirm)
    print("沿法兰轴为 Z，X、Y 包住最宽处，偏心请取距轴最远值的两倍。")
    print("默认值仅作示例。拍子 Z 是从指尖到最远端，重量含固定件。")
    spec = dict(spec)
    for name,label in (("gripper","夹爪"),("paddle","外露球拍")):
        xyz, grams = name+"_xyz", name+"_g"
        default = [*spec[xyz], spec[grams]]
        while True:
            line = input(f"{label} X Y Z（mm）重量（g），空格分隔，回车采用 {default}，Q 退出 > ").strip()
            if line.lower()=="q":
                raise RuntimeError("取消尺寸确认")
            try:
                vals = [float(v) for v in line.split()] if line else default
                if len(vals)==4 and np.isfinite(vals).all() and min(vals)>0:
                    spec[xyz],spec[grams] = vals[:3],vals[3]
                    break
            except ValueError:
                pass
            print("请输入四个正数。")
    confirm("确认拍柄已固定、尺寸覆盖实物且重量已核实。仅本次使用。","SIZE")
    spec["verified"] = True
    return spec


def require_enabled(hw,wait=True):
    # Do not write or override the shared hardware interlock.
    path = ROOT/"config/hardware.yaml"
    while True:
        current = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
        expected = dict(hw,allow_motion=current.get("allow_motion"))
        if current != expected:
            raise RuntimeError("硬件配置已改变，请重新启动并检查。")
        if current.get("allow_motion") is True:
            return current
        if not wait:
            raise PermissionError("运动权限已关闭，本轮停止。")
        print(f"机械臂运动开关关闭。确认现场安全后由操作员将 {path} 中 allow_motion 改为 true 并保存。")
        choose("1 重新读取配置，程序不会代改开关", "1")
