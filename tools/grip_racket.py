"""拍柄夹持工具，仅写夹爪，不发机械臂关节指令。"""
import argparse
import json
import sys
import time

from gripper import ROOT, load_yaml, open_arm, read_value


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def snapshot(mc):
    require(mc.is_power_on() == 1 and mc.is_moving() == 0, "机械臂未上电、正在运动或无应答")
    require(mc.is_gripper_moving() == 0, "夹爪正在运动或无应答")
    gap = read_value(mc)
    require(type(gap) is int, "无法读取夹爪开度")
    return gap


def torque(mc):
    require(mc.is_torque_gripper() == 40, "未确认力控夹爪，取消加力")
    n = mc.get_HTS_gripper_torque()
    require(type(n) is int and 150 <= n <= 980, "无法确认 HTS 力矩设定值")
    return n


def write_torque(mc, n):
    require(mc.set_HTS_gripper_torque(n) == 1 and torque(mc) == n,
            "写入或读回失败，未继续夹紧。检查状态，必要时运行 restore")


def confirm_word(message, word, ask):
    while True:
        answer = ask(f"{message} 输入 {word} 确认（不分大小写，Q 或回车取消）> ").strip().casefold()
        if answer in ("", "q"):
            raise RuntimeError("已取消")
        if answer == word.casefold():
            return
        print("确认词不匹配，请重新输入。")


def run(mc, action, record, ask=input):
    gap = snapshot(mc)
    print(f"当前开度 {gap}/100。0 为全闭，100 为全开。")
    if action == "status":
        if mc.is_torque_gripper() == 40:
            print("HTS 力矩设定值", mc.get_HTS_gripper_torque())
        if record.exists():
            print("有上次加力记录，松开后请运行 restore")
        return
    if action == "firm":
        require(0 < gap < 100, "请先用 grip 夹住拍柄，检查有无空夹")
        require(not record.exists(), "已有加力记录，禁止连续叠加。结束后先松开再 restore")
        before = torque(mc)
        after = min(980, before + min(20, before//20))
        require(after > before, "已达到设定上限")
        print(f"仅在拍柄已夹住时使用。HTS 设定值 {before} → {after}，然后重新力控闭合。")
    elif action == "restore":
        require(record.exists(), "没有待恢复的设定")
        saved = json.loads(record.read_text())
        before, after = saved["raised"], saved["original"]
        require(type(after) is int and 150 <= after < before <= 980 and before-after <= 20,
                "记录异常")
        current = torque(mc)
        require(current in (before,after), "当前扭矩不匹配，检查是否更换夹爪")
        print(f"确认已取下拍柄，恢复设定值 {after}")
    else:
        print("张开夹爪" if action == "open" else "慢速闭合夹住拍柄")
    confirm_word("请用支架托住拍子，手离开夹口。", action.upper(), ask)
    require(abs(snapshot(mc)-gap) <= 1, "开度发生变化，请重新检查")
    if action == "restore":
        require(torque(mc) == current, "设定值已变化")
        if current != after:
            write_torque(mc, after)
        record.unlink()
        print("原设定已恢复")
        return
    if action == "firm":
        require(torque(mc) == before, "设定值已变化")
        record.parent.mkdir(parents=True, exist_ok=True)
        with record.open("x") as f:
            json.dump(dict(original=before,raised=after),f)
        write_torque(mc, after)
        print("已加力。取下拍柄后运行 restore 恢复原值。")
        mc.set_gripper_state(1, 20, 1, 1)
    else:
        mc.set_gripper_state(0 if action=="open" else 1, 20)
    deadline = time.monotonic()+6
    stable = 0
    previous = None
    while time.monotonic() < deadline:
        time.sleep(.2)
        moving = mc.is_gripper_moving()
        value = read_value(mc)
        require(moving in (0,1) and type(value) is int, "夹爪反馈丢失，请检查设备")
        stable = stable+1 if moving==0 and previous==value else 0
        previous = value
        if stable >= 2:
            print(f"停止后开度 {value}/100。开度不能证明已夹牢。")
            if action != "open" and value in (0,100):
                print("可能空夹或未闭合，请重新检查。")
            if action == "open" and record.exists():
                print("取下拍柄后运行 restore 恢复原值。")
            return
    raise RuntimeError("未确认夹爪停止，请检查设备，不要挥拍")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", default="status",
                        choices=["status","open","grip","firm","restore"])
    args = parser.parse_args()
    if args.action != "status" and not sys.stdin.isatty():
        sys.exit("动作需要交互式终端确认")
    cfg = load_yaml(ROOT/"config/hardware.yaml")
    mc = open_arm(cfg)
    try:
        run(mc,args.action,ROOT/"artifacts"/("grip-"+str(cfg["port"])+".json"))
    finally:
        mc.close()


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, EOFError, ValueError) as exc:
        sys.exit(f"停止：{exc}")
