"""Local preparation planner. Every edge is a separately checked single-axis move."""
import time
import cv2
import numpy as np
from . import arm, guide

SPEED = 5
TOL = .35


class StartClearanceError(ValueError):
    """Only raised before the first motion, never while executing a route."""

    def __init__(self,message,pose):
        super().__init__(message)
        self.pose = pose.copy()


def segment(start, end):
    delta = np.abs(end-start)
    if np.count_nonzero(delta) != 1 or not .5 <= delta.max() <= 8.01:
        raise ValueError("就位仅允许单轴小步调整")
    return np.linspace(start,end,int(np.ceil(delta.max()/.1))+1)


def observe(mc, hw, model, expected=None):
    q = arm.read_pose(mc)
    xyz = arm.vector(mc.get_coords(),6)[:3]
    print("实测关节角",q,"法兰坐标 mm",xyz)
    if expected is not None and np.max(abs(q-expected)) > TOL:
        raise RuntimeError("实际位置与预演不符，请重新检查")
    issues = []
    try:
        arm.check_site(hw,model,{"flange":[xyz]},arm.site_margin(hw))
    except ValueError as exc:
        issues.append(str(exc))
    try:
        state = arm.check_samples(hw,model,q[None],links=True)
        if np.linalg.norm(xyz-state["flange"]) > 5:
            issues.append("法兰反馈与仿真相差超过 5 mm，请核实工具、基座和机型")
    except arm.ToolClearanceError as exc:
        if not issues and expected is None and np.max(abs(arm.read_pose(mc)-q)) <= TOL:
            raise StartClearanceError(str(exc),q) from exc
        issues.append(str(exc))
    except ValueError as exc:
        issues.append(str(exc))
    if issues:
        raise ValueError("当前姿势不能作为自动就位起点。请按设备操作规程恢复到工作区内再重新检查。\n"+"\n".join(issues))
    if np.max(abs(arm.read_pose(mc)-q)) > TOL:
        raise RuntimeError("机械臂未保持静止")
    return q


def search(hw, spec, model, q):
    # Try the current pose, then one axis, then two different axes.
    def check(poses):
        return arm.check_samples(hw,model,poses,links=True)
    try:
        check(arm.stroke(q,spec))
        return [q]
    except ValueError as exc:
        print("当前姿势不能直接挥拍，搜索附近姿势。原因",exc)
    moves = [s*step*axis for step in (2,4,6,8) for axis in np.eye(6) for s in (-1,1)]
    frontier = [[q]]
    for depth in range(2):
        following = []
        for route in frontier:
            start = route[-1]
            for step in moves:
                if depth and np.dot(start-q,step):
                    continue
                end = start+step
                poses = arm.stroke(end,spec)
                try:
                    check(end[None])
                except ValueError:
                    continue
                if not depth:
                    following.append([q,end])
                try:
                    check(poses[::30])
                    candidate = route+[end]
                    for a,b in zip(candidate,candidate[1:]):
                        check(segment(a,b))
                    check(poses)
                    return candidate
                except ValueError:
                    continue
        frontier = following
    raise ValueError("附近未找到可通过就位和挥拍检查的姿势。未移动，请检查工具尺寸、周边净空和起点。")


def low_speed(mc, start, end):
    segment(start,end)
    axis = int(np.argmax(abs(end-start)))
    if np.max(abs(arm.read_pose(mc)-start)) > TOL:
        raise RuntimeError("发送前姿势改变")
    t0 = time.monotonic()
    try:
        mc.send_angle(axis+1,float(end[axis]),SPEED,_async=True)
        while time.monotonic()-t0 < 6:
            actual = arm.vector(mc.get_angles(),6)
            if np.any(actual < np.minimum(start,end)-TOL) or np.any(actual > np.maximum(start,end)+TOL):
                raise RuntimeError("就位反馈偏离预演路径")
            if np.max(abs(actual-end)) <= TOL and mc.is_moving()==0:
                return
            time.sleep(.02)
        raise RuntimeError("就位超时")
    except BaseException:
        mc.stop()
        raise


def clearance_preview(hw,spec,model,q,preview):
    """Search endpoints for diagnosis only. Never give them to the motor controller."""
    possible = []
    for step in (2,4,6,8):
        for j in range(6):
            for sign in (-1,1):
                p = q.copy()
                p[j] += sign*step
                try:
                    result = arm.check_samples(hw,model,p[None],links=True)
                except ValueError:
                    continue
                possible.append((result["clearance_mm"],-step,j,p))
    for _,_,j,p in sorted(possible,key=lambda row:row[:3],reverse=True):
        try:
            plan = arm.check_samples(hw,model,arm.stroke(p,spec),links=True)
        except ValueError:
            continue
        path = preview.with_name("candidate-only.png")
        arm.check_samples(hw,model,arm.stroke(p,spec),path,links=True)
        print(f"仅仿真候选 J{j+1} = {p[j]:.2f}°，挥拍间隙 {plan['clearance_mm']:.2f} mm。"
              "起点间隙不足，无法验证到达路径，不自动执行。",path)
        return
    print("未找到通过挥拍检查的附近单轴候选。")


def prepare(mc,hw,spec,preview,confirm,grip_check):
    if spec.get("verified") is not True:
        raise PermissionError("未核实夹拍参数")
    model = arm.tool_model(hw,spec)
    try:
        q = observe(mc,hw,model)
    except StartClearanceError as exc:
        clearance_preview(hw,spec,model,exc.pose,preview)
        raise
    route = search(hw,spec,model,q)
    plan = arm.check_samples(hw,model,arm.stroke(route[-1],spec),preview,links=True)
    if len(route)==1:
        print("当前姿势已通过挥拍检查，无需就位移动。")
        return plan
    print("请打开下列三视图核对每段就位和挥拍。就位速度档",SPEED)
    pictures = []
    for i,(a,b) in enumerate(zip(route,route[1:]),1):
        picture = preview.with_name(f"ready-{i}.png")
        leg = arm.check_samples(hw,model,segment(a,b),picture,links=True)
        pictures.append(picture)
        print("就位第",i,"段",a,"→",b,"工具最小间隙 mm",leg["clearance_mm"],picture)
    print("挥拍预演",preview,"工具最小间隙 mm",plan["clearance_mm"])
    print("在预览窗口按空格查看下一张，Esc 取消。看完回到终端确认。")
    for picture in [*pictures,preview]:
        title = picture.stem+" | Space: next   Esc: cancel"
        try:
            cv2.imshow(title,cv2.imdecode(np.fromfile(picture,dtype=np.uint8),cv2.IMREAD_COLOR))
            if cv2.waitKey(0)&255 != 32:
                raise RuntimeError("预览已取消，未执行就位。")
        finally:
            cv2.destroyAllWindows()
    guide.require_enabled(hw)
    confirm("确认预演与实物一致、拍子夹牢、支架和线缆移开、人员撤离、停机措施就绪。确认后低速就位。","READY")
    for i,(a,b) in enumerate(zip(route,route[1:])):
        actual = observe(mc,hw,model,a)
        target = actual.copy()
        j = int(np.argmax(abs(b-a)))
        target[j] = b[j]
        arm.check_samples(hw,model,segment(actual,target),links=True)
        if i == len(route)-2:
            arm.check_samples(hw,model,arm.stroke(target,spec),links=True)
        grip_check()
        guide.require_enabled(hw,wait=False)
        low_speed(mc,actual,target)
        grip_check()
    settled = observe(mc,hw,model,route[-1])
    print("已就位，重新检查实测姿势和挥拍路径。")
    return arm.check_samples(hw,model,arm.stroke(settled,spec),preview,links=True)
