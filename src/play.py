"""V1 fixed-zone shuttle drill. Default: synthetic replay, no USB or serial."""
import argparse
import csv
from contextlib import ExitStack
import json
from datetime import datetime
from pathlib import Path
import sys
import time
from collections import Counter, deque

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src/simulation"))
from v1 import arm, stream
from v1.vision import Flight
from v1.arc import overlay
from v1.drop_preview import DropPreview

TITLE = "Badminton V1 | click impact / A arm once / R reset / Esc stop"
OUT = ROOT/"artifacts/play"


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["demo","vision","hybrid","check","dry","real","sim","guide"],default="demo")
    p.add_argument("--video",type=Path,help="Replay a raw video offline in vision/hybrid")
    p.add_argument("--index",type=int)
    p.add_argument("--feed",choices=["down","left_to_right","drop"],default="down")
    p.add_argument("--fps",type=int,default=60)
    p.add_argument("--exposure",type=float,help="Device-specific manual exposure, e.g. DirectShow log2 seconds")
    p.add_argument("--rotate",type=int,choices=[0,90,180,270],default=0,help="Counterclockwise")
    p.add_argument("--zone",type=int,nargs=3,metavar=("X","Y","R"))
    p.add_argument("--color",choices=["white","blue","yellow","orange","pingpong"],default="white")
    p.add_argument("--lead-ms",type=float,help="Preview only")
    p.add_argument("--headless",action="store_true")
    p.add_argument("--record",action="store_true",help="Save raw frames + timestamps")
    p.add_argument("--annotate",action="store_true",help="Save annotated replay as MP4 (offline only)")
    p.add_argument("--profile",type=Path,help="Offline check JSON for hybrid preview")
    a = p.parse_args()
    if not sys.argv[1:] and sys.stdin.isatty():
        choice = input("1 现场夹拍与击球向导   2 离线演示（回车）   Q 退出 > ").strip()
        if choice=="1":
            a.mode="guide"
        elif choice not in ("","2"):
            sys.exit(0)
    if a.mode in ("check","dry","real","guide") and (a.video or a.headless or a.lead_ms is not None or a.profile):
        p.error("Arm modes require live input and measured timing")
    if a.video and a.mode not in ("vision","hybrid"):
        p.error("Video requires vision or hybrid")
    if a.annotate and not (a.video or a.mode=="demo"):
        p.error("Use --annotate with demo or --video")
    if a.video:
        meta = Path(str(a.video)+".json")
        if meta.exists():
            saved = json.loads(meta.read_text())
            for name in ("zone","rotate","color","lead_ms","feed"):
                if name in saved and not any(s.split("=")[0]=="--"+name.replace("_","-") for s in sys.argv):
                    setattr(a,name,saved[name])
    if a.color=="orange" and a.mode not in ("vision","hybrid"):
        p.error("Orange ball testing is vision-only")
    if a.fps<=0 or (a.lead_ms is not None and not 0<a.lead_ms<380):
        p.error("Invalid FPS/lead")
    return a


def confirm(message, word):
    from v1.guide import grip
    if not sys.stdin.isatty():
        raise RuntimeError("请在交互式终端确认")
    grip.confirm_word(message, word, input)


def exercise(mc, hw, spec, plan, grip_check=None):
    if hw["allow_motion"] is not True or spec["verified"] is not True:
        raise PermissionError("Read-only. Check config/play.yaml verified and hardware.yaml allow_motion")
    confirm("空挥一次并回位。核对夹爪和拍子、线缆、净空、人员隔离、停机措施，清除来球。","DRY")
    if grip_check:
        from v1 import guide
        guide.require_enabled(hw,wait=False)
        grip_check()
    start,end = plan["start"],plan["end"]
    log = OUT/datetime.now().strftime("dry-%Y%m%d-%H%M%S-%f.json")
    trace = dict(start=start,end=end,outbound=[],returning=[],phase="空挥去程")
    try:
        t = time.perf_counter()
        half = arm.move(mc,hw,spec,start,end,samples=trace["outbound"],
                        diagnostic=trace.setdefault("outbound_diag",{}))
        elapsed = time.perf_counter()-t
        trace["phase"] = "回位前检查"
        time.sleep(.4)
        arm.verify_settled(mc,end,trace.setdefault("before_return",[]))
        if grip_check:
            guide.require_enabled(hw,wait=False)
            grip_check()
        trace["phase"] = "空挥回位"
        arm.move(mc,hw,spec,end,start,samples=trace["returning"],
                 diagnostic=trace.setdefault("return_diag",{}))
        trace["phase"] = "回位后检查"
        time.sleep(.3)
        arm.verify_settled(mc,start,trace.setdefault("after_return",[]))
        if grip_check:
            grip_check()
        trace["phase"] = "已回位"
    except (RuntimeError,ValueError,OSError) as exc:
        trace["error"] = str(exc)
        raise RuntimeError(f"{trace['phase']}未完成。{exc}") from exc
    finally:
        try:
            log.write_text(json.dumps(trace,ensure_ascii=False,default=str),encoding="utf8")
            print("空挥反馈记录",log)
        except OSError as exc:
            print("无法保存空挥记录",exc)
    print(f"空挥用时 {elapsed*1000:.0f} ms，首次观察到半程 {half} ms")
    return half


def paint(frame, flight, result, t, fps, mode, armed, plan, last):
    img = frame.copy()
    x,y,r = flight.x,flight.y,flight.radius
    green = (110,240,85)
    cv2.line(img,(x-r,y),(x+r,y),green,3)
    pts = np.int32([(u,v) for _,u,v,_ in flight.samples])
    if len(pts)>1:
        cv2.polylines(img,[pts],False,(255,190,20),2)
    if result.point:
        cv2.circle(img,result.point,10,(0,195,255),2)
    eta = ""
    if result.impact is not None:
        end = (round(result.x),y)
        cv2.line(img,result.point,end,(0,195,255),2)
        eta = f"ETA {1000*(result.impact-t):.0f} ms  X {result.x:.0f}"
    lines = [f"{mode}   {fps:.0f} fps   {result.status}   {eta}",
             f"lead {1000*flight.lead:.0f} ms   zone {x},{y} +/-{r}"]
    if mode=="real":
        lines.append("LIVE ARMED" if armed else "DISARMED | A: one shot")
    else:
        lines.append("NO ARM COMMANDS")
    if plan:
        path = np.array(plan["path_mm"])[:,:2]
        path -= path.mean(axis=0)
        path = np.int32(path*65/max(np.ptp(path,axis=0).max(),1)+[img.shape[1]-75,110])
        cv2.polylines(img,[path],False,(225,160,65),3)
        k = np.clip((t-last)/flight.lead,0,2) if last is not None else 0
        cv2.circle(img,path[int(k*30)],6,green,-1)
        lines.append("FK preview XY (scaled)")
    if last is not None and t-last<.4:
        lines.append("STRIKE")
    for j,line in enumerate(lines):
        pos=(8,20+20*j)
        for ink,width in [((0,0,0),3),((60,180,255) if armed else green,1)]:
            cv2.putText(img,line,pos,cv2.FONT_HERSHEY_SIMPLEX,.49,ink,width,cv2.LINE_AA)
    return img


def select_camera(args,spec,laptop=False):
    name = spec.get("guide_laptop" if laptop else "guide_camera")
    if name and args.index is None:
        args.index = stream.camera_index(name)
        args.dshow_only = True
        print("已定位相机",name,"DirectShow",args.index)
    if not laptop and not any(s.split("=")[0]=="--rotate" for s in sys.argv):
        args.rotate = spec.get("guide_rotate",0)
    if args.color=="pingpong" and not any(s.split("=")[0]=="--feed" for s in sys.argv):
        args.feed = spec.get("pingpong_feed","down")
    if args.feed=="left_to_right" and args.color=="pingpong":
        print("白球从转正后的画面左侧飞向右侧。点击预期击球点设置绿色竖线。")


def guided(args, hw, spec):
    from v1 import guide
    drop_mode = False
    if not sys.stdin.isatty():
        raise RuntimeError("现场操作需要交互式终端")
    while True:
        print("\n羽毛球机器人  |  现场向导")
        print("1  原版羽毛球 · 夹拍、检查、空挥和自动击球\n2  仅卸拍或恢复力矩\n3  笔记本摄像头 · 橙色球追踪和抛物线预测")
        print("4  白色乒乓球 · 真机夹拍、空挥、抛物线预测与自动击球\n5  白色乒乓球 · 仅用击球相机预览预测")
        print("6  白色乒乓球 · 自由落体真机测试（空挥、回位、落点预测、单次击球）")
        print("7  卸拍仿真 · 准备、挥出与回位（仅离线）")
        print("8  只读真机 · 采集卸拍后的静止姿势，再离线仿真（不动作）")
        action = input("选择 1 / 2 / 3 / 4 / 5 / 6 / 7 / 8，Q 退出 > ").strip().lower()
        if action=="8":
            from v1.unloaded import record_stationary,run_offline
            from serial.tools.list_ports import comports
            from hal.real_backend import RealBackend
            if not any(p.device==hw["port"] for p in comports()):
                print("未检测到",hw["port"],"。未使用旧记录，请检查连接。")
                continue
            print("仅在卸拍、机械臂已停稳且其他控制程序退出后采集。")
            guide.choose("按 R 只读采集","r")
            with RealBackend(hw) as backend:
                path=record_stationary(backend._mc,hw,spec,OUT)
            print("采集文件",path)
            run_offline(hw,spec,OUT,record=path)
            continue
        if action=="7":
            from v1.unloaded import run_offline
            run_offline(hw,spec,OUT)
            continue
        if action in ("q",""):
            return
        if action in ("4","6"):
            drop_mode = action=="6"
            args.color="pingpong"
            action="1"
            print("白色乒乓球模式。使用深色静止背景，保持拍面附近空场，先试落球再按 A。")
        if action in ("1","2"):
            break
        if action not in ("3","5"):
            continue
        print("仅视觉，不录像、不连接机械臂。蓝点为观测，黄线为拟合，粉色虚线为预测。Q / Esc 返回菜单。")
        preview = argparse.Namespace(**vars(args))
        preview.mode,preview.color,preview.record = "vision","orange",False
        if action=="3":
            preview.fps = 30
        else:
            preview.color = "pingpong"
            print("白球预览。自由落体自动显示 DROP，黄色为轨迹，粉色为预测，橙圈为暂时推算。仅预览，不触发动作。")
        try:
            select_camera(preview,spec,action=="3")
            with ExitStack() as stack:
                run(preview,hw,spec,stack)
        except (RuntimeError,OSError,ValueError,cv2.error) as exc:
            print("摄像头测试已停止，请检查设备或占用情况。",exc)
    if action=="1":
        if args.color=="pingpong" and drop_mode:
            args.feed="drop"
            select_camera(args,dict(spec,pingpong_feed="drop"))
            print("自由落体。点选拍面半程中心设置横线。手持、遮挡和推算位置不能触发击球。")
        else:
            select_camera(args,spec)
    from hal.real_backend import RealBackend
    print("请固定底座和击球相机，确认 USB UART、Atom ok、停机措施。不要同时运行其他控制程序。")
    print("本程序使用",hw["port"],"。确认时请使用英文输入法。取消或出错不会自行松爪。")
    from serial.tools import list_ports
    available = [port.device for port in list_ports.comports()]
    if hw["port"] not in available:
        raise RuntimeError(f"没有找到 {hw['port']}，可见串口 {available}。检查 USB 连接和 config/hardware.yaml 的 port，确认设备后再运行。")
    record = guide.record_path(hw)
    try:
        with ExitStack() as connections:
            mc = connections.enter_context(RealBackend(hw))._mc
            if action=="1":
                if drop_mode and spec.get("guide_site")=="open_table":
                    while True:
                        xyz=arm.vector(mc.get_coords(),6)[:3]
                        lo,hi=[arm.vector(hw["limits"][key],6)[:3] for key in ("coords_min","coords_max")]
                        bad=np.flatnonzero((xyz<lo)|(xyz>hi))
                        if not len(bad):
                            break
                        connections.close()
                        for j in bad:
                            print(f"夹拍前预检：法兰 {'XYZ'[j]} = {xyz[j]:.2f} mm，允许 {lo[j]:g} 到 {hi[j]:g} mm。")
                        print("已释放串口，未发送运动或夹爪指令。请按设备规程恢复到工作区。")
                        guide.choose("停稳并关闭其他控制程序后按 R 重新读取","r")
                        mc=connections.enter_context(RealBackend(hw))._mc
                gap = guide.grasp(mc,record)
                spec = guide.dimensions(spec,confirm)
                site = spec.get("guide_site","bounded")
                if site not in ("bounded","open_table"):
                    raise ValueError("未知 guide_site，请检查 config/play.yaml")
                if site=="open_table":
                    print("开阔场地：旧墙面及顶高限制不生效。桌面须与底座安装面齐平，"
                          "请确认整条路径四周及上方无人员、支架、线缆等障碍。")
                    spec = dict(spec,open_table=True)
                args.record = True
                print("\n[3/6] 检查起点、搜索准备姿势并预演就位和挥拍。")
                from v1.ready import StartClearanceError
                while True:
                    try:
                        with ExitStack() as stack:
                            run(args,hw,spec,stack,mc,lambda:guide.check_grip(mc,gap))
                        break
                    except StartClearanceError as exc:
                        connections.close()
                        print(exc,"。未执行就位，已释放串口。")
                        print("请按设备规程恢复姿势。若换拍、重新夹持或更改安装，请退出重来。")
                        guide.choose("确认拍子仍夹牢、设备已停稳且其他控制程序已关闭，按 R 复查起点","r")
                        mc = connections.enter_context(RealBackend(hw))._mc
                        guide.check_grip(mc,gap)
                print("\n[6/6] 本轮结束。录像和日志保存在",OUT)
            guide.release(mc,record)
    finally:
        print("请将 config/hardware.yaml 的 allow_motion 恢复为 false。需要卸拍时可重新进入向导选 2。")


def run(args, hw, spec, stack, mc=None, grip_check=None):
    OUT.mkdir(parents=True,exist_ok=True)
    wizard = args.mode=="guide"
    live = args.mode=="real" or wizard
    plan = None
    lead = args.lead_ms or spec["preview_lead_ms"]
    if args.mode in ("check","dry","real","guide"):
        if not wizard:
            from hal.real_backend import RealBackend
            backend = stack.enter_context(RealBackend(hw))
            mc = backend._mc
        elif mc is None or grip_check is None:
            raise RuntimeError("请从向导完成夹拍步骤")
        diagram = OUT/"current-tool.png"
        diagram.unlink(missing_ok=True)
        print("模型三视图（若生成）",diagram)
        if wizard and spec.get("verified") is True:
            from v1 import ready
            plan = ready.prepare(mc,hw,spec,diagram,confirm,grip_check)
        else:
            plan = arm.inspect_arm(mc,hw,spec,diagram)
        if wizard and spec.get("verified") is not True:
            print("仅完成几何检查，模型最小间隙 mm",plan["clearance_mm"],"。未核实负载，不空挥、不击球。")
            return
        print("J1",plan["start"][0],"->",plan["end"][0],"最小模型间隙 mm",plan["clearance_mm"],
              "最近部件",plan["closest"],"拍面半程坐标 mm",plan["path_mm"][30])
        if wizard:
            from v1 import guide
            print("请对照三视图和实物，检查周围墙面、桌面和线缆。模型通过不代表实际安全。")
            hw = guide.require_enabled(hw)
            print("\n[4/6] 相机连接后将提示空挥。移开支架和球，确认拍柄牢固，所有人远离运动范围。")
        (OUT/"check.json").write_text(json.dumps(plan,indent=2))
        if args.mode=="check":
            return
        if not live:
            exercise(mc,hw,spec,plan)
            return
    if args.mode=="hybrid":
        # Offline fixture only, never a commanded pose.
        pose = json.loads(args.profile.read_text())["start"] if args.profile else [0,-80,110,20,70,110]
        plan = arm.check_path(hw,spec,pose,OUT/"hybrid-tool.png")
        print("MuJoCo FK",args.profile or "synthetic fixture",plan["clearance_mm"],"mm")
    cam = hw["camera"].copy()
    cam["dshow_only"] = getattr(args,"dshow_only",False)
    if args.index is not None:
        cam["index"] = args.index
    physical = not args.video and args.mode!="demo"
    if not physical:
        frames = stream.replay(args.video) if args.video else stream.demo()
        stack.callback(frames.close)
    else:
        frames = stream.Camera(cam,args.fps,args.exposure)
        stack.callback(frames.close)
    if live:
        lead = exercise(mc,hw,spec,plan,grip_check)+spec["camera_delay_ms"]
        if not 0<=spec["camera_delay_ms"]<300 or not 0<lead<380:
            raise ValueError("Lead outside prediction horizon. Use slower feeds or dry mode")
        if wizard:
            grip_check()
            if args.color=="pingpong" and args.feed=="left_to_right":
                print("左向右来球需要拍面朝左、空挥向左迎球。方向不符或无法确认，请按 Q 退出。")
            if args.feed=="drop":
                print("自由落体模式。点击空挥半程拍面中心，用独立放球装置先试落。仅在确认落球路线、净空和停机措施后按 A。")
            print("\n[5/6] 确认空挥无碰撞、无松动。输入 LIVE 后先预览，不会立即打球。")
            print("点击拍面半程位置设置绿线，先试投。STRIKE 表示预测可打。清场后在画面按 A，10秒内允许一拍。")
            print("用独立装置放球，不要手持喂球。R 撤销并重置，Q 或 Esc 退出。")
        confirm("保持人员隔离。按 A 后允许一次视觉触发挥拍和回位。","LIVE")
    if not args.headless:
        cv2.namedWindow(TITLE,cv2.WINDOW_AUTOSIZE)
        stack.callback(cv2.destroyAllWindows)
    times = deque(maxlen=25)
    stats = Counter()
    errors = []
    began = report = None
    flight = None
    drop = DropPreview() if args.mode=="vision" and args.color=="pingpong" else None
    click = []
    armed_until = 0
    aligned = not wizard and not (live and args.color=="pingpong")
    last = None
    writer = annotated = None
    filename = OUT/datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    eventlog = stack.enter_context(open(str(filename)+".jsonl","a",encoding="utf8"))
    for t,raw in frames:
        frame = np.ascontiguousarray(np.rot90(raw,args.rotate//90))
        h,w = frame.shape[:2]
        if flight is None:
            shape = w,h
            path = OUT/f"zone-{cam['index']}-{w}x{h}-{args.rotate}-{args.feed}.json"
            zone = args.zone or (json.loads(path.read_text()) if physical and path.exists() else [w//2,3*h//4,45])
            def make(z):
                x,y,r = z
                if not (0<=x<w and 0<y<h and 5<=r<=w//2):
                    raise ValueError("Zone outside display")
                return Flight(z,lead/1000,args.color,args.feed)
            flight = make(zone)
            if args.annotate:
                preview = str(filename)+"-preview.mp4"
                annotated = cv2.VideoWriter(preview,cv2.VideoWriter_fourcc(*"mp4v"),30,(w,h))
                stack.callback(annotated.release)
                if not annotated.isOpened():
                    raise RuntimeError("MP4 writer unavailable")
                print(preview)
            if not args.headless:
                def mouse(event,x,y,flags,data):
                    if event==cv2.EVENT_LBUTTONDOWN and y>0:
                        click[:] = [x,y,flight.radius]
                cv2.setMouseCallback(TITLE,mouse)
            if args.record:
                dest = str(filename)+".avi"
                writer = cv2.VideoWriter(dest,cv2.VideoWriter_fourcc(*"MJPG"),30,raw.shape[1::-1])
                stack.callback(writer.release)
                if not writer.isOpened():
                    raise RuntimeError("Video writer unavailable")
                rows = csv.writer(stack.enter_context(open(dest+".csv","w",newline="")))
                rows.writerow(["t"])
                print(dest)
                meta = Path(dest+".json")
                saved = dict(zone=zone,rotate=args.rotate,color=args.color,lead_ms=lead,feed=args.feed)
                meta.write_text(json.dumps(saved))
        if shape != (w,h):
            raise ValueError("Camera resolution changed")
        if click:
            flight = make(click)
            if drop is not None:
                drop = DropPreview()
            aligned = True
            if writer:
                saved["zone"] = click.copy()
                meta.write_text(json.dumps(saved))
            if physical:
                path.write_text(json.dumps(click))
            click.clear()
            armed_until = 0
        times.append(t)
        fps = (len(times)-1)/max(1e-6,t-times[0])
        now = time.perf_counter
        result = flight.step(frame,t,now()-t if physical else 0)
        if live and flight.vertical_drop and armed_until and result.status in ("HELD","AMBIGUOUS"):
            armed_until=0
            print("疑似手持或多个目标，已解除击球授权。")
        if drop is not None:
            drop.update(frame,t,flight.ball,result.status)
        if flight.round_ball:
            if began is None:
                began = report = t
                print("Camera ready",w,h,flush=True)
            if flight.ball:
                stats["ball_frames"]+=1
            if flight.last_error is not None:
                errors.append(flight.last_error)
            if result.impact is not None:
                stats["eta_frames"]+=1
            if t-report>=3:
                print(f"{t-began:.0f}s {fps:.1f} fps ball={flight.ball} detected={stats['ball_frames']} coast={stats['COAST']} eta={stats['eta_frames']} strikes={stats['STRIKE']}",flush=True)
                report=t
            if physical and not live and t-began>=90:
                break
        stats[result.status]+=1
        if result.fire:
            last = t
            print("STRIKE",round(t,3),"X",round(result.x),"ETA ms",round(1000*(result.impact-t)))
        if writer:
            writer.write(raw)
            rows.writerow([t])
        row = dict(t=t,**vars(result))
        if drop is not None:
            row.update(drop_match=drop.ball,drop_fit=bool(drop.arc and drop.arc.stamp==t))
        if flight.round_ball:
            row.update(prior_error=flight.last_error, ball=flight.ball)
            if flight.arc and flight.arc.valid:
                row.update(fit=flight.arc.quality,speed_px_s=flight.arc.speed,
                           gravity_px_s2=float(flight.arc.state[4]))
        print(json.dumps(row),file=eventlog)
        if args.headless and not annotated:
            continue
        if armed_until and now()>=armed_until:
            armed_until = 0
            print("等待超时，已解除击球授权。按 A 可重新等待。")
        if flight.round_ball:
            img = overlay(frame,flight,result,t,fps,live,armed_until>now())
            if drop is not None:
                drop.draw(img,t)
        else:
            img = paint(frame,flight,result,t,fps,"real" if live else args.mode,armed_until>now(),plan,last)
        if not aligned:
            cv2.putText(img,"CLICK impact point first",(10,h-20),0,.6,(0,180,255),2)
        if annotated:
            annotated.write(img)
        if args.headless:
            continue
        cv2.imshow(TITLE,img)
        key = cv2.waitKey(1 if physical else 32)&255
        def stop():
            return cv2.getWindowProperty(TITLE,cv2.WND_PROP_VISIBLE)<1
        if key in (27,ord("q")) or stop():
            break
        if key==ord("r"):
            armed_until = 0
            if drop is not None:
                drop = DropPreview()
            flight = make([flight.x,flight.y,flight.radius])
        elif live and key==ord("a"):
            if not aligned or click:
                print("请先单击拍面经过的位置设置绿线。")
                continue
            if wizard:
                guide.require_enabled(hw,wait=False)
                grip_check()
            flight.reset()
            if args.color=="pingpong":
                flight.bg = None
                print("保持空场片刻，待背景刷新再放球。")
            armed_until = now()+10
            print("允许一次真实挥拍，10 秒内有效。")
        elif live and result.fire and now()<armed_until and not click:
            def cancel():
                return cv2.waitKey(1)&255 in (27,ord("q")) or stop()
            expiry = min(t+.060, result.impact-flight.lead+.030)
            checked_by = result.impact-spec["camera_delay_ms"]/1000
            if now()>expiry:
                print("Late frame: no motion")
                break
            # Once in motion, only cancel for stop/fault, not the trigger deadline.
            first = True
            def guard():
                nonlocal first
                abort = cancel() or frames.done or (first and (now()>min(checked_by,armed_until) or bool(click)))
                first = False
                return abort
            try:
                arm.move(mc,hw,spec,plan["start"],plan["end"],guard)
                print(json.dumps({"motion":"forward_complete","t":now()}),file=eventlog,flush=True)
                time.sleep(.35)
                arm.verify_settled(mc,plan["end"],[])
                if wizard:
                    guide.require_enabled(hw,wait=False)
                    grip_check()
                arm.move(mc,hw,spec,plan["end"],plan["start"],cancel)
                time.sleep(.3)
                arm.verify_settled(mc,plan["start"],[])
                if grip_check:
                    grip_check()
                print(json.dumps({"motion":"return_complete","t":now()}),file=eventlog,flush=True)
            finally:
                if writer:
                    for stamp, captured in frames.history.copy():
                        if stamp>t:
                            writer.write(captured)
                            rows.writerow([stamp])
            print("已挥拍并回位，请查看录像确认是否击中。")
            break
    if errors:
        print("Prior vs next detection, median / p90 px",np.percentile(errors,[50,90]),"n",len(errors))
    print("Frame states",dict(stats),"log",eventlog.name)
    return stats


def main():
    args = options()
    if args.mode=="sim":
        from duel.match import Duel
        game = Duel()
        print(game.play()["returns"],"simulated returns")
        return
    hw,spec = [yaml.safe_load((ROOT/f"config/{n}.yaml").read_text(encoding="utf-8-sig"))
               for n in ("hardware","play")]
    if args.mode=="guide":
        return guided(args,hw,spec)
    with ExitStack() as stack:
        run(args,hw,spec,stack)


if __name__=="__main__":
    try:
        main()
    except (EOFError,KeyboardInterrupt,ValueError,RuntimeError,PermissionError,OSError,cv2.error) as exc:
        sys.exit(f"STOP: {exc}")

