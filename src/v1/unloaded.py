"""Gripper-only measurements and MuJoCo experiments, without movement commands."""
import json
import numpy as np
import mujoco as mj
from . import arm


def record_stationary(mc,hw,spec,folder):
    """Read-only input for offline experiments. Never infer an empty grip from its gap."""
    from datetime import datetime
    import time
    samples=[]
    for i in range(5):
        if i:
            time.sleep(.1)
        samples.append(arm.read_pose(mc))
    xyz=arm.vector(mc.get_coords(),6)[:3]
    samples.append(arm.read_pose(mc))
    if np.ptp(samples,axis=0).max()>.35:
        raise ValueError("六轴反馈不稳定，不更新仿真起点。")
    model=arm.tool_model(hw,dict(spec,open_table=spec.get("guide_site")=="open_table"),
                         gripper_only=True)
    arm.check_site(hw,model,{"flange":[xyz]},arm.site_margin(hw))
    plan=arm.measure_samples(hw,model,samples,links=True)
    error=np.linalg.norm(xyz-plan["flange"])
    if error>5:
        raise ValueError(f"法兰实测与仿真相差 {error:.2f} mm，未更新起点")
    rows=[dict(name="get_angles",value=q.tolist()) for q in samples]
    rows.append(dict(name="get_coords",value=xyz.tolist()))
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/datetime.now().strftime("read-only-%Y%m%d-%H%M%S-%f.json")
    path.write_text(json.dumps(rows,indent=1),encoding="utf8")
    print("已读取静止姿势",samples[-1],"法兰坐标 mm",xyz)
    print("假设仅装夹爪，最小模型间隙",plan["clearance_mm"],"mm。未发送动作。")
    if plan["minimum_mm"]<arm.site_margin(hw):
        print("低于真机间隙要求。此读数只用于仿真。")
    return path


def last_observation(folder,record=None):
    paths = [record] if record is not None else sorted(folder.glob("read-only-*.json"))
    if not paths:
        raise ValueError("未找到历史只读记录，无法从实测姿势仿真")
    path = paths[-1]
    rows = json.loads(path.read_text(encoding="utf-8"))
    angles = [row["value"] for row in rows if row["name"]=="get_angles"]
    if len(angles)<3:
        raise ValueError("历史记录缺少三次关节读数")
    samples = np.array([arm.vector(item,6) for item in angles[-3:]])
    if np.ptp(samples,axis=0).max()>.35:
        raise ValueError("历史读数不稳定")
    return path.name,samples[-1]


def simulate_leg(hw,model,d,cfg,start,target,seconds,threshold):
    """Quintic reference plus hold, using the project's approximate joint model."""
    m=model[0]
    dt=m.opt.timestep
    kp,kv=[np.asarray(cfg[key]) for key in ("kp","kv")]
    initial=np.radians(start)
    delta=np.radians(target-start)
    n=round(seconds/dt)
    hold=round(.4/dt)
    history=[np.degrees(d.qpos.copy())]
    saturated=0
    peak=np.zeros(6)
    for k in range(n+hold):
        u=min(1.,k/n)
        ref=initial+delta*(u**3*(10+u*(-15+6*u)))
        velocity=delta*(30*u*u*(1-u)**2/seconds)
        torque=kp*(ref-d.qpos)+kv*(velocity-d.qvel)+d.qfrc_bias
        d.ctrl[:]=np.clip(torque,*m.actuator_ctrlrange.T)
        saturated+=int(np.any(torque!=d.ctrl))
        mj.mj_step(m,d)
        if d.ncon or not np.isfinite(d.qpos).all():
            raise ValueError("仿真接触或数值异常，未通过")
        peak=np.maximum(peak,np.abs(d.qpos-ref))
        # Use the actual simulated positions, including the final settling period.
        if k%4==3 or k==n+hold-1:
            history.append(np.degrees(d.qpos.copy()))
    poses=np.asarray(history)
    report=arm.measure_samples(hw,model,poses,links=True)
    gap=report["minimum_mm"]
    error=np.abs(poses[-1]-target)
    tip=np.array(report["path_mm"])
    metrics=dict(samples=len(poses),seconds=(n+hold)*dt,
                 min_gap_mm=round(gap,4),closest=report["closest"],
                 min_gap_sample=report["closest_sample"],
                 tip_travel_mm=round(float(np.linalg.norm(tip[-1]-tip[0])),2),
                 pass_tool_threshold=gap>=threshold,
                 pass_original_gap=gap>=arm.site_margin(hw),
                 peak_tracking_error_deg=np.degrees(peak).round(4).tolist(),
                 end_error_deg=error.round(4).tolist(),saturated_steps=saturated,
                 passed=bool(gap>=threshold and max(error)<=.6 and
                             max(np.degrees(peak))<=1 and not saturated))
    return metrics,poses


def experiment(hw,spec,q):
    setup=spec["unloaded_sim"]
    threshold=float(setup["tool_clearance_mm"])
    sweep=float(setup["sweep_deg"])
    if not 4<=threshold<=50 or not 1<=abs(sweep)<=30:
        raise ValueError("无拍仿真间隙或幅度无效")
    q=arm.vector(q,6)
    ready=q.copy()
    ready[4]=float(setup["ready_j5_deg"])
    end=ready.copy()
    end[0]+=sweep
    model=arm.tool_model(hw,dict(spec,open_table=spec.get("guide_site")=="open_table"),
                         gripper_only=True)
    m,_,lo,hi,_=model
    targets=np.array([q,ready,end])
    if not ((targets>=lo)&(targets<=hi)).all():
        raise ValueError("仿真起点或目标超出关节范围")
    cfg,_,_=arm.settings()
    d=mj.MjData(m)
    d.qpos[:]=np.radians(q)
    mj.mj_forward(m,d)
    results={}
    frames={}
    for name,a,b,period in [
            ("prepare",q,ready,max(1.,abs(q[4]-ready[4])/20.)),
            ("outbound",ready,end,1.2),("return",end,ready,1.2)]:
        result,poses=simulate_leg(hw,model,d,cfg,a,b,period,threshold)
        results[name]=result
        frames[name]=poses
        if not result["passed"]:
            break
    return dict(simulation_only=True,gripper_only=True,sweep_deg=sweep,
                assumed_gripper_mass_g=spec["gripper_g"],tool_threshold_mm=threshold,
                table_margin_mm=arm.site_margin(hw),legs=results,
                completed=len(results)==3 and all(leg["passed"] for leg in results.values())),frames


def run_offline(hw,spec,folder,record=None):
    source,q=last_observation(folder,record)
    print("仅仿真。使用关节记录",source,"不发送动作指令。")
    report,_=experiment(hw,spec,q)
    report["source"]=source
    labels={"prepare":"准备姿势","outbound":"空挥去程","return":"回到准备姿势"}
    for name,leg in report["legs"].items():
        print(labels[name],"最小间隙",leg["min_gap_mm"],"mm，指尖位移",leg["tip_travel_mm"],"mm")
        if not leg["pass_original_gap"]:
            print("本段低于真机间隙要求，不能直接用于真机。")
    path=folder/"unloaded-simulation.json"
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf8")
    print("仿真通过" if report["completed"] else "仿真未通过",path)
    print("仿真采用估计的电机参数，不能代替真机关节偏移测试。")
    return report
