"""Single-axis bench stroke. All hardware imports and commands behind explicit modes."""
import time
import numpy as np
import mujoco as mj
from hal.safety import check_workspace, workspace_bounds
from duel.scene import add, build, settings, TRIM


class ToolClearanceError(ValueError):
    """No modeled contact, but insufficient separation for commanded motion."""


def vector(values, size):
    a = np.asarray(values, float)
    if a.shape != (size,) or not np.isfinite(a).all():
        raise ValueError("Invalid dimensions / missing feedback")
    return a


def tool_model(hw, spec, *, gripper_only=False):
    delta = float(spec["sweep_deg"])
    if not 1 <= abs(delta) <= 10 or type(spec["speed"]) is not int or not 1 <= spec["speed"] <= 15:
        raise ValueError("V1: 1 <= |J1 sweep| <= 10 deg, speed 1..15")
    grip = vector(spec["gripper_xyz"],3)
    parts = [("gripper",grip,float(spec["gripper_g"]),0.)]
    if not gripper_only:
        bat = vector(spec["paddle_xyz"],3)
        rear = float(spec.get("paddle_rear_mm",0))
        if not 0 <= rear < min(grip[2],bat[2]):
            raise ValueError("Invalid paddle overlap")
        # Geometry-only preview requires positive MuJoCo mass, never authorize motion.
        mass = spec["paddle_g"]
        if mass is None and spec.get("verified") is False:
            mass = 1.0
        parts.append(("paddle",bat,float(mass),grip[2]-rear))
    if (any(min(dims)<=0 or not 0<mass<=250 for _,dims,mass,_ in parts)
            or sum(part[2] for part in parts)>250):
        raise ValueError("Check dimensions and combined mass incl. mount (max 250 g)")
    cfg, physics, _ = settings()
    def tool(body, contact, side, config):
        mount = add(body, "body", name="assembly", pos=[0, 0, TRIM])
        add(mount, "site", name="flange", size=.001)
        for name, dims, mass, offset in parts:
            add(mount, "geom", name=name, type="box", size=dims/2000,
                pos=[0, 0, (offset+dims[2]/2)/1000], mass=mass/1000)
    m = build(cfg, physics, single_tool=tool)
    d = mj.MjData(m)
    lim = hw["limits"]
    lower = np.maximum(lim["angles_min"], np.degrees(m.jnt_range[:,0]))
    upper = np.minimum(lim["angles_max"], np.degrees(m.jnt_range[:,1]))
    return m,d,lower+2,upper-2,spec.get("open_table") is True


def check_site(hw, model, paths, margin):
    if not model[4]:
        if not np.isfinite([*np.ravel(workspace_bounds(hw["workspace"])),margin]).all():
            raise ValueError("Invalid workspace")
        check_workspace(hw,paths,margin_mm=margin)
        return
    # SDK Cartesian bounds describe the flange, not the paddle or elbow.
    limits = hw["limits"]
    lo,hi = [vector(limits[key],6)[:3] for key in ("coords_min","coords_max")]
    if not np.all(lo<hi) or not np.isfinite(margin):
        raise ValueError("Invalid flange limits")
    xyz = np.asarray(paths["flange"])
    bad = np.argwhere((xyz < lo) | (xyz > hi))
    if len(bad):
        i,j = bad[0]
        raise ValueError(f"法兰 {'XYZ'[j]} = {xyz[i,j]:.2f} mm，超出 SDK 坐标指令范围 {lo[j]:g} 到 {hi[j]:g} mm")
    for name,points in paths.items():
        z = np.min(np.asarray(points)[:,2])
        if not np.isfinite(z) or z < margin:
            raise ValueError(f"{name} 离桌面仅 {z:.1f} mm，要求至少 {margin:g} mm")


def stroke(q, spec):
    poses = np.tile(vector(q,6),(61,1))
    poses[:,0] += np.linspace(0,float(spec["sweep_deg"]),61)
    return poses


def check_path(hw, spec, angles, preview=None):
    return check_samples(hw,tool_model(hw,spec),stroke(angles,spec),preview)


def site_margin(hw):
    value=float(hw["soft_margin_mm"])
    if not np.isfinite(value) or value<0:
        raise ValueError("Invalid soft margin")
    return max(8.,value)


def check_samples(hw, model, poses, preview=None, *, links=False):
    report = measure_samples(hw,model,poses,preview,links=links)
    margin = site_margin(hw)
    minimum = report["minimum_mm"]
    if minimum < margin:
        name,link = report["closest"]
        tool = "夹爪" if name=="gripper" else "拍板"
        raise ToolClearanceError(f"{tool}与连杆 {link[-1]} 的模型间隙为 {minimum:.2f} mm，要求至少 {margin:g} mm")
    return report


def measure_samples(hw, model, poses, preview=None, *, links=False):
    """Geometry measurements only. Motion planning must use check_samples."""
    m,d,lower,upper,open_table = model
    poses = np.asarray(poses,float)
    if poses.ndim!=2 or poses.shape[1]!=6 or not len(poses):
        raise ValueError("Expected at least one six-axis pose")
    links = links or open_table
    invalid = np.argwhere(~((poses >= lower) & (poses <= upper)))
    if len(invalid):
        i,j = invalid[0]
        raise ValueError(f"Joint limit 第{i+1}个采样点 J{j+1} = {poses[i,j]:.2f}°，允许 {lower[j]:g}° 到 {upper[j]:g}°")
    tools = ("gripper","paddle") if mj.mj_name2id(m,mj.mjtObj.mjOBJ_GEOM,"paddle")>=0 else ("gripper",)
    paths = {name:[] for name in ("flange",*tools)}
    if links:
        # The stationary base sits below the tool workspace. Bound moving links.
        ids = np.array([m.geom(f"left_link{i}").id for i in range(2,7)])
        boxes = m.geom_aabb[ids]
        paths["moving_links"] = []
    margin = site_margin(hw)
    # Full box extents along each base axis, including all corners.
    minimum, pair, index = .5, None, 0
    tip = []
    drawings = []
    for step,pose in enumerate(poses):
        d.qpos[:] = np.radians(pose)
        mj.mj_forward(m,d)
        base = d.body("left_base")
        R = base.xmat.reshape(3,3).T
        if preview and step in (0,len(poses)//2,len(poses)-1):
            drawings.append(outlines(m,d,base,R))
            if step==len(poses)-1:
                diagram(drawings,preview)
        paths["flange"].append(1000*R@(d.site("flange").xpos-base.xpos))
        if links:
            axes = R @ d.geom_xmat[ids].reshape(-1,3,3)
            centers = (d.geom_xpos[ids]-base.xpos) @ R.T + (axes @ boxes[:,:3,None])[:,:,0]
            extents = (np.abs(axes) @ boxes[:,3:,None])[:,:,0]
            paths["moving_links"].extend(1000*(centers-extents))
            paths["moving_links"].extend(1000*(centers+extents))
            if step == 0:
                # J1 only rotates about base Z. Its swept cylinder bounds every angle.
                g = m.geom("left_link1").id
                mesh = m.geom_dataid[g]
                first = m.mesh_vertadr[mesh]
                vertices = m.mesh_vert[first:first+m.mesh_vertnum[mesh]]
                xyz = 1000*((vertices @ d.geom_xmat[g].reshape(3,3).T + d.geom_xpos[g]-base.xpos) @ R.T)
                radius = np.linalg.norm(xyz[:,:2],axis=1).max()
                paths["moving_links"].extend([[-radius,-radius,xyz[:,2].min()],[radius,radius,xyz[:,2].max()]])
        for name in tools:
            g = d.geom(name)
            center = 1000*R@(g.xpos-base.xpos)
            extent = 1000*np.abs(R@g.xmat.reshape(3,3))@m.geom(g.id).size
            paths[name].extend([center-extent,center+extent])
            if name=="gripper":
                tip.append(center+1000*m.geom(g.id).size[2]*(R @ g.xmat.reshape(3,3)[:,2]))
            # Skip only the mating flange. Parent filtering can hide contacts.
            for i in range(6 if name=="gripper" else 7):
                link = "left_link"+str(i)
                distance = mj.mj_geomDistance(m,d,g.id,m.geom(link).id,.5,None)
                if not np.isfinite(distance) or distance<=0:
                    raise ValueError(f"Invalid clearance / contact: {name}, {link}")
                if distance < minimum:
                    minimum, pair, index = distance, (name,link), step
        if d.ncon:
            c = d.contact[0]
            raise ValueError("MuJoCo contact: "+str([m.geom(i).name for i in c.geom]))
    check_site(hw,model,paths,margin)
    centers = np.array(paths["paddle"]).reshape(-1,2,3).mean(axis=1) if "paddle" in paths else np.array(tip)
    return dict(start=poses[0].tolist(), end=poses[-1].tolist(), flange=paths["flange"][0].tolist(),
                clearance_mm=round(1000*minimum,2), closest=pair,
                minimum_mm=float(1000*minimum),closest_sample=index,
                path_mm=centers.round(2).tolist())


def read_pose(mc):
    if (mc.is_power_on()!=1 or mc.is_all_servo_enable()!=1 or mc.is_moving()!=0):
        raise RuntimeError("Arm must be powered, locked and stationary")
    return vector(mc.get_angles(),6)


def verify_settled(mc, expected, samples):
    """Read every axis again after settling. Do not try to correct a drift."""
    expected = vector(expected,6)
    for i in range(3):
        if i:
            time.sleep(.05)
        angles=read_pose(mc)
        samples.append(angles.tolist())
        errors=np.abs(angles-expected)
        j=int(np.argmax(errors))
        if errors[j]>.6:
            raise RuntimeError(f"停稳复查 J{j+1} 偏差 {errors[j]:.2f}°，停止后续动作")
        if np.max(np.abs(angles-np.asarray(samples[0])))>.35:
            raise RuntimeError("停稳后关节仍有变化，停止后续动作")
    return angles


def inspect_arm(mc, hw, spec, preview=None):
    q = read_pose(mc)
    coords = vector(mc.get_coords(),6)[:3]
    print("Read-only angles",q,"reported XYZ mm",coords)
    plan = check_path(hw,spec,q,preview)
    error = float(np.linalg.norm(coords-plan["flange"]))
    if error > 5:
        raise ValueError(f"Reported flange vs FK differs by {error:.1f} mm. Check tool/base and M5 version")
    if np.max(abs(read_pose(mc)-q))>.5:
        raise ValueError("Start pose unstable")
    return plan


def move(mc, hw, spec, start, end, cancel=lambda:False, *, samples=None, diagnostic=None):
    """One monitored leg. Never restore on fault. No power/servo or gripper writes."""
    if hw.get("allow_motion") is not True or spec.get("verified") is not True:
        raise PermissionError("Motion disabled or tool unverified")
    started = time.perf_counter()
    start,end = vector(start,6),vector(end,6)
    actual = read_pose(mc)
    j = np.argmax(abs(actual-start))
    if abs(actual[j]-start[j]) > .6:
        raise ValueError(f"发令前 J{j+1} 偏移 {actual[j]-start[j]:+.2f}°，未发送动作")
    if not np.array_equal(start[1:],end[1:]) or not np.isclose(abs(end[0]-start[0]),abs(spec["sweep_deg"])):
        raise ValueError("Only prechecked J1 stroke allowed")
    if not 1<=abs(end[0]-start[0])<=10 or type(spec["speed"]) is not int or not 1<=spec["speed"]<=15:
        raise ValueError("Stroke outside V1 limits")
    if cancel():
        raise RuntimeError("Cancelled or late")
    if diagnostic is not None:
        diagnostic.update(before=actual.tolist(),command_j1=float(end[0]),speed=spec["speed"])
    t0 = time.perf_counter()
    half = None
    settling = False
    deadline = 2.5
    last = "未获得角度反馈"
    try:
        sent = time.monotonic_ns()
        mc.send_angle(1,float(end[0]),spec["speed"],_async=True)
        if diagnostic is not None:
            diagnostic["send_ms"] = round((time.monotonic_ns()-sent)/1e6,2)
        while time.perf_counter()-t0 < deadline:
            if cancel():
                raise RuntimeError("动作已取消")
            query = time.monotonic_ns()
            a = vector(mc.get_angles(),6)
            dt = time.perf_counter()-t0
            if samples is not None:
                samples.append(dict(ms=round(dt*1000,1),angles=a.tolist(),moving=None,
                                    read_ms=round((time.monotonic_ns()-query)/1e6,2),
                                    delta_deg=(a-actual).round(3).tolist(),
                                    error_deg=round(float(end[0]-a[0]),3)))
            j = 1+np.argmax(abs(a[1:]-start[1:]))
            if abs(a[j]-start[j])>1:
                raise RuntimeError(f"J{j+1} 偏移 {a[j]-start[j]:+.2f}°，超过 1°")
            if a[0]<min(start[0],end[0])-1 or a[0]>max(start[0],end[0])+1:
                raise RuntimeError(f"J1 反馈 {a[0]:.2f}° 超出预演路径")
            if half is None and (a[0]-start[0])/(end[0]-start[0])>=.5:
                half = t0+dt-started
            last = f"J1 实测 {a[0]:.2f}°，目标 {end[0]:.2f}°"
            if dt>deadline:
                raise RuntimeError(f"角度反馈延迟 {dt:.2f} 秒。"+last)
            if half is not None and abs(a[0]-end[0]) <= .6:
                # A late stop flag may arrive after the travel deadline.
                # Extra time applies only while inside the endpoint band.
                settling = True
                deadline = 3.0
                moving = mc.is_moving()
                if samples is not None:
                    samples[-1]["moving"] = moving
                if moving not in (0,1):
                    raise RuntimeError(f"停止状态读取异常 ({moving})。"+last)
                if moving==0 and time.perf_counter()-t0 <= deadline:
                    return round(1000*half,1)
                last += "，仍反馈运动中" if moving==1 else "，停稳反馈迟到"
            else:
                if settling and dt>=2.5:
                    raise RuntimeError("等待停稳时偏离目标。"+last)
                settling = False
                deadline = 2.5
                last += "，尚未过半程" if half is None else "，角度误差超过 0.6°"
            time.sleep(.025 if settling else .008)
        raise RuntimeError(f"{deadline:g} 秒内未确认完成。"+last)
    except BaseException as exc:
        stopping = time.monotonic_ns()
        mc.stop()
        if diagnostic is not None and isinstance(exc,Exception):
            diagnostic["stop_ms"] = round((time.monotonic_ns()-stopping)/1e6,2)
            diagnostic["after_stop"] = []
            # No extra queries before STOP. A failed diagnostic must never
            # replace the motion fault or attempt to restore the previous pose.
            try:
                for i in range(3):
                    if i:
                        time.sleep(.1)
                    moving = mc.is_moving()
                    if moving!=0:
                        diagnostic["stop_unconfirmed"] = moving
                        break
                    angles = vector(mc.get_angles(),6)
                    diagnostic["after_stop"].append(dict(
                        ms_from_stop=round((time.monotonic_ns()-stopping)/1e6,2),
                        angles=angles.tolist(),delta_deg=(angles-actual).round(3).tolist()))
                if len(diagnostic["after_stop"])==3:
                    diagnostic["encoders_after"] = vector(mc.get_encoders(),6).tolist()
            except Exception as read_error:
                diagnostic["read_error"] = repr(read_error)
        raise



def outlines(m,d,base,R):
    from itertools import product
    result = []
    for i in range(m.ngeom):
        geom = m.geom(i)
        mesh = int(m.geom_dataid[i])
        if mesh>=0:
            start = m.mesh_vertadr[mesh]
            xyz = m.mesh_vert[start:start+m.mesh_vertnum[mesh]]
        else:
            xyz = np.array(list(product([-1,1],repeat=3)))*geom.size
        world = xyz @ d.geom_xmat[i].reshape(3,3).T + d.geom_xpos[i]
        result.append(1000*(world-base.xpos)@R.T)
    return result


def diagram(drawings,path):
    import cv2
    img = np.full((480,1200,3), (36,27,19),np.uint8)
    for k,(a,b,label) in enumerate([(0,1,"XY   top"),(0,2,"XZ   front"),(1,2,"YZ   side")]):
        points = np.vstack([p[:,[a,b]] for frame in drawings for p in frame])
        center = (points.min(0)+points.max(0))/2
        scale = 340/max(1,np.ptp(points,axis=0).max())
        offset = [400*k+200,245]
        def project(p):
            return np.int32((p-center)*[scale,-scale]+offset)
        for j,frame in enumerate(drawings):
            for i,xyz in enumerate(frame):
                poly = cv2.convexHull(project(xyz[:,[a,b]]))
                color = (173,142,108) if i<7 else ((103,208,255) if i==7 else (169,232,78))
                if j==1:
                    cv2.fillConvexPoly(img,poly,color)
                    cv2.polylines(img,[poly],True,(50,45,38),1,cv2.LINE_AA)
                else:
                    cv2.polylines(img,[poly],True,color,1,cv2.LINE_AA)
        cv2.drawMarker(img,project(np.zeros(2)),(255,255,255),cv2.MARKER_CROSS,10)
        cv2.putText(img,label,(k*400+24,37),0,.64,(233,238,242),1,cv2.LINE_AA)
    cv2.putText(img,"M5  |  amber: gripper   green: paddle   +: base   |   start / midpoint / end    |   model only, not clearance approval",
                (24,458),0,.55,(233,238,242),1,cv2.LINE_AA)
    path.write_bytes(cv2.imencode(".png",img)[1].tobytes())
