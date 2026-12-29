"""Offline rendering of the same gripper-only dynamics used by guide option 7."""
from pathlib import Path
import sys
import subprocess

import numpy as np
import yaml
import mujoco as mj
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
sys.path.insert(0,str(ROOT/"src"/"simulation"))
from v1 import arm, unloaded


def render(folder,hw,spec):
    source,q=unloaded.last_observation(folder)
    report,frames=unloaded.experiment(hw,spec,q)
    if not report["completed"]:
        raise ValueError("仿真未通过，请读取仿真报告")
    model=arm.tool_model(hw,dict(spec,open_table=spec.get("guide_site")=="open_table"),gripper_only=True)
    m,d=model[:2]
    m.geom("gripper").rgba[:]=[.15,.86,.76,.82]
    cam=mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.lookat[:]=[.706,-.105,.218]
    cam.distance=.82
    cam.azimuth,cam.elevation=-45,-32
    font=Path("C:/Windows/Fonts/msyhbd.ttc")
    fonts={n:ImageFont.truetype(str(font),n) for n in (15,17,20,24,28,38)}
    stages={"prepare":"调整至准备姿势","outbound":"底座挥出","return":"回到准备姿势"}
    fps=24
    teal="#60e0c2"
    white="#eaf2ff"
    muted="#a1b3cb"
    trace=[]
    samples=[]
    for name in stages:
        count=round(fps*report["legs"][name]["seconds"])
        values=frames[name]
        for idx in np.linspace(0,len(values)-1,count).round().astype(int):
            angles=values[idx]
            d.qpos[:]=np.radians(angles)
            mj.mj_forward(m,d)
            g=d.geom("gripper")
            tip=g.xpos+g.xmat.reshape(3,3)[:,2]*m.geom("gripper").size[2]
            xy=(tip-d.body("left_base").xpos)[:2]*1000
            samples.append((name,angles,xy))
            if name=="outbound":
                trace.append(xy)
    dest=folder/"unloaded-swing.mp4"
    proc=subprocess.Popen(["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24",
        "-s","1120x680","-r",str(fps),"-i","-","-c:v","libx264","-crf","17","-pix_fmt","yuv420p",
        "-movflags","+faststart",str(dest)],stdin=subprocess.PIPE)
    try:
        with mj.Renderer(m,height=500,width=600) as renderer:
            for i,(name,angles,xy) in enumerate(samples):
                d.qpos[:]=np.radians(angles)
                mj.mj_forward(m,d)
                renderer.update_scene(d,camera=cam)
                img=Image.new("RGB",(1120,680),"#0c1623")
                img.paste(Image.fromarray(renderer.render()),(22,92))
                dr=ImageDraw.Draw(img)
                def text(x,y,s,size=17,c=white):
                    dr.text((x,y),s,font=fonts[size],fill=c)
                text(32,22,"卸拍空挥   /   J1 单轴往返",28)
                text(823,30,"MuJoCo  离线仿真   ·   无真机动作",15,teal)
                text(43,108,"夹爪包围盒",17,teal)
                text(43,136,"已移除纸板模型",15,muted)
                text(665,94,stages[name],24)
                text(666,146,"J1 相对转角",17,muted)
                text(661,174,f"{angles[0]-q[0]:+.1f}°",38,teal)
                text(879,146,"该段最小间隙",17,muted)
                gap=report["legs"][name]["min_gap_mm"]
                text(876,180,f"{gap:.2f} mm",28,teal if gap>=8 else "#ffca6a")
                text(666,250,"俯视图   /   夹爪指尖",17,muted)
                def pos(v):
                    return tuple(np.int32([773-1.38*v[1],337-1.38*v[0]]))
                base=pos(np.zeros(2))
                for radius in (50,100,150):
                    r=radius*1.38
                    dr.arc([base[0]-r,base[1]-r,base[0]+r,base[1]+r],-12,98,fill="#2b4056",width=2)
                dr.line([base,pos(xy)],fill="#bdcce1",width=4)
                dr.line([pos(v) for v in trace],fill=teal,width=5)
                for pt,col in ((base,white),(pos(xy),"#ffca6a")):
                    dr.ellipse((pt[0]-7,pt[1]-7,pt[0]+7,pt[1]+7),fill=col)
                text(base[0]-25,base[1]-34,"底座",15)
                text(666,558,f"挥出位移 {report['legs']['outbound']['tip_travel_mm']:.1f} mm    ·    仅仿真间隙 {report['tool_threshold_mm']:g} mm",17,muted)
                dr.line([(30,613),(1090,613)],fill="#2e445a",width=5)
                dr.line([(30,613),(30+1060*(i+1)/len(samples),613)],fill=teal,width=5)
                text(32,631,"历史角度起点   /   仿真假定伺服参数，无法验证真机偏移或现场净空。",15,muted)
                text(1000,631,f"{(i+1)/fps:.2f} s",15)
                proc.stdin.write(img.tobytes())
                if i==round(fps*4):
                    img.save(folder/"unloaded-swing.png")
    finally:
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("FFmpeg 编码失败")
    print(dest,source)


if __name__=="__main__":
    settings=[yaml.safe_load((ROOT/f"config/{n}.yaml").read_text(encoding="utf-8-sig"))
              for n in ("hardware","play")]
    render(ROOT/"artifacts/play",*settings)
