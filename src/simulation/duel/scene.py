"""Standalone MuJoCo plant. SI units, X positive on the left, as in constants.py."""
from math import cos, sin, pi, sqrt
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT / "models/mycobot280"
SIDES = ("left", "right")
SIGN = {"left": 1, "right": -1}
TRIM = 0.003  # URDF J6 to the DH diagram's tool origin
HALF_FACE = 0.002


def settings():
    def read(name):
        return yaml.safe_load((ROOT / f"config/{name}.yaml").read_text(encoding="utf8"))
    return read("duel"), read("physics"), read("perception")


def add(parent, tag, **attrs):
    def string(a):
        return " ".join(map(str, a)) if isinstance(a, (list, tuple, np.ndarray)) else str(a)
    return ET.SubElement(parent, tag, {k: string(v) for k, v in attrs.items()})


def origin(node):
    # URDF extrinsic XYZ. The vendor file rounds all quarter turns to 1.5708.
    pos = np.fromstring(node.get("xyz"), sep=" ")
    rpy = np.fromstring(node.get("rpy"), sep=" ")
    return dict(pos=pos, euler=np.round(rpy / (pi / 2)) * (pi / 2))


def detail(parent, **attrs):
    return add(parent, "geom", mass=0, contype=0, conaffinity=0, **attrs)


def rod(parent, a, b, r, color):
    detail(parent, type="capsule", fromto=[*a, *b], size=r, rgba=color)


def racket(parent, contact, side, cfg):
    length, radius, mass = cfg["tool_length"], cfg["face_radius"], cfg["tool_kg"]
    if not 0 < mass <= 0.250 or not length > radius > 0:
        raise ValueError("check tool length, radius and 250 g payload limit")
    color = "0.03 0.68 1 1" if side == "left" else "1 0.32 0.10 1"
    # Tool frame: shaft along flange +Z, string bed normal along -Y.
    tool = add(parent, "body", name=side+"_tool", pos=[0, 0, TRIM])
    add(tool, "site", name=side+"_flange", size=".001", rgba="0 0 0 0")
    add(tool, "geom", name=side+"_mount", type="cylinder", size=".016 .012",
        pos="0 0 .011", mass=mass*.25, rgba=".13 .16 .19 1")
    add(tool, "geom", name=side+"_shaft", type="capsule", size=".005",
        fromto=[0, 0, .018, 0, 0, length-radius], mass=mass*.2, rgba=".16 .2 .26 1")
    head = add(tool, "body", name=side+"_head", pos=[0, 0, length], euler=[pi/2, 0, 0])
    add(head, "site", name=side+"_center", size=".001", rgba="0 0 0 0")
    add(head, "geom", name=side+"_face", type="cylinder", size=[radius, HALF_FACE],
        mass=mass*.55, rgba=".83 .94 1 .12")
    add(contact, "pair", geom1="cork", geom2=side+"_face", condim=3,
        friction=[cfg["face_friction"]]*2 + [.001, .0001, .0001],
        solref=[-cfg["contact_stiffness"], -cfg["contact_damping"]],
        solimp=".95 .95 .001")
    for i in range(40):
        def pt(j):
            a = pi*j/20
            return [radius*cos(a), radius*sin(a), 0]
        rod(head, pt(i), pt(i+1), .0034, color)
    for x in np.linspace(-radius*.94, radius*.94, 17):
        y = sqrt(radius**2 - x**2)
        for a, b in [([x, -y, 0], [x, y, 0]), ([-y, x, 0], [y, x, 0])]:
            rod(head, a, b, .00065, ".87 .95 1 1")


def robot(world, actuators, contact, side, cfg, urdf, tool_builder=racket):
    sign = SIGN[side]
    base = add(world, "body", name=side+"_base", pos=[sign*cfg["base_x"], -sign*.06462, 0],
               euler=[0, 0, pi if sign > 0 else 0])
    add(contact, "exclude", body1=side+"_base", body2=side+"_j1")
    body = base
    for i, (link, joint) in enumerate(zip(urdf.findall("link")[1:], urdf.findall("joint"))):
        if i:
            name = f"{side}_j{i}"
            body = add(body, "body", name=name, **origin(joint.find("origin")))
            limits = np.radians(cfg["limits_deg"][i-1])
            add(body, "joint", name=name, type="hinge", axis=joint.find("axis").get("xyz"),
                range=limits, armature=cfg["armature"][i-1])
            torque = cfg["max_torque_nm"][i-1]
            add(actuators, "motor", joint=name, name=name, ctrlrange=[-torque, torque])
        mesh = f"joint{i+1}"
        add(body, "geom", name=f"{side}_link{i}", type="mesh", mesh=mesh,
            material=mesh, mass=cfg["link_kg"][i], **origin(link.find("visual/origin")))
    tool_builder(body, contact, side, cfg)


def shuttle(world, cfg, physics):
    bird = add(world, "body", name="shuttle", pos="0 0 .65")
    add(bird, "freejoint", name="flight")
    # Free joint at COM. Offset the contact to generate flip torque on impact.
    add(bird, "inertial", pos="0 0 0", mass=physics["mass"], diaginertia=cfg["shuttle_inertia"])
    bird = add(bird, "body", name="nose", pos=[0, 0, -cfg["cork_to_com"]])
    add(bird, "geom", name="cork", mass=0, type="sphere", size=cfg["cork_radius"],
        rgba="1 .96 .76 1")
    detail(bird, type="cylinder", size=".013 .004", pos="0 0 .009", rgba=".9 .18 .07 1")
    for i in range(16):
        a = pi*i/8
        b = a+pi/8
        end = [.032*cos(a), .032*sin(a), .069]
        rod(bird, [.010*cos(a), .010*sin(a), .010], end, .0017, "1 1 1 1")
        rod(bird, end, [.032*cos(b), .032*sin(b), .069], .001, ".84 1 .3 1")


def court(world, cfg):
    x, y, h = cfg["half_length"], cfg["half_width"], cfg["net_height"]
    add(world, "light", pos="-.6 -.65 1.8", dir=".22 .12 -1", diffuse=".55 .55 .55",
        type="directional")
    add(world, "light", pos="1 .4 1.5", dir="-.5 -.3 -1", diffuse=".4 .4 .4",
        castshadow="false")
    add(world, "geom", type="plane", name="floor", size="0 0 .05", rgba=".08 .12 .17 1")
    detail(world, type="box", size=[x, y, .001], pos="0 0 -.0008", rgba=".035 .34 .30 1")
    white = ".88 .96 1 1"
    for sign in [-1, 1]:
        for u in [x, .25*x]:
            detail(world, type="box", size=[.004, y, .0002], pos=[sign*u, 0, .0004], rgba=white)
        detail(world, type="box", size=[x, .004, .0002], pos=[0, sign*y, .0004], rgba=white)
        detail(world, type="box", size=[x*.375, .003, .0002], pos=[sign*x*.625, 0, .0004], rgba=white)
        add(world, "geom", name=f"post{sign}", type="cylinder", size=[.007, h/2],
            pos=[0, sign*y, h/2], rgba=".77 .8 .84 1")
    add(world, "geom", name="net", type="box", size=[.0015, y, h/2],
        pos=[0, 0, h/2], rgba=".08 .13 .18 .20")
    for z in np.arange(.025, h, .025):
        rod(world, [0, -y, z], [0, y, z], .00065, ".32 .42 .51 1")
    for v in np.arange(-y, y, .025):
        rod(world, [0, v, .005], [0, v, h], .00065, ".32 .42 .51 1")
    detail(world, type="box", size=[.002, y, .005], pos=[0, 0, h-.005], rgba=white)


def build(cfg, physics, *, single_tool=None):
    root = ET.Element("mujoco", model="myCobot 280 M5 | rally")
    add(root, "compiler", angle="radian", eulerseq="XYZ", assetdir=ASSETS)
    add(root, "option", timestep=cfg["step_s"], gravity=[0, 0, -physics["gravity"]],
        integrator="implicitfast", cone="elliptic")
    visual = add(root, "visual")
    add(visual, "global", offwidth=1280, offheight=720)
    add(visual, "headlight", ambient=".38 .38 .38", diffuse=".42 .42 .42")
    add(visual, "quality", shadowsize=2048)
    add(visual, "rgba", haze=".08 .12 .17 0")
    add(visual, "map", shadowclip=1.2)
    assets = add(root, "asset")
    add(assets, "texture", type="skybox", builtin="gradient", rgb1=".08 .12 .17",
        rgb2=".08 .12 .17", width=128, height=128)
    for i in range(1, 8):
        name = f"joint{i}"
        add(assets, "mesh", name=name, file=name+".msh", inertia="convex")
        add(assets, "texture", name=name, type="2d", file=name+".png")
        add(assets, "material", name=name, texture=name, specular=.22)
    world = add(root, "worldbody")
    motors = add(root, "actuator")
    contact = add(root, "contact")
    urdf = ET.parse(ASSETS / "mycobot_280_m5.urdf")
    if single_tool is None:
        court(world, cfg)
        for side in SIDES:
            robot(world, motors, contact, side, cfg, urdf)
        shuttle(world, cfg, physics)
    else:
        robot(world, motors, contact, "left", cfg, urdf, single_tool)
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def camera():
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.lookat[:] = [0, 0, .224]
    cam.distance, cam.azimuth, cam.elevation = 1.55, -84, -15
    return cam

