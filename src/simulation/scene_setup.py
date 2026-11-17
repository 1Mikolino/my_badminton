# -*- coding: utf-8 -*-
"""场景加载 / 复位 / 名称查找的公共工具。

阶段 1 之后所有脚本（底盘控制、臂控制、闭环、对战）都从这里拿，
避免复位逻辑重复实现。

坐标约定见 constants.py。
"""

from pathlib import Path

import numpy as np
import mujoco

import constants as C

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MATCH_XML = PROJECT_ROOT / "models" / "match_scene.xml"

# 羽毛球出场默认位置（在空中，不会砸到机器人）
BALL_DEFAULT_POS = (1.2, 0.0, 2.2)


# ======================================================================
# 名称 → id
# ======================================================================
def jid(model, name):
    j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if j < 0:
        raise KeyError(f"找不到关节 {name}")
    return j


def bid(model, name):
    b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    if b < 0:
        raise KeyError(f"找不到 body {name}")
    return b


def gid(model, name):
    g = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    if g < 0:
        raise KeyError(f"找不到 geom {name}")
    return g


def aid(model, name):
    a = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
    if a < 0:
        raise KeyError(f"找不到执行器 {name}")
    return a


# ======================================================================
# 写状态
# ======================================================================
def set_joint(data, model, name, value):
    data.qpos[model.jnt_qposadr[jid(model, name)]] = value


def set_ctrl(model, data, name, value):
    data.ctrl[aid(model, name)] = value


# ======================================================================
# 加载 / 复位
# ======================================================================
def load_match_model(xml_path=None):
    """加载双人对战场景，并把 physics.yaml 的重力/步长注入进去。"""
    from config import load_yaml

    path = Path(xml_path) if xml_path else MATCH_XML
    model = mujoco.MjModel.from_xml_path(str(path))
    phys = load_yaml(PROJECT_ROOT / "config" / "physics.yaml")
    model.opt.gravity[:] = [0.0, 0.0, -phys["gravity"]]
    model.opt.timestep = phys["sim_dt"]
    return model


def reset_scene(model, data, ball_pos=BALL_DEFAULT_POS, ball_vel=(0.0, 0.0, 0.0)):
    """把两个机器人摆回 home 姿态、球放到指定位置。

    机械臂用【力矩执行器】，所以复位后要给上重力补偿力矩，
    否则没有控制器时手臂会被重力拽下去。
    """
    mujoco.mj_resetData(model, data)

    for side in ("left", "right"):
        p = side[0]
        yaw = np.radians(C.ROBOT_HOME_YAW[side])
        set_joint(data, model, f"{p}_cx", 0.0)
        set_joint(data, model, f"{p}_cy", 0.0)
        set_joint(data, model, f"{p}_j1", yaw)
        set_joint(data, model, f"{p}_j2", 0.0)
        set_joint(data, model, f"{p}_j3", 0.0)

        set_ctrl(model, data, f"{p}_cx_vel", 0.0)
        set_ctrl(model, data, f"{p}_cy_vel", 0.0)
        set_ctrl(model, data, f"{p}_j1_tau", 0.0)
        set_ctrl(model, data, f"{p}_j2_tau", 0.0)
        set_ctrl(model, data, f"{p}_j3_tau", 0.0)

    set_ball(data, model, ball_pos, ball_vel)
    mujoco.mj_forward(model, data)

    # 机械臂：用 MuJoCo 的偏置力（重力+科氏力）做前馈，稳稳托住当前姿态
    hold_pose(model, data)


def hold_pose(model, data, kd=2.0):
    """给机械臂施加"抵消重力 + 阻尼"的力矩，让它保持当前姿态。

    没有控制器参与时（例如纯场景演示、或底盘在跑位）用它托住手臂。
    只补重力是不够的：手臂会自由晃动，反作用力会扰动底盘，
    所以再加一项 -kd·q̇ 把关节速度压下去。
    """
    for side in ("left", "right"):
        p = side[0]
        for jn, an in ((f"{p}_j1", f"{p}_j1_tau"),
                       (f"{p}_j2", f"{p}_j2_tau"),
                       (f"{p}_j3", f"{p}_j3_tau")):
            j = jid(model, jn)
            dof = model.jnt_dofadr[j]
            set_ctrl(model, data, an,
                     float(data.qfrc_bias[dof] - kd * data.qvel[dof]))


def set_ball(data, model, pos, vel=(0.0, 0.0, 0.0)):
    """设置羽毛球的位置与速度。"""
    j = jid(model, "ball_free")
    qa = model.jnt_qposadr[j]
    data.qpos[qa + 0:qa + 3] = np.asarray(pos, dtype=float)
    data.qpos[qa + 3:qa + 7] = [1.0, 0.0, 0.0, 0.0]     # 单位四元数
    va = model.jnt_dofadr[j]
    data.qvel[va + 0:va + 3] = np.asarray(vel, dtype=float)
    data.qvel[va + 3:va + 6] = 0.0


def ball_state(data, model):
    """读羽毛球的 (位置, 速度)。"""
    j = jid(model, "ball_free")
    qa = model.jnt_qposadr[j]
    va = model.jnt_dofadr[j]
    return data.qpos[qa:qa + 3].copy(), data.qvel[va:va + 3].copy()


def apply_ball_drag(data, model, phys, body_id=None):
    """给羽毛球施加空气阻力：F = -½·ρ·Cd(|v|)·A·|v|·v

    Cd 复用 physics.drag_coefficient()，保证与轨迹预测公式一致。
    """
    import physics

    b = bid(model, "shuttlecock") if body_id is None else body_id
    _, vel = ball_state(data, model)
    speed = float(np.linalg.norm(vel))
    if speed < 1e-9:
        data.xfrc_applied[b, :] = 0.0
        return
    area = np.pi * phys["radius"] ** 2
    cd = float(physics.drag_coefficient(speed, phys))
    data.xfrc_applied[b, 0:3] = -0.5 * phys["air_density"] * cd * area * speed * vel
    data.xfrc_applied[b, 3:6] = 0.0
