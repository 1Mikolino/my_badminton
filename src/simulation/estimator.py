# -*- coding: utf-8 -*-
"""M3 · 状态估计器 —— 从不完美的观测里估计球的【位置 + 速度】。

两类估计器：
  SimpleBallEstimator  —— 基线：观测直接用，丢帧时匀速外推
  KalmanBallEstimator  —— 6 状态 Kalman：预测用 M2 的 RK4，更新用位置观测
  UKF                  —— 占位接口（本里程碑不要求实现）

状态向量统一为 `[px, py, pz, vx, vy, vz]`（与 physics.py 一致）。
"""

import numpy as np

import physics


# ======================================================================
# 公共基类
# ======================================================================
class _BaseEstimator:
    """估计器公共部分：状态容器、速度限幅、统一对外接口。"""

    # 速度限制（M3 规格：水平 ±12 m/s、垂直 ±14 m/s）
    V_LIMIT = np.array([12.0, 12.0, 14.0])

    def __init__(self, cfg, param):
        self.cfg = cfg                 # perception.yaml
        self.param = param             # physics.yaml
        self.x = np.zeros(6)           # [px,py,pz, vx,vy,vz]
        self.initialized = False       # 还没吃到第一个观测之前为 False

    # ---------------- 对外接口 ----------------
    @property
    def position(self):
        """当前估计的球位置 (3,)"""
        return self.x[:3].copy()

    @property
    def velocity(self):
        """当前估计的球速度 (3,)"""
        return self.x[3:6].copy()

    @property
    def state(self):
        """完整 6 状态 (6,)"""
        return self.x.copy()

    def step(self, z, dt):
        """走一拍：先预测，再用观测更新。z 为 (3,) 或 None（丢帧）。"""
        if self.initialized:           # 没初始化时先别预测（状态是零向量，没意义）
            self.predict(dt)
        self.update(z, dt)
        return self.position

    # ---------------- 内部工具 ----------------
    def _clip_velocity(self):
        """把速度夹到允许范围内，防止估计发散（验收第 4 条）。"""
        self.x[3:6] = np.clip(self.x[3:6], -self.V_LIMIT, self.V_LIMIT)

    def reset(self):
        """清空估计状态（新的一球开始时调用，否则会带着上一球的历史）。"""
        self.x = np.zeros(6)
        self.P = np.eye(6)
        self.initialized = False

    # ---------------- 子类必须实现 ----------------
    def predict(self, dt):
        raise NotImplementedError

    def update(self, z, dt):
        raise NotImplementedError


# ======================================================================
# ① 基线估计器
# ======================================================================
class SimpleBallEstimator(_BaseEstimator):
    """最简单能跑的版本，用作 Kalman 的对照组。

    位置：直接吃观测；丢帧时用匀速外推顶住。
    速度：用相邻两次观测做差分，再做指数平滑（EMA）。
    """

    def __init__(self, cfg, param, alpha=0.35):
        super().__init__(cfg, param)
        self.alpha = alpha             # 速度平滑系数：越大越信新观测
        self._z_prev = None            # 上一次观测
        self._t_since_obs = 0.0        # 距上次观测过了多久（丢帧时会变大）

    def predict(self, dt):
        """匀速外推：位置 += 速度 × dt"""
        self.x[:3] = self.x[:3] + self.x[3:6] * dt

    def update(self, z, dt):
        if z is None:                  # 丢帧：什么都不做，靠 predict 顶住
            self._t_since_obs += dt
            return

        z = np.asarray(z, dtype=float)
        self._t_since_obs += dt

        if not self.initialized:
            self.x[:3] = z
            self.x[3:6] = 0.0
            self._z_prev = z.copy()
            self._t_since_obs = 0.0
            self.initialized = True
            return

        # 用两次观测的位置差反推速度（丢帧时 t_since_obs 更大，差分仍正确）
        v_meas = (z - self._z_prev) / max(self._t_since_obs, 1e-9)
        self.x[3:6] = (1.0 - self.alpha) * self.x[3:6] + self.alpha * v_meas
        self._clip_velocity()

        self.x[:3] = z
        self._z_prev = z.copy()
        self._t_since_obs = 0.0


# ======================================================================
# ② Kalman 估计器
# ======================================================================
class KalmanBallEstimator(_BaseEstimator):
    """6 状态 Kalman 滤波。

    预测：状态用 M2 的非线性 RK4（重力 + 阻力）传播；
          协方差用线性匀速（CV）近似 F = [[I, dt·I], [0, I]] 传播。
    更新：观测是位置 (3 维)，H = [I₃ | 0₃]；丢帧时跳过更新（只预测）。

    延迟补偿（compensate_delay=True）：
        感知管线吐出的观测描述的是 `delay_frames` 帧【之前】的世界。
        既然是【已知的固定延迟】，就可以用物理模型把它往前推到当前时刻再做更新，
        这样就不会把"信息陈旧"误当成"球在这个位置"。
        关掉它（False）能直观看到"估计滞后于真值"的现象。
    """

    def __init__(self, cfg, param, q_pos=1e-8, q_vel=1e-4, compensate_delay=True):
        super().__init__(cfg, param)
        noise = cfg["noise_std"]
        self.R = np.eye(3) * noise ** 2                 # 观测噪声协方差
        self.Q = np.diag([q_pos] * 3 + [q_vel] * 3)     # 过程噪声协方差
        self.P = np.eye(6)                              # 状态协方差
        self.delay = cfg["delay_frames"] / cfg["fps"]   # 感知延迟（秒）
        self.compensate_delay = compensate_delay

    # ---------------- 预测 ----------------
    def predict(self, dt):
        # ① 状态均值：走完整物理（非线性）
        self.x = physics.step(self.x, dt, self.param)

        # ② 协方差：线性匀速近似
        F = np.eye(6)
        F[0:3, 3:6] = np.eye(3) * dt
        self.P = F @ self.P @ F.T + self.Q

    # ---------------- 更新 ----------------
    def update(self, z, dt=0.0):
        if z is None:
            return                       # 丢帧：不更新，让 P 自己涨（表示"越来越不确定"）

        z = np.asarray(z, dtype=float)

        if not self.initialized:
            self.x[:3] = z
            self.x[3:6] = 0.0
            # 位置刚测到（较确定），速度完全未知（给大不确定度，让后面几帧去学）
            self.P = np.diag([self.cfg["noise_std"] ** 2] * 3 + [50.0] * 3)
            self.initialized = True
            return

        if self.compensate_delay and self.delay > 0.0:
            z = self._compensate(z)      # 把"几帧前"的观测推到当前时刻

        H = np.hstack([np.eye(3), np.zeros((3, 3))])     # 只观测位置
        y = z - H @ self.x                               # 创新（残差）
        S = H @ self.P @ H.T + self.R                    # 创新协方差
        K = self.P @ H.T @ np.linalg.inv(S)              # 卡尔曼增益

        self.x = self.x + K @ y

        # Joseph 形式更新协方差，比 (I-KH)P 数值上更稳定
        I_KH = np.eye(6) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T

        self._clip_velocity()

    # ---------------- 已知延迟的前向补偿 ----------------
    def _compensate(self, z):
        """把"delay 秒前的观测"往前推到当前时刻。

        位置用观测值，速度借用当前估计，然后用 physics 的 RK4 推 delay 秒。
        比线性外推 `z + v·Δt` 更准——因为走的是真实的重力+阻力动力学。
        """
        s = np.concatenate([np.asarray(z, dtype=float), self.x[3:6]])
        s = physics.step(s, self.delay, self.param)
        return s[:3]


# ======================================================================
# ③ UKF 占位
# ======================================================================
class UKF:
    """无迹卡尔曼滤波 —— 占位接口，本里程碑不要求实现。

    将来要用时，可以基于 filterpy 的 UnscentedKalmanFilter 实现：
        points = MerweScaledSigmaPoints(n=6, alpha=0.1, beta=2.0, kappa=0)
        ukf = UnscentedKalmanFilter(dim_x=6, dim_z=3, dt=1/fps,
                                    fx=状态转移, hx=lambda s: s[:3], points=points)
    """

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "UKF 是预留接口，本里程碑未实现；请使用 KalmanBallEstimator。"
        )
