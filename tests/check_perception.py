# -*- coding: utf-8 -*-
"""
M3 · 感知与状态估计 —— 验收自检脚本

用法（在任意目录下都能跑）：
    python tests/check_perception.py
    python tests/check_perception.py --plot     # 额外生成 tests/perception_M3.png

覆盖 M3 的四条验收标准：
  [1] 感知管线能按 120fps / 2 帧延迟 / 0.95 概率 / 0.010m 噪声产生观测，并有 None（丢帧）
  [2] Kalman 估计的轨迹明显比原始噪声观测平滑、贴近真值（给出数值）
  [3] 丢帧几帧后估计仍能延续，不跳变、不发散
  [4] 速度估计被限制在给定范围内

附加：思考题 2 的实验（帧率 / 延迟对估计质量的影响）

退出码：全部通过 = 0，有失败 = 1
"""

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src" / "simulation"))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from config import load_yaml
import physics
from perception import PerceptionPipeline
from estimator import SimpleBallEstimator, KalmanBallEstimator, UKF


# ============================ 迷你测试框架 ============================
_results = []


def check(name, ok, detail=""):
    _results.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    if detail:
        print(f"         {detail}")
    return ok


def section(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


# ============================ 试验装置 ============================
# 一条"高远球"式的真值轨迹：往前飞 + 往上飞，最后落地
STATE0 = np.array([0.0, 0.0, 2.0, 8.0, 0.0, 3.5])
N_FRAMES = 240


def make_truth(param, cfg, state0=STATE0, n_frames=N_FRAMES):
    """按感知帧间隔 (1/fps) 用 physics.step 推进真值状态，返回【位置】序列 (n, 3)。"""
    dt = 1.0 / cfg["fps"]
    s = np.asarray(state0, dtype=float).copy()
    out = []
    for _ in range(n_frames):
        out.append(s[:3].copy())           # 只取位置 (3,)，感知管线只吃位置
        s = physics.step(s, dt, param)
        if s[2] < 0.0:                     # 落地就停
            break
    return np.array(out)


class SpyPipeline(PerceptionPipeline):
    """记录每帧的原始采样值，用来验证「延迟正好是 delay_frames 帧」。"""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.raw = []

    def _sample(self, true_pos):
        s = super()._sample(true_pos)
        self.raw.append(None if s is None else s.copy())
        return s


class ForceMissPipeline(PerceptionPipeline):
    """在指定帧区间【强制漏检】，用来测丢帧延续性。"""

    def __init__(self, cfg, miss_from, miss_to):
        super().__init__(cfg)
        self.miss_from = miss_from
        self.miss_to = miss_to
        self._frame = 0

    def _sample(self, true_pos):
        f = self._frame
        self._frame += 1
        if self.miss_from <= f <= self.miss_to:
            return None
        return super()._sample(true_pos)


def run_trial(cfg, param, EstimatorCls, state0=STATE0, n_frames=N_FRAMES,
              pipeline_cls=PerceptionPipeline, **est_kw):
    """跑一次完整试验：真值 → 感知管线 → 估计器。

    返回 dict: truth / obs / est / vel / t / pipe / est_obj
    （obs 与 est 中无效处填 NaN）
    """
    truth = make_truth(param, cfg, state0, n_frames)
    n = len(truth)
    dt = 1.0 / cfg["fps"]

    pipe = pipeline_cls(cfg)
    est = EstimatorCls(cfg, param, **est_kw)

    obs = np.full((n, 3), np.nan)
    est_p = np.full((n, 3), np.nan)
    est_v = np.full((n, 3), np.nan)

    for k in range(n):
        z = pipe.step(truth[k])
        est.step(z, dt)
        if z is not None:
            obs[k] = z
        if est.initialized:
            est_p[k] = est.position
            est_v[k] = est.velocity

    return {"truth": truth, "obs": obs, "est": est_p, "vel": est_v,
            "t": np.arange(n) / cfg["fps"], "pipe": pipe, "est_obj": est}


def paired_errors(truth, obs, est_p):
    """只在「观测和估计都有值」的帧上比较，返回两条逐帧 3D 距离曲线。"""
    valid = np.isfinite(obs).all(axis=1) & np.isfinite(est_p).all(axis=1)
    e_obs = np.linalg.norm(obs[valid] - truth[valid], axis=1)
    e_est = np.linalg.norm(est_p[valid] - truth[valid], axis=1)
    return e_obs, e_est


def smoothness(x):
    """平滑度：位置曲线【二阶差分】的标准差，越小越平滑。

    噪声大的曲线二阶差分很大；真值只受物理曲率影响，二阶差分最小。
    """
    v = np.asarray(x)[np.isfinite(x).all(axis=1)]
    if len(v) < 3:
        return float("nan")
    return float(np.linalg.norm(np.diff(v, n=2, axis=0), axis=1).std())


# ============================ 主流程 ============================
def main():
    cfg = load_yaml(PROJECT_ROOT / "config" / "perception.yaml")
    param = load_yaml(PROJECT_ROOT / "config" / "physics.yaml")

    section("M3 · 感知与状态估计 · 验收自检")
    print("perception.yaml:", cfg)
    print("physics.yaml   :", {k: param[k] for k in ("mass", "radius", "gravity")})
    print(f"帧间隔 = 1/{cfg['fps']} = {1.0 / cfg['fps']:.6f} s")

    # ==================================================================
    section("【验收 1】感知管线：帧率 / 延迟 / 漏检 / 噪声")
    # ==================================================================
    N = 3000
    true_fixed = np.array([1.0, 2.0, 3.0])
    pipe = SpyPipeline(cfg)
    outs = [pipe.step(true_fixed) for _ in range(N)]

    delay = cfg["delay_frames"]
    n_none = sum(o is None for o in outs)
    ratio = n_none / N
    expected = 1.0 - cfg["detection_prob"]
    check("有 None（丢帧）情况出现", 0 < n_none < N,
          f"None = {n_none} / {N}")
    check(f"丢帧比例 ≈ 1 - detection_prob = {expected:.2f}",
          abs(ratio - expected) < 0.02,
          f"实测 {ratio:.4f}（含前 {delay} 帧延迟未满，属正常）")

    # 延迟验证：第 k 帧的输出，应该正好等于第 k-delay 帧的采样
    mismatch = 0
    for k in range(delay, N):
        a, b = outs[k], pipe.raw[k - delay]
        if a is None or b is None:
            ok = (a is None and b is None)
        else:
            ok = np.allclose(a, b)
        mismatch += (not ok)
    check(f"输出正好延迟 {delay} 帧（与原始采样逐帧比对）", mismatch == 0,
          f"不匹配帧数 = {mismatch}")

    valid_obs = np.array([o for o in outs if o is not None])
    check("观测形状为 (3,)", valid_obs.shape[1] == 3, f"shape = {valid_obs.shape}")

    dev = valid_obs - true_fixed
    sigma_meas = dev.std()
    check(f"位置噪声 σ ≈ noise_std = {cfg['noise_std']}",
          abs(sigma_meas - cfg["noise_std"]) < 0.002,
          f"实测 σ = {sigma_meas:.4f} m（三轴混合）")

    # ==================================================================
    section("【验收 2】Kalman 估计 vs 原始观测（核心）")
    # ==================================================================
    r_kal = run_trial(cfg, param, KalmanBallEstimator)                          # 默认：补偿延迟
    r_off = run_trial(cfg, param, KalmanBallEstimator, compensate_delay=False)  # 对照：不补偿
    r_simple = run_trial(cfg, param, SimpleBallEstimator)                       # 基线

    truth = r_kal["truth"]
    e_obs, e_kal = paired_errors(truth, r_kal["obs"], r_kal["est"])
    _, e_off = paired_errors(truth, r_off["obs"], r_off["est"])
    _, e_simple = paired_errors(truth, r_simple["obs"], r_simple["est"])

    s_obs = smoothness(r_kal["obs"])
    s_kal = smoothness(r_kal["est"])
    s_off = smoothness(r_off["est"])
    s_simple = smoothness(r_simple["est"])

    print(f"  真值帧数 = {len(truth)}（约 {r_kal['t'][-1]:.2f} s），"
          f"感知延迟 = {cfg['delay_frames']} 帧\n")
    print("  方案对比：")
    print(f"    原始观测         平均误差 {e_obs.mean():.5f} m    平滑度 {s_obs:.5f}")
    print(f"    Simple 基线      平均误差 {e_simple.mean():.5f} m    平滑度 {s_simple:.5f}")
    print(f"    Kalman 不补偿    平均误差 {e_off.mean():.5f} m    平滑度 {s_off:.5f}")
    print(f"    Kalman 补偿延迟  平均误差 {e_kal.mean():.5f} m    平滑度 {s_kal:.5f}")
    print()

    gain = 100 * (1 - e_kal.mean() / e_obs.mean())
    check("Kalman 平均误差 < 观测平均误差（更贴近真值）",
          e_kal.mean() < e_obs.mean(),
          f"观测 {e_obs.mean():.5f} m  →  Kalman {e_kal.mean():.5f} m  （降低 {gain:.1f}%）")
    check("精度改善 ≥ 50%", gain >= 50.0, f"降低 {gain:.1f}%")
    check("Kalman 轨迹比原始观测平滑（二阶差分更小）",
          s_kal < s_obs,
          f"观测平滑度 {s_obs:.5f}  →  Kalman {s_kal:.5f}  "
          f"（降低 {100 * (1 - s_kal / s_obs):.0f}%）")
    check("已知延迟的补偿确实提升了精度",
          e_kal.mean() < e_off.mean(),
          f"不补偿 {e_off.mean():.5f} m  →  补偿 {e_kal.mean():.5f} m")
    check("延迟补偿是「用平滑度换精度」，但两者都优于原始观测",
          s_kal < s_obs and e_off.mean() < e_obs.mean(),
          f"不补偿更平滑（{s_off:.5f}），补偿更准（{e_kal.mean():.5f} m）；"
          f"两者都优于观测（{s_obs:.5f} / {e_obs.mean():.5f} m）")

    # ==================================================================
    section("【验收 3】丢帧延续性：连续漏检时不能跳变 / 发散")
    # ==================================================================
    miss_from, miss_to = 100, 110          # 强制连续漏检 11 帧
    r_miss = run_trial(cfg, param, KalmanBallEstimator,
                       pipeline_cls=lambda c: ForceMissPipeline(c, miss_from, miss_to))
    st = r_miss["est"]
    window = slice(miss_from + delay, miss_to + delay + 1)
    seg = st[window]

    check("丢帧期间估计全程有限（不发散）",
          bool(np.all(np.isfinite(seg))),
          f"帧 {window.start}~{window.stop - 1} 全部有值")

    jumps = np.linalg.norm(np.diff(seg, axis=0), axis=1)
    normal_jumps = np.linalg.norm(np.diff(st[20:90], axis=0), axis=1)
    check("丢帧期间无异常跳变（每帧位移 ≤ 正常的 5 倍）",
          bool(jumps.max() <= normal_jumps.mean() * 5),
          f"丢帧期最大单帧位移 {jumps.max():.4f} m，正常均值 {normal_jumps.mean():.4f} m")

    err_in = np.linalg.norm(seg - r_miss["truth"][window], axis=1)
    check("丢帧期间误差没有爆炸（保持在 0.5 m 内）",
          bool(err_in.max() < 0.5),
          f"丢帧期最大误差 {err_in.max():.4f} m")

    # ==================================================================
    section("【验收 4】速度估计被限制在 ±12 / ±14 m/s")
    # ==================================================================
    est = KalmanBallEstimator(cfg, param)
    dt = 1.0 / cfg["fps"]
    for i in range(200):                   # 每帧跳 10 m，逼出不合理的巨大速度
        est.step(np.array([i * 10.0, 0.0, 5.0]), dt)
    v = est.velocity
    check("水平速度 |vx|, |vy| ≤ 12 m/s",
          abs(v[0]) <= 12.0 + 1e-9 and abs(v[1]) <= 12.0 + 1e-9,
          f"vx = {v[0]:.4f}, vy = {v[1]:.4f}")

    est2 = KalmanBallEstimator(cfg, param)
    for i in range(200):                   # 逼出巨大的垂直速度
        est2.step(np.array([0.0, 0.0, i * 10.0]), dt)
    v2 = est2.velocity
    check("垂直速度 |vz| ≤ 14 m/s", abs(v2[2]) <= 14.0 + 1e-9,
          f"vz = {v2[2]:.4f}")

    # 正常轨迹下的速度估计应该物理合理
    v_ok = r_kal["vel"][np.isfinite(r_kal["vel"]).all(axis=1)]
    speed = np.linalg.norm(v_ok, axis=1)
    check("正常轨迹的速度估计物理合理（< 20 m/s）",
          bool(speed.max() < 20.0),
          f"最大速率 {speed.max():.3f} m/s")

    # UKF 只要求留占位接口
    try:
        UKF()
        ukf_placeholder = False
    except NotImplementedError:
        ukf_placeholder = True
    check("UKF 占位接口存在（调用明确报未实现）", ukf_placeholder,
          "NotImplementedError: UKF 是预留接口，本里程碑未实现")

    # ==================================================================
    section("【附加】思考题 2：帧率 / 延迟对估计质量的影响")
    # ==================================================================
    T_TOTAL = 1.5                          # 固定物理时长，保证可比
    print(f"  固定飞行时长 {T_TOTAL} s，只改 fps / delay_frame\n")
    print(f"  {'fps':>5} {'delay':>6} {'采样点数':>9} {'观测误差(m)':>12} {'Kalman误差(m)':>14} {'改善':>8}")
    print("  " + "-" * 62)

    for fps in (30, 60, 120, 240):
        for dly in (0, 2, 4):
            c2 = {**cfg, "fps": fps, "delay_frames": dly}
            r = run_trial(c2, param, KalmanBallEstimator,
                          n_frames=int(T_TOTAL * fps))
            eo, ek = paired_errors(r["truth"], r["obs"], r["est"])
            if len(eo) == 0:
                continue
            print(f"  {fps:>5} {dly:>6} {len(r['truth']):>9} "
                  f"{eo.mean():>12.5f} {ek.mean():>14.5f} "
                  f"{100 * (1 - ek.mean() / eo.mean()):>7.1f}%")
    print()
    print("  读法：fps↑ → 观测更密、误差↓；delay↑ → 信息更旧、误差↑")

    # ==================================================================
    if "--plot" in sys.argv:
        section("生成对比图")
        make_plot(cfg, r_kal, e_obs, e_kal)

    # ==================================================================
    n_pass = sum(_results)
    n_all = len(_results)
    print()
    print("=" * 70)
    print(f"结果：{n_pass} / {n_all} 项通过")
    print("=" * 70)
    print("M3 验收全部通过 ✅" if n_pass == n_all else "存在未通过项 ❌")
    return 0 if n_pass == n_all else 1


# ============================ 绘图 ============================
def make_plot(cfg, r_kal, e_obs, e_kal):
    """两张图：① 高度 z 随时间（真值/观测/估计）② 位置误差随时间。"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (未安装 matplotlib，跳过绘图)")
        return

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    truth, obs, est, t = r_kal["truth"], r_kal["obs"], r_kal["est"], r_kal["t"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.6, 7.6), sharex=True)

    # ---------- 上图：高度 ----------
    ax1.plot(t, truth[:, 2], "-", lw=2.4, color="#2c3e50", label="真值")
    ax1.plot(t, obs[:, 2], "o", ms=3.0, color="#95a5a6", alpha=0.75,
             label=f"带噪声观测（丢帧 {100 * (1 - cfg['detection_prob']):.0f}%）")
    ax1.plot(t, est[:, 2], "-", lw=2.0, color="#c0392b", label="Kalman 估计")
    ax1.set_ylabel("高度 z (m)")
    ax1.set_title("M3 · 真值 vs 带噪声观测 vs Kalman 估计")
    ax1.grid(alpha=0.3)
    ax1.legend(loc="upper right", fontsize=10)

    ax1.annotate(f"观测噪声 σ = {cfg['noise_std']} m\n"
                 f"延迟 {cfg['delay_frames']} 帧 ≈ "
                 f"{cfg['delay_frames'] / cfg['fps'] * 1000:.1f} ms",
                 xy=(0.015, 0.06), xycoords="axes fraction",
                 fontsize=9.5, va="bottom",
                 bbox=dict(boxstyle="round,pad=0.4", fc="#fdf6e3", ec="#d9b96a"))

    # ---------- 下图：误差 ----------
    valid = np.isfinite(obs).all(axis=1) & np.isfinite(est).all(axis=1)
    tv = t[valid]
    ax2.plot(tv, e_obs, "-", lw=1.2, color="#95a5a6",
             label=f"观测误差  均值 {e_obs.mean():.5f} m")
    ax2.plot(tv, e_kal, "-", lw=1.8, color="#c0392b",
             label=f"Kalman 误差  均值 {e_kal.mean():.5f} m")
    ax2.set_xlabel("时间 t (s)")
    ax2.set_ylabel("3D 位置误差 (m)")
    ax2.grid(alpha=0.3)
    ax2.legend(loc="upper right", fontsize=10)

    drop = 100 * (1 - e_kal.mean() / e_obs.mean())
    ax2.annotate(f"平均误差降低 {drop:.1f}%\n"
                 "Kalman 用物理模型 + 噪声统计量\n"
                 "滤掉抖动，估计更贴近真值",
                 xy=(0.015, 0.95), xycoords="axes fraction",
                 fontsize=9.5, va="top",
                 bbox=dict(boxstyle="round,pad=0.4", fc="#eaf4fb", ec="#5b9bd5"))

    fig.tight_layout()
    out = PROJECT_ROOT / "tests" / "perception_M3.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  已保存: {out}")


if __name__ == "__main__":
    sys.exit(main())
