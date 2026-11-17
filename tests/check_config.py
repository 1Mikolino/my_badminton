# -*- coding: utf-8 -*-
"""M1 · 配置层自检：load_yaml 的加载、缺失、解析失败三条路径。

用法：
    python tests/check_config.py

（这是 M1 的第一个脚本，原来是个临时打印脚本；现在改成正式自检，
  保证「配置全都能加载 + 缺文件/坏 YAML 会明确报错」这两件事真的成立。）
"""

import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src" / "simulation"))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import config


_results = []


def check(name, ok, detail=""):
    _results.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    if detail:
        print(f"         {detail}")
    return ok


def section(title):
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


# 每个配置文件必须有的键（少一个都说明下游会 KeyError）
REQUIRED = {
    "physics.yaml": ["gravity", "air_density", "mass", "radius",
                     "cd_low", "cd_high", "transition_speed"],
    "perception.yaml": ["fps", "delay_frames", "detection_prob", "noise_std"],
    "chassis.yaml": ["profiles"],
    "arm.yaml": ["link_length", "base_length",
                 "max_angular_speed", "max_linear_speed"],
    "target_zones.yaml": None,          # 顶层就是各个目标区，只检查非空
}


def main():
    section("M1 · 配置层验收自检")
    cfg_dir = PROJECT_ROOT / "config"

    # ------------------------------------------------------------------
    section("【1】所有配置文件都能加载")
    # ------------------------------------------------------------------
    loaded = {}
    for name in REQUIRED:
        path = cfg_dir / name
        try:
            loaded[name] = config.load_yaml(path)
            check(f"{name} 加载成功", True, f"{len(loaded[name])} 个顶层键")
        except Exception as e:              # noqa: BLE001 —— 这里就要看任何异常
            check(f"{name} 加载成功", False, f"{type(e).__name__}: {e}")

    # ------------------------------------------------------------------
    section("【2】必需字段齐全")
    # ------------------------------------------------------------------
    for name, keys in REQUIRED.items():
        if name not in loaded:
            continue
        if keys is None:
            check(f"{name} 非空", bool(loaded[name]),
                  f"顶层键 {list(loaded[name])[:6]}")
            continue
        missing = [k for k in keys if k not in loaded[name]]
        check(f"{name} 包含 {len(keys)} 个必需字段", not missing,
              f"缺 {missing}" if missing else "全部存在")

    # ------------------------------------------------------------------
    section("【3】物理参数取值合理")
    # ------------------------------------------------------------------
    if "physics.yaml" in loaded:
        ph = loaded["physics.yaml"]
        check("重力在 [0, 20] m/s²", 0.0 < float(ph["gravity"]) <= 20.0,
              f"gravity = {ph['gravity']}")
        check("球质量在 [0.001, 0.1] kg", 0.001 <= float(ph["mass"]) <= 0.1,
              f"mass = {ph['mass']} kg")
        check("球半径在 [0.01, 0.1] m", 0.01 <= float(ph["radius"]) <= 0.1,
              f"radius = {ph['radius']} m")
        check("阻力系数 0 < cd_low ≤ cd_high",
              0.0 < float(ph["cd_low"]) <= float(ph["cd_high"]),
              f"cd_low = {ph['cd_low']}, cd_high = {ph['cd_high']}")
        check("过渡速度 > 0", float(ph["transition_speed"]) > 0.0,
              f"transition_speed = {ph['transition_speed']}")

    # ------------------------------------------------------------------
    section("【4】底盘 / 机械臂约束自洽")
    # ------------------------------------------------------------------
    if "chassis.yaml" in loaded:
        profs = loaded["chassis.yaml"]["profiles"]
        check("至少有一个底盘档位", bool(profs), f"档位 {list(profs)}")
        ok = True
        for pname, p in profs.items():
            for key in ("max_vx", "max_vy", "max_accel", "x_range", "y_range"):
                if key not in p:
                    ok = False
            for key in ("x_range", "y_range"):
                lo, hi = p[key]
                if not lo < hi:
                    ok = False
            if p["max_vx"] <= 0 or p["max_accel"] <= 0:
                ok = False
        check("每个档位都有速度/加速度/范围且上下界正确", ok)

    if "arm.yaml" in loaded:
        a = loaded["arm.yaml"]
        check("base_length < link_length（伸缩行程为正）",
              0.0 < float(a["base_length"]) < float(a["link_length"]),
              f"base {a['base_length']} m → 最大 {a['link_length']} m")
        check("两个速度上限都为正",
              float(a["max_angular_speed"]) > 0 and float(a["max_linear_speed"]) > 0,
              f"角 {a['max_angular_speed']} rad/s，线 {a['max_linear_speed']} m/s")

    # ------------------------------------------------------------------
    section("【5】错误路径：缺文件 / 坏 YAML 都要明确报错")
    # ------------------------------------------------------------------
    try:
        config.load_yaml(cfg_dir / "hysics.yaml")     # 故意的错名字
        check("缺文件抛 FileNotFoundError", False, "居然没报错")
    except FileNotFoundError as e:
        check("缺文件抛 FileNotFoundError", True, str(e))
    except Exception as e:                             # noqa: BLE001
        check("缺文件抛 FileNotFoundError", False, f"抛的是 {type(e).__name__}")

    with tempfile.TemporaryDirectory() as td:
        bad = Path(td) / "bad.yaml"
        bad.write_text("a: [1, 2\nb: : oops\n", encoding="utf-8")
        try:
            config.load_yaml(bad)
            check("坏 YAML 抛 ValueError", False, "居然没报错")
        except ValueError as e:
            check("坏 YAML 抛 ValueError", True, str(e).splitlines()[0])
        except Exception as e:                         # noqa: BLE001
            check("坏 YAML 抛 ValueError", False, f"抛的是 {type(e).__name__}")

    # ------------------------------------------------------------------
    n_pass = sum(_results)
    n_all = len(_results)
    print()
    print("=" * 72)
    print(f"结果：{n_pass} / {n_all} 项通过")
    print("=" * 72)
    print("M1 配置层验收通过 ✅" if n_pass == n_all else "存在未通过项 ❌")
    return 0 if n_pass == n_all else 1


if __name__ == "__main__":
    sys.exit(main())
