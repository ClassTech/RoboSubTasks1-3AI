#!/usr/bin/env python3
"""
Compares the low-level controllers, controller.SetpointController (PID depth, PD
heading, mixer) and mpc_controller.MPCController, on the same scenarios with the
same noisy sensors: the nominal sub, and subs with their dynamics varied as in
training (mass, drag, thrust, inertia; the controllers' own models and gains stay
nominal, so the variation is model error).

Scenarios (each from rest at 1.0 m depth):
  depth      a 0.5 m step down
  heading    a 90 deg turn
  hold       hold depth and heading for 20 s (the dance's stops need under 5 deg/s)
  surge      full surge for 10 s, holding depth and heading
  combined   a 90 deg turn and 0.3 m rise at once, at half surge

Usage: .venv/bin/python tools/compare_controllers.py --varied 40
"""
import argparse
import math
import os
import random
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import RandomizationConfig
from controller import SetpointController, angle_diff
from mpc_controller import MPCController
from sim_core import SubSim

START_DEPTH = 1.0


def make_sub(seed: int, varied: bool) -> SubSim:
    core = SubSim(detector_mode=None, rng=random.Random(seed), course="tasks")
    s = core.state
    s.x, s.y, s.z, s.heading = 5.0, 7.5, START_DEPTH, 0.0
    s.velocity_x = s.velocity_y = s.velocity_z = 0.0
    if varied:
        rng, rc, c = random.Random(seed + 1), RandomizationConfig(), core.config
        c.subInertia_Z *= rng.uniform(*rc.inertia_scale); c.subInertia_Y *= rng.uniform(*rc.inertia_scale)
        c.surgeDragCoeff *= rng.uniform(*rc.drag_scale); c.swayDragCoeff *= rng.uniform(*rc.drag_scale)
        c.heaveDragCoeff *= rng.uniform(*rc.drag_scale); c.angularDragCoeff_Z *= rng.uniform(*rc.drag_scale)
        c.angularDragCoeff_Y *= rng.uniform(*rc.drag_scale); c.thrusterMaxForce *= rng.uniform(*rc.thrust_scale)
        extra = c.subMass * (rng.uniform(*rc.mass_scale) - 1)
        c.subMass += extra; c.subVolume += extra / c.waterDensity
        core.net_buoyancy = c.subVolume * c.waterDensity * c.gravity - c.subMass * c.gravity
    return core


def fly(core, ctl, seconds: float, target_heading: float, target_depth: float, surge: float = 0.0,
        settle_first: float = 5.0):
    """Holds the start for settle_first s, then flies to the targets. Returns the trace after the change."""
    dt = core.config.physicsDt
    r = core.read_sensors(dt)
    trace, energy, h0 = [], 0.0, None   # Headings from the true heading at the change (the magnetometer has an offset)
    for i in range(int((settle_first + seconds) / dt)):
        t = i * dt - settle_first
        on = t >= 0
        cmd = ctl.update(dt, r.depth, r.depth_rate, r.heading, r.pitch, r.imu.gyro_y, r.imu.gyro_z,
                         target_heading if on else 0.0, target_depth if on else START_DEPTH, surge if on else 0.0)
        core.advance(dt, cmd)
        r = core.read_sensors(dt)
        if on:
            s = core.state
            h0 = s.heading if h0 is None else h0
            energy += dt * sum(abs(v) for v in (cmd.hfl, cmd.hfr, cmd.hal, cmd.har, cmd.vl, cmd.vr)) / 6
            trace.append((t, s.z + core.sensors.depth_offset, angle_diff(s.heading, h0), math.degrees(s.angular_velocity_z), s.pitch))
    return trace, energy


def settle_time(trace, err_fn, band: float) -> float:
    """The last time the error was outside the band."""
    return max((t for t, *rest in trace if abs(err_fn(rest)) > band), default=0.0)


def scenario(name: str, core, ctl) -> dict:
    if name == "depth":
        tr, e = fly(core, ctl, 10.0, 0.0, 1.5)
        return {"settle_s": settle_time(tr, lambda x: x[0] - 1.5, 0.02),
                "overshoot_cm": 100 * max(0.0, max(x[1] for x in tr) - 1.5),
                "heading_dev_deg": max(abs(angle_diff(x[2], 0.0)) for x in tr), "energy": e}
    if name == "heading":
        tr, e = fly(core, ctl, 12.0, 90.0, START_DEPTH)
        return {"settle_s": settle_time(tr, lambda x: angle_diff(x[1], 90.0), 2.0),
                "overshoot_deg": max(0.0, max(angle_diff(x[2], 0.0) for x in tr) - 90.0),
                "depth_dev_cm": 100 * max(abs(x[1] - START_DEPTH) for x in tr), "energy": e}
    if name == "hold":
        tr, e = fly(core, ctl, 20.0, 0.0, START_DEPTH)
        rates = [abs(x[3]) for x in tr]
        return {"yaw_rate_rms_dps": math.sqrt(statistics.mean(v * v for v in rates)), "yaw_rate_max_dps": max(rates),
                "still_share": sum(v < 5.0 for v in rates) / len(rates),
                "heading_rms_deg": math.sqrt(statistics.mean(angle_diff(x[2], 0.0) ** 2 for x in tr)),
                "depth_rms_cm": 100 * math.sqrt(statistics.mean((x[1] - START_DEPTH) ** 2 for x in tr)), "energy": e}
    if name == "surge":
        tr, e = fly(core, ctl, 10.0, 0.0, START_DEPTH, surge=1.0)
        return {"depth_dev_cm": 100 * max(abs(x[1] - START_DEPTH) for x in tr),
                "heading_dev_deg": max(abs(angle_diff(x[2], 0.0)) for x in tr), "energy": e}
    if name == "combined":
        tr, e = fly(core, ctl, 12.0, 90.0, START_DEPTH - 0.3, surge=0.5)
        both = lambda x: max(abs(angle_diff(x[1], 90.0)) / 3.0, abs(x[0] - (START_DEPTH - 0.3)) / 0.03)
        return {"settle_s": settle_time(tr, both, 1.0),
                "overshoot_deg": max(0.0, max(angle_diff(x[2], 0.0) for x in tr) - 90.0),
                "depth_overshoot_cm": 100 * max(0.0, (START_DEPTH - 0.3) - min(x[1] for x in tr)), "energy": e}
    raise ValueError(name)


CONTROLLERS = {"PID": SetpointController, "MPC": MPCController}
SCENARIOS = ("depth", "heading", "hold", "surge", "combined")


def summarize(rows):
    keys = rows[0].keys()
    return {k: (statistics.mean(r[k] for r in rows), max(r[k] for r in rows)) for k in keys}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--varied", type=int, default=40, help="Subs with varied dynamics per scenario")
    parser.add_argument("--seed", type=int, default=70_000)
    parser.add_argument("--scenarios", nargs="*", default=list(SCENARIOS))
    args = parser.parse_args()
    for name in args.scenarios:
        print(f"== {name}")
        runs = [("nominal", False, [args.seed])]
        if args.varied:
            runs.append((f"varied x{args.varied}", True, range(args.seed, args.seed + args.varied)))
        for label, varied, seeds in runs:
            for cname, cls in CONTROLLERS.items():
                start = time.perf_counter()
                ctls, rows = [], []
                for seed in seeds:
                    ctl = cls()
                    rows.append(scenario(name, make_sub(seed, varied), ctl))
                    ctls.append(ctl)
                summary = summarize(rows)
                text = "  ".join(f"{k} {m:.2f}" + (f" (max {x:.2f})" if varied else "") for k, (m, x) in summary.items())
                solve = [t for c in ctls for t in getattr(c, "solve_times", [])]
                timing = f"  [solve {1000 * statistics.mean(solve):.1f} ms]" if solve else ""
                print(f"  {label:12s} {cname}: {text}{timing}")


if __name__ == "__main__":
    main()
