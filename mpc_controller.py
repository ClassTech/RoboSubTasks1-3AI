#!/usr/bin/env python3
"""
A model-predictive controller (MPC) for depth and heading: a drop-in for
controller.SetpointController, to compare against the PID depth loop, PD heading
loop and mixer. EXPERIMENT (2026-12): needs scipy and osqp, so it doesn't run on
the Pi as it stands (controller.py is numpy-only).

Every SOLVE_PERIOD_S it plans the next HORIZON_S: thruster efforts that bring
depth and heading to their targets, from a model of the sub (the nominal
config.SimulationConfig, linearized at the present state), subject to the
thrusters' limits and their 0.5 s ramp. Between solves it follows the plan.

The model (z down, heading positive left, efforts in -1..1 as in mix()):
  depth    z' = w,   w' = (2F (h cos roll - sway sin roll) - drag(w) - buoyancy) / m
  heading  psi' = r, r' = (4 F L y - drag(r)) / I_z
  efforts  h (heave), y (yaw), s (extra sway, for depth when rolled) change at most
           1 / ramp per second: the plan's inputs are their rates.
Quadratic drag is linearized at the present speed. Roll is the caller's open-loop
effort, as for SetpointController (the dance levels the sub itself); the plan keeps
the present roll angle. Surge and the caller's sway pass through, and the yaw and
extra sway get what the corner thrusters have left.

The targets move toward the commanded ones at the same limited rates as
SetpointController's. The plan holds them where they are (see PREVIEW).
"""
import math
import os

import numpy as np
import osqp
import scipy.sparse as sp
from scipy.linalg import expm

from config import SimulationConfig
from controller import ControllerGains, angle_diff
from core_types import ThrusterCommands

SOLVE_PERIOD_S = 0.05
HORIZON_S = 1.5
COS_45 = 0.7071
# Cost weights, per unit of each state squared (m, m/s, rad, rad/s, effort) and per (effort/s)^2 of the rates
Q = dict(z=200.0, w=20.0, psi=50.0, r=2.0, h=0.0, y=0.5, s=5.0)
R_RATE = 0.05
TERMINAL_SCALE = 5.0
# Preview: plan toward where the slewed targets are going. Off by default: the skills move the heading target every
# 0.1 s, relative to the present heading, so planning toward it turned harder than the PID and they weaved into the
# poles (learned mission 196/300 vs 282 on the PID; 280 with preview off). MPC_PREVIEW=1 turns it on.
PREVIEW = os.environ.get("MPC_PREVIEW", "0") == "1"
MIN_DRAG_SPEED = 0.05   # Linearize drag no flatter than at this speed (m/s or rad/s): at rest it is zero
Z, W, PSI, RATE, H, Y, S, ONE = range(8)   # State indices; ONE carries the constant terms
N_X, N_U = 8, 3


class MPCController:
    def __init__(self, gains: ControllerGains = None, max_depth_target_rate: float = 0.5,
                 max_heading_target_rate: float = 30.0, config: SimulationConfig = None):
        self.gains = gains or ControllerGains()   # Kept so callers that set gains still work; not used
        self.max_depth_target_rate = max_depth_target_rate
        self.max_heading_target_rate = max_heading_target_rate
        c = config or SimulationConfig()
        self.m, self.f, self.arm, self.i_z = c.subMass, c.thrusterMaxForce, c.thrusterArm, c.subInertia_Z
        self.drag_heave, self.drag_yaw = c.heaveDragCoeff, c.angularDragCoeff_Z
        self.buoyancy = c.subVolume * c.waterDensity * c.gravity - c.subMass * c.gravity
        self.rate_max = 1.0 / c.thrusterRampSec
        self.n = round(HORIZON_S / SOLVE_PERIOD_S)
        self.solve_times = []
        self.reset()

    def reset(self):
        self.depth_target = None
        self.heading_target = None
        self.effort = np.zeros(3)     # h, y, s: what the thrusters are commanded now
        self.rates = np.zeros(3)      # The plan's present rates of change
        self.since_solve = math.inf

    # --- The model ---
    def _discrete(self, w0: float, r0: float, roll_rad: float, policy_sway: float):
        """Zero-order-hold discretization of the model linearized at speed w0, yaw rate r0."""
        a, b = np.zeros((N_X, N_X)), np.zeros((N_X, N_U))
        sw = 2 * self.drag_heave * max(abs(w0), MIN_DRAG_SPEED)          # Drag's slope at w0
        sr = 2 * self.drag_yaw * max(abs(r0), MIN_DRAG_SPEED)
        cr, sn = math.cos(roll_rad), math.sin(roll_rad)
        a[Z, W] = 1.0
        a[W, W] = -sw / self.m
        a[W, H] = 2 * self.f * cr / self.m
        a[W, S] = -2 * self.f * sn / self.m
        a[W, ONE] = (-self.drag_heave * w0 * abs(w0) + sw * w0 - 2 * self.f * sn * policy_sway - self.buoyancy) / self.m
        a[PSI, RATE] = 1.0
        a[RATE, RATE] = -sr / self.i_z
        a[RATE, Y] = 4 * self.f * self.arm / self.i_z
        a[RATE, ONE] = (-self.drag_yaw * r0 * abs(r0) + sr * r0) / self.i_z
        b[H, 0] = b[Y, 1] = b[S, 2] = 1.0
        m = np.zeros((N_X + N_U, N_X + N_U))
        m[:N_X, :N_X], m[:N_X, N_X:] = a, b
        e = expm(m * SOLVE_PERIOD_S)
        return e[:N_X, :N_X], e[:N_X, N_X:]

    # --- The plan ---
    def _solve(self, x0: np.ndarray, z_ref: np.ndarray, psi_ref: np.ndarray, roll_rad: float,
               surge: float, sway: float, roll: float):
        n = self.n
        ad, bd = self._discrete(x0[W], x0[RATE], roll_rad, sway)
        # Stack the predictions: X = Sx x0 + Su U, for X = (x_1 .. x_n), U = (u_0 .. u_{n-1})
        sx, su = np.zeros((n * N_X, N_X)), np.zeros((n * N_X, n * N_U))
        powers = [np.eye(N_X)]
        for _ in range(n):
            powers.append(ad @ powers[-1])
        impulse = [p @ bd for p in powers]
        for k in range(n):
            sx[k * N_X:(k + 1) * N_X] = powers[k + 1]
            for j in range(k + 1):
                su[k * N_X:(k + 1) * N_X, j * N_U:(j + 1) * N_U] = impulse[k - j]
        q = np.diag([Q["z"], Q["w"], Q["psi"], Q["r"], Q["h"], Q["y"], Q["s"], 0.0])
        qs = np.kron(np.eye(n), q)
        qs[-N_X:, -N_X:] *= TERMINAL_SCALE
        ref = np.zeros(n * N_X)
        ref[Z::N_X], ref[PSI::N_X], ref[ONE::N_X] = z_ref, psi_ref, 1.0
        dev = sx @ x0 - ref
        hess = su.T @ qs @ su + R_RATE * np.eye(n * N_U)
        grad = su.T @ qs @ dev
        # Constraints, on every predicted effort: the vertical pair's room after roll, and each corner thruster
        rows, lo, hi = [], [], []
        room = 1.0 - min(1.0, abs(roll))
        base = sx @ x0
        for k in range(n):
            def eff(i):
                return su[k * N_X + i], base[k * N_X + i]
            g, c0 = eff(H)
            rows.append(g); lo.append(-room - c0); hi.append(room - c0)
            gy, cy = eff(Y)
            gs, cs = eff(S)
            for e_s, e_y in ((-1, -1), (1, 1), (1, -1), (-1, 1)):   # hfl, hfr, hal, har
                fixed = surge * COS_45 + e_s * sway * COS_45 + e_s * COS_45 * cs + e_y * cy
                rows.append(e_s * COS_45 * gs + e_y * gy); lo.append(-1.0 - fixed); hi.append(1.0 - fixed)
        # The ramp: each thruster's command moves at most rate_max per second
        for k in range(n):
            for e_s, e_y in ((1, 1), (1, -1)):
                row = np.zeros(n * N_U)
                row[k * N_U + 1], row[k * N_U + 2] = e_y, e_s * COS_45
                rows.append(row); lo.append(-self.rate_max); hi.append(self.rate_max)
            row = np.zeros(n * N_U); row[k * N_U] = 1.0
            rows.append(row); lo.append(-self.rate_max); hi.append(self.rate_max)
        a = np.array(rows)
        solver = osqp.OSQP()
        solver.setup(sp.csc_matrix(np.triu(hess)), grad, sp.csc_matrix(a), np.array(lo), np.array(hi),
                     verbose=False, eps_abs=1e-4, eps_rel=1e-4, max_iter=4000, polishing=False)
        result = solver.solve()
        if result.x is None or result.info.status_val not in (1, 2):   # Solved, or solved inaccurate
            return np.zeros(N_U)
        return result.x[:N_U]

    # --- The controller's interface (as SetpointController.update) ---
    def update(self, dt: float, depth: float, depth_rate: float, heading: float, pitch: float,
               pitch_rate: float, yaw_rate: float, target_heading: float, target_depth: float,
               surge: float, sway: float = 0.0, roll: float = 0.0, roll_angle: float = 0.0) -> ThrusterCommands:
        import time
        surge, sway, roll = (float(np.clip(v, -1.0, 1.0)) for v in (surge, sway, roll))
        if self.depth_target is None:
            self.depth_target = target_depth
        step = self.max_depth_target_rate * dt
        self.depth_target += float(np.clip(target_depth - self.depth_target, -step, step))
        if self.heading_target is None:
            self.heading_target = heading
        turn_step = self.max_heading_target_rate * dt
        self.heading_target = (self.heading_target
                               + float(np.clip(angle_diff(target_heading, self.heading_target), -turn_step, turn_step))) % 360

        self.since_solve += dt
        if self.since_solve >= SOLVE_PERIOD_S - 1e-9:
            self.since_solve = 0.0
            t = np.arange(1, self.n + 1) * SOLVE_PERIOD_S
            depth_to_go = target_depth - self.depth_target
            z_ref = self.depth_target + np.clip(depth_to_go, -self.max_depth_target_rate * t, self.max_depth_target_rate * t)
            turn_to_go = math.radians(angle_diff(target_heading, self.heading_target))
            rate = math.radians(self.max_heading_target_rate)
            psi_ref = np.clip(turn_to_go, -rate * t, rate * t)
            if not PREVIEW:
                z_ref, psi_ref = np.full_like(t, self.depth_target), np.zeros_like(t)
            # The state, heading measured from the present (slewed) target. The efforts are this controller's
            # own commands, kept inside the limits the plan must keep (the caller's roll can take the room).
            room = 1.0 - min(1.0, abs(roll))
            self.effort[0] = float(np.clip(self.effort[0], -room, room))
            x0 = np.array([depth, depth_rate, math.radians(angle_diff(heading, self.heading_target)), yaw_rate,
                           *self.effort, 1.0])
            start = time.perf_counter()
            self.rates = self._solve(x0, z_ref, psi_ref, math.radians(roll_angle), surge, sway, roll)
            self.solve_times.append(time.perf_counter() - start)
        self.effort = np.clip(self.effort + self.rates * dt, -1.0, 1.0)
        h, y, s = self.effort
        room = 1.0 - min(1.0, abs(roll))
        h = float(np.clip(h, -room, room))
        sw = (sway + s) * COS_45
        su = surge * COS_45
        c = ThrusterCommands(hfl=su - sw - y, hfr=su + sw + y, hal=su + sw - y, har=su - sw + y,
                             vl=h - roll, vr=h + roll)
        h_max = max(1.0, abs(c.hfl), abs(c.hfr), abs(c.hal), abs(c.har))   # Only if surge and sway alone overflow
        c.hfl /= h_max; c.hfr /= h_max; c.hal /= h_max; c.har /= h_max
        return c
