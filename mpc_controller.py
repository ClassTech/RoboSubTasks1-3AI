#!/usr/bin/env python3
"""
A model-predictive controller (MPC) for depth and heading: a drop-in for
controller.SetpointController, to compare against the PID depth loop, PD heading
loop and mixer. numpy only, like controller.py, so it runs on the Pi (a solve is
~1 ms on a desktop: see tools/compare_controllers.py).

Every SOLVE_PERIOD_S it plans the next HORIZON_S: thruster efforts that bring
depth and heading to their targets, from a model of the sub (the nominal
config.SimulationConfig, linearized at the present state), subject to the
thrusters' limits and their 0.5 s ramp. Between solves it follows the plan. The
plan's rates change only at a few points (BLOCKS), and the small quadratic program
is solved exactly by solve_qp (Goldfarb-Idnani's dual active-set method).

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

from config import SimulationConfig
from controller import ROLL_HEAVE_DEG, ControllerGains, angle_diff
from core_types import ThrusterCommands

SOLVE_PERIOD_S = 0.05
HORIZON_S = 1.5
BLOCKS = (1, 1, 2, 2, 4, 8, 12)   # The plan's rates change only between these runs of steps: 7 x 3 unknowns, not 30 x 3
COS_45 = 0.7071
# Cost weights, per unit of each state squared (m, m/s, rad, rad/s, effort) and per (effort/s)^2 of the rates
Q = dict(z=200.0, w=20.0, psi=50.0, r=2.0, h=0.0, y=0.5, s=5.0)
R_RATE = 0.05
TERMINAL_SCALE = 5.0
# Rolled past ROLL_HEAVE_DEG, the plan also pays for the sideways (world-horizontal) push of its own heave and extra
# sway, 2F (h sin roll + s cos roll): weighted only by depth, it lifted with the vertical pair partway round and pushed
# the sub sideways, 1.5 m over the two-roll dance (all in one direction), enough to put it in the wrong slalom lane.
# The PID's split (controller.py) cancels that push by construction. Level, nothing changes.
Q_LATERAL = 50.0
# Preview: plan toward where the slewed targets are going. Off by default: the skills move the heading target every
# 0.1 s, relative to the present heading, so planning toward it turned harder than the PID and they weaved into the
# poles (learned mission 196/300 vs 282 on the PID; 280 with preview off). MPC_PREVIEW=1 turns it on.
PREVIEW = os.environ.get("MPC_PREVIEW", "0") == "1"
# Command prefilter (fly-by-wire "stick shaping"): the commanded heading passes through a first-order lag of this
# time constant (s) before the MPC tracks it. The skills steer with a ~1 Hz weave that the soft PID never passed
# on; the crisp MPC turned it into ~6 deg swings, and neither rate limits nor a reward cost trained it out
# (2026-12). The filter smooths the pilot's commands only: the MPC still rejects disturbances crisply.
# 0 = none. MPC_PREFILTER_S sets it.
PREFILTER_S = float(os.environ.get("MPC_PREFILTER_S", "0"))
# Stick gain: the commanded heading's offset from the present heading is scaled by this before tracking. The
# PID turned the sub ~2.3 deg per unit of command over 0.3 s, the MPC 4.2: the same pilot got nearly twice the
# loop gain. 1 = none. MPC_TURN_GAIN sets it.
TURN_GAIN = float(os.environ.get("MPC_TURN_GAIN", "1"))
# Yaw priority in the thrusters' ramp: the sub ramps each thruster's command separately (full range in 0.5 s), so a
# surge step took all four corner thrusters' ramp and froze their difference, the yaw, for ~0.35 s. On a light,
# low-drag sub the yaw left over kicked the heading ~4 deg, and the plan, which assumed it could still steer, wound
# up and swung it back (2026-12). With this on, the corner commands are ramped here first, yaw before the extra sway
# and surge, so the yaw the plan asks for is what the thrusters do; surge ramps with what is left, nearly all of it.
# Slewing surge instead fixed the controller tests but slowed the surge the skills had learned (missions 269 -> 237).
# MPC_YAW_PRIORITY=0 turns it off.
YAW_PRIORITY = os.environ.get("MPC_YAW_PRIORITY", "1") == "1"
MIN_DRAG_SPEED = 0.05   # Linearize drag no flatter than at this speed (m/s or rad/s): at rest it is zero
Z, W, PSI, RATE, H, Y, S, ONE = range(8)   # State indices; ONE carries the constant terms
N_X, N_U = 8, 3


class MPCController:
    def __init__(self, gains: ControllerGains = None, max_depth_target_rate: float = 0.5,
                 max_heading_target_rate: float = 30.0, config: SimulationConfig = None):
        self.gains = gains or ControllerGains()   # Kept so callers that set gains still work; not used
        self.max_depth_target_rate = max_depth_target_rate
        self.max_heading_target_rate = float(os.environ.get("MPC_TURN_RATE", max_heading_target_rate))
        c = config or SimulationConfig()
        self.m, self.f, self.arm, self.i_z = c.subMass, c.thrusterMaxForce, c.thrusterArm, c.subInertia_Z
        self.drag_heave, self.drag_yaw = c.heaveDragCoeff, c.angularDragCoeff_Z
        self.buoyancy = c.subVolume * c.waterDensity * c.gravity - c.subMass * c.gravity
        self.rate_max = 1.0 / c.thrusterRampSec
        self.ramp_sec = c.thrusterRampSec
        self.n = n = round(HORIZON_S / SOLVE_PERIOD_S)
        assert sum(BLOCKS) == n
        # Fixed parts of the plan: which steps' rates each block holds, the weights, the ramp's rows
        self._k, self._j = np.tril_indices(n)
        hold = np.zeros((n, len(BLOCKS)))
        hold[np.arange(n), np.repeat(np.arange(len(BLOCKS)), BLOCKS)] = 1.0
        self._t = np.kron(hold, np.eye(N_U))
        q = np.array([Q["z"], Q["w"], Q["psi"], Q["r"], Q["h"], Q["y"], Q["s"], 0.0])
        self._q = np.tile(q, n)
        self._q[-N_X:] *= TERMINAL_SCALE
        self._r = R_RATE * self._t.T @ self._t
        self._ramp_rows = np.kron(np.eye(len(BLOCKS)), np.array([[0.0, 1.0, COS_45], [0.0, 1.0, -COS_45], [1.0, 0.0, 0.0]]))
        self.solve_times = []
        self.reset()

    def reset(self):
        self.depth_target = None
        self.heading_target = None
        self.commanded_heading = None   # The prefiltered command
        self.effort = np.zeros(3)     # h, y, s: what the thrusters are commanded now
        self.rates = np.zeros(3)      # The plan's present rates of change
        self.since_solve = math.inf
        self.corner = None            # YAW_PRIORITY: the corner thrusters' surge, sway and yaw parts as ramped here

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
        # Predictions X = Sx x0 + Su U (X = x_1 .. x_n), then U = T V: the rates held over BLOCKS
        powers = np.empty((n + 1, N_X, N_X))
        powers[0] = np.eye(N_X)
        for k in range(n):
            powers[k + 1] = ad @ powers[k]
        sx = powers[1:].reshape(n * N_X, N_X)
        impulse = powers[:n] @ bd                                    # A^i B, i = 0 .. n-1
        su4 = np.zeros((n, n, N_X, N_U))
        su4[self._k, self._j] = impulse[self._k - self._j]
        su = su4.transpose(0, 2, 1, 3).reshape(n * N_X, n * N_U) @ self._t
        base = sx @ x0
        dev = base - self._ref_template(z_ref, psi_ref)
        hess = (su * self._q[:, None]).T @ su + self._r
        grad = su.T @ (self._q * dev)
        if abs(math.degrees(roll_rad)) > ROLL_HEAVE_DEG:   # The sideways push of the plan's own heave and extra sway
            sn, cr = math.sin(roll_rad), math.cos(roll_rad)
            lat_su = sn * su[H::N_X] + cr * su[S::N_X]
            lat_0 = sn * base[H::N_X] + cr * base[S::N_X]
            hess = hess + Q_LATERAL * lat_su.T @ lat_su
            grad = grad + Q_LATERAL * lat_su.T @ lat_0
        # Limits, at every predicted step: the vertical pair's room after roll, and each corner thruster.
        # Each is relaxed to include where the effort is now (zero rates are always allowed): the ramp may
        # make a limit unreachable at first (surge jumped), and the mixer scales an overflow back anyway.
        room = 1.0 - min(1.0, abs(roll))
        su_h, su_y, su_s = su[H::N_X], su[Y::N_X], su[S::N_X]
        b_h, b_y, b_s = base[H::N_X], base[Y::N_X], base[S::N_X]
        rows, lo, hi = [su_h], [-room - b_h], [room - b_h]
        for e_s, e_y in ((-1, -1), (1, 1), (1, -1), (-1, 1)):   # hfl, hfr, hal, har
            fixed = surge * COS_45 + e_s * sway * COS_45 + e_s * COS_45 * b_s + e_y * b_y
            rows.append(e_s * COS_45 * su_s + e_y * su_y); lo.append(-1.0 - fixed); hi.append(1.0 - fixed)
        rows.append(self._ramp_rows)                              # The ramp: each command moves at most rate_max/s
        lo.append(np.full(len(self._ramp_rows), -self.rate_max)); hi.append(np.full(len(self._ramp_rows), self.rate_max))
        a = np.vstack(rows)
        lo, hi = np.minimum(np.concatenate(lo), 0.0), np.maximum(np.concatenate(hi), 0.0)
        v, _ = solve_qp(hess, grad, np.vstack([a, -a]), np.concatenate([lo, -hi]))
        return v[:N_U]

    def _ref_template(self, z_ref: np.ndarray, psi_ref: np.ndarray) -> np.ndarray:
        ref = np.zeros(self.n * N_X)
        ref[Z::N_X], ref[PSI::N_X], ref[ONE::N_X] = z_ref, psi_ref, 1.0
        return ref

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
        if TURN_GAIN != 1.0:
            target_heading = (heading + TURN_GAIN * angle_diff(target_heading, heading)) % 360
        if PREFILTER_S > 0:
            if self.commanded_heading is None:
                self.commanded_heading = heading
            k = 1.0 - math.exp(-dt / PREFILTER_S)
            self.commanded_heading = (self.commanded_heading + k * angle_diff(target_heading, self.commanded_heading)) % 360
            target_heading = self.commanded_heading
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
        if YAW_PRIORITY:
            if self.corner is None:
                self.corner = np.array([su, sw, y])   # Wherever the thrusters are, ramp from the first command as before
            step = dt / self.ramp_sec if self.ramp_sec > 0 else math.inf
            want = (su, sw, y)
            for i in (2, 1, 0):                       # Yaw, then sway, then surge: |d su| + |d sw| + |d y| <= step
                d = float(np.clip(want[i] - self.corner[i], -step, step))
                self.corner[i] += d
                step -= abs(d)
            su, sw, y = (float(v) for v in self.corner)
        c = ThrusterCommands(hfl=su - sw - y, hfr=su + sw + y, hal=su + sw - y, har=su - sw + y,
                             vl=h - roll, vr=h + roll)
        h_max = max(1.0, abs(c.hfl), abs(c.hfr), abs(c.hal), abs(c.har))   # Only if surge and sway alone overflow
        c.hfl /= h_max; c.hfr /= h_max; c.hal /= h_max; c.har /= h_max
        return c


def expm(m: np.ndarray) -> np.ndarray:
    """Matrix exponential by scaling and squaring a Taylor series (the model's matrices are small and tame)."""
    norm = float(np.abs(m).sum(axis=1).max())
    squarings = max(0, math.ceil(math.log2(norm / 0.5))) if norm > 0.5 else 0
    a = m / 2 ** squarings
    result, term = np.eye(len(m)), np.eye(len(m))
    for i in range(1, 13):
        term = term @ a / i
        result = result + term
    for _ in range(squarings):
        result = result @ result
    return result


def solve_qp(g: np.ndarray, a: np.ndarray, c: np.ndarray, b: np.ndarray, max_iter: int = 200, tol: float = 1e-9):
    """
    Minimizes 1/2 x'Gx + a'x subject to Cx >= b (G positive definite), by Goldfarb and Idnani's dual active-set
    method: start from the unconstrained minimum, add the most violated constraint, step until it holds (dropping
    any active one whose multiplier would go negative), repeat. The bases are recomputed by QR at each change,
    which at this size (21 unknowns) is cheaper in numpy than updating them. Returns (x, solved); unsolved
    (infeasible, or out of iterations) returns the best x so far, which keeps every constraint added.
    """
    norms = np.linalg.norm(c, axis=1)
    keep = norms > 1e-12
    c, b = c[keep] / norms[keep, None], b[keep] / norms[keep]
    l_inv = np.linalg.inv(np.linalg.cholesky(g))          # G = L L'
    x = -(l_inv.T @ (l_inv @ a))
    active: list = []
    u = np.zeros(0)
    n = len(a)
    for _ in range(max_iter):
        slack = c @ x - b
        p = int(np.argmin(slack))
        if slack[p] >= -tol:
            return x, True
        u_plus = np.append(u, 0.0)
        while True:
            q = len(active)
            if q:
                qm, rm = np.linalg.qr(l_inv @ c[active].T, mode="complete")
                rm = rm[:q]
                j = l_inv.T @ qm
            else:
                j = l_inv.T
            d = j.T @ c[p]
            z = j[:, q:] @ d[q:]                               # The primal step's direction
            r = np.linalg.solve(rm, d[:q]) if q else np.zeros(0)   # How the active multipliers change
            t1, k = math.inf, -1                               # Largest step before an active multiplier hits 0
            for i in range(q):
                if r[i] > tol and u_plus[i] / r[i] < t1:
                    t1, k = u_plus[i] / r[i], i
            zn = float(z @ c[p])
            t2 = -(float(c[p] @ x) - b[p]) / zn if zn > 1e-14 else math.inf   # Step to make p hold
            t = min(t1, t2)
            if t == math.inf:
                return x, False                                # Infeasible
            u_plus[:q] -= t * r
            u_plus[q] += t
            if t2 == math.inf:                                 # Dual step only: drop k, try p again
                active.pop(k); u_plus = np.delete(u_plus, k)
                continue
            x = x + t * z
            if t2 <= t1:                                       # p holds: it joins the active set
                active.append(p); u = u_plus
                break
            active.pop(k); u_plus = np.delete(u_plus, k)       # Partial step: drop k, keep stepping toward p
    return x, False
