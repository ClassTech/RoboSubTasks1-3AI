#!/usr/bin/env python3
"""
Base class for the RL environments (one per skill: gate, orbit, ...).

The policy acts at 10 Hz. Each action sets targets that the sub's own control
loops (controller.py) then hold at the physics rate until the next action:
  action[0]  heading change from the current heading, -1..1 -> -45..+45 deg (+ = left)
  action[1]  target depth, -1..1 -> 0.3..1.9 m
  action[2]  surge effort (open-loop forward/back thrust), -1..1
  action[3]  sway effort (open-loop sideways thrust, + = left), -1..1; only skills with ACTION_DIM = 4
The policy sees observation.py's observation, built only from what the real
sub measures.

Each skill subclass decides where episodes start, how they end, and what
counts as progress:
  _place_sub(rng)          put the sub at a random start
  _physics_outcome()       after each physics step: an outcome name, or None
  _step_outcome()          after each 10 Hz step (once the observation is updated): outcome or None
  _potential()             progress measure (ground truth); reward is its change each step
  _terminal_reward(name)   bonus or penalty for how the episode ended
  _step_cost()             optional extra cost each 10 Hz step (default 0)
  _complete()              success check after each 10 Hz step: True ends the episode as a success
                           (default: the skill decides in _step_outcome instead)
  done_label()             ground truth for the skill's done detector (done_detector.py): is the job
                           done now? Defaults to _complete()
  _episode_info()          optional extra numbers for info at the end (named in EXTRA_INFO)

With randomize=True (training), each episode scales the controller gains,
inertia, drag, thrust and mass by factors from config.RandomizationConfig, after the
start is placed (so a seed gives the same start either way).
  scripted_mission()       the scripted tasks that do this skill, for comparison
OUTCOMES lists the possible endings ("is_success", "timeout" and the
skill's own failures); info carries them as booleans when an episode ends,
plus time_s and energy. Collisions always end an episode, and so does
surfacing (as in a RoboSub run): coming back up to SURFACE_DEPTH_M after
having been below SUBMERGED_DEPTH_M.
"""
import math
import os
import random
from typing import Callable, List, Optional

import gymnasium as gym
import numpy as np

from config import RandomizationConfig
from controller import ControllerGains, SetpointController
from core_types import ThrusterCommands
from observation import ObservationBuilder
from sensor_model import SensorReadings
from sim_core import SubSim


def make_controller():
    """The low-level controller: SetpointController, or the MPC experiment (mpc_controller.py) when the
    environment variable SUB_CONTROLLER is "mpc"."""
    if os.environ.get("SUB_CONTROLLER") == "mpc":
        from mpc_controller import MPCController
        return MPCController()
    return SetpointController()

HEADING_CHANGE_DEG = 45.0
# Turn modes. "relative" (default): target = heading now + 45 deg x turn. "rate" (TURN_MODE=rate, 2026-12): rate command,
# attitude hold, as fly-by-wire aircraft use against pilot-induced oscillation: the turn action moves a held heading
# target at up to TURN_RATE_DEG_S, zero holds it, and it leads the heading by at most HEADING_CHANGE_DEG. The policy
# sees the target's lead (/45) where it saw its last turn action. On the crisp MPC, relative commands reissued every
# 0.1 s set up a weave even with a perfect detector; a held target is how the scripted tasks steer, and they don't.
TURN_RATE_DEG_S = 30.0
SUBMERGED_DEPTH_M = 0.3     # Below this, the sub counts as having dived (episodes can start near the surface)
SURFACE_DEPTH_M = 0.05      # Back up to here after diving = surfaced, which ends the run
DEPTH_MIN, DEPTH_MAX = 0.3, 1.9

Driver = Callable[[SensorReadings, object, float], ThrusterCommands]


class ReversalCost:
    """Finds the weave in a yaw-rate trace, one control step at a time. A swing is a run of yaw rate on one side of
    zero (past a small band, so noise near zero doesn't count). When the rate crosses to the other side and the swing
    that just ended lasted at most `window_steps`, update() returns that swing's squared peak rate; otherwise 0.
    Pilot-induced oscillation reverses about twice a second and pays at every reversal. A correction that turns
    and then settles never crosses to the other side, and a long turn followed by a turn back (the slalom's jogs
    between sets) ends a swing longer than the window, so neither pays (2026-12)."""

    def __init__(self, band_deg_s: float = 2.0, window_steps: int = 10):
        self.band, self.window = band_deg_s, window_steps
        self.side, self.steps, self.peak = 0, 0, 0.0

    def update(self, rate_deg_s: float) -> float:
        self.steps += 1
        side = 0 if abs(rate_deg_s) < self.band else (1 if rate_deg_s > 0 else -1)
        if side != 0 and side != self.side:
            cost = self.peak ** 2 if self.side != 0 and self.steps <= self.window else 0.0
            self.side, self.steps, self.peak = side, 0, abs(rate_deg_s)
            return cost
        if side == self.side:
            self.peak = max(self.peak, abs(rate_deg_s))
        return 0.0


class SubTaskEnv(gym.Env):
    metadata = {"render_modes": []}
    OUTCOMES = ("is_success", "collision", "surfaced", "timeout")
    SURFACED_PENALTY = 5.0
    EXTRA_INFO = ()          # Names of extra per-episode numbers from _episode_info()
    INCLUDE_MARKER = False   # Whether the observation tracks the green marker pole
    COURSE = "prequal"       # Which course (course.py): 'prequal' or 'tasks'
    ACTION_DIM = 3           # 4 adds sway
    MIN_TARGET_DEPTH_M = None   # If set, the policy can't command a shallower target depth (a safety limit)
    MAX_TARGET_DEPTH_M = None   # ...or a deeper one
    # Reward cost per squared change of the action from one step to the next (a training option: the skills
    # learned to flip turn and surge between full left/right, forward/back, about twice a second). 0 = none.
    action_change_penalty = 0.0
    # Reward cost per squared change in yaw rate (deg/s) from one control step to the next (a training option).
    # The skills, learned on the soft PID, steer by the target's camera bearing with a gain that sets the crisper
    # MPC weaving about 6 deg each way: pilot-induced oscillation. A weave pays at every reversal; a steady turn,
    # like the turnaround's, only where it starts and stops. 0 = none.
    yaw_wag_penalty = 0.0
    # Reward cost per squared peak yaw rate (deg/s) of a swing that reverses within a second (ReversalCost): charges
    # the weave itself and leaves free the quick corrections the slalom needs (turn, then settle). 0 = none.
    yaw_reversal_penalty = 0.0
    # Most each action may change per control step (turn, depth, surge, sway), or None for no limit. The policy's
    # request is followed at this rate and the observation's last action is what was applied, so flipping between
    # full commands can't make an in-between one. From SUB_SURGE_STEP / SUB_TURN_STEP (an experiment, 2026-12).
    ACTION_STEP_ENV = ("SUB_TURN_STEP", None, "SUB_SURGE_STEP", None)

    def __init__(self, detector_mode: str = "perfect", control_period: float = 0.1,
                 max_seconds: float = 60.0, energy_penalty: float = 0.05, time_penalty: float = 0.01,
                 progress_weight: float = 1.0, timeout_penalty: float = 5.0, randomize: bool = False):
        assert detector_mode in ("perfect", "noisy"), detector_mode
        self.detector_mode = detector_mode
        self.control_period = control_period
        self.max_seconds = max_seconds
        self.energy_penalty, self.time_penalty = energy_penalty, time_penalty
        self.progress_weight, self.timeout_penalty = progress_weight, timeout_penalty
        self.randomize = randomize
        self.dynamics = {}   # The factors drawn for this episode (empty when not randomizing)
        self.controller = make_controller()
        self.turn_rate_mode = os.environ.get("TURN_MODE") == "rate"
        self.heading_cmd: Optional[float] = None   # The held heading target (rate mode)
        steps = [float(os.environ[k]) if k and k in os.environ else np.inf for k in self.ACTION_STEP_ENV[:self.ACTION_DIM]]
        self.action_steps = np.array(steps, dtype=np.float32) if np.isfinite(steps).any() else None
        self.on_physics_step = None   # Optional callback(env, thruster_commands) after each physics step, for viewers
        self.end_on_complete = True   # False keeps flying past success (done-detector data collection)
        self.core = SubSim(detector_mode=detector_mode, course=self.COURSE, log=None)
        self.builder = ObservationBuilder(self.core.camera, action_dim=self.ACTION_DIM,
                                          include_marker=self.INCLUDE_MARKER)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(self.ACTION_DIM,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-10.0, 10.0, shape=(self.builder.size,), dtype=np.float32)

    # --- For subclasses ---
    def _place_sub(self, rng: random.Random):
        raise NotImplementedError

    def _physics_outcome(self) -> Optional[str]:
        return None

    def _step_outcome(self) -> Optional[str]:
        return None

    def _potential(self) -> float:
        raise NotImplementedError

    def _terminal_reward(self, outcome: str) -> float:
        raise NotImplementedError

    def _on_reset(self):
        pass

    def _step_cost(self) -> float:
        return 0.0

    def _episode_info(self) -> dict:
        return {}

    def _complete(self) -> bool:
        return False

    def done_label(self) -> bool:
        return self._complete()

    def scripted_mission(self) -> List:
        raise NotImplementedError

    # --- Episode start ---
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        rng = random.Random(int(self.np_random.integers(2 ** 31)))
        self.core = SubSim(detector_mode=self.detector_mode, rng=rng, course=self.COURSE, log=None)
        self._place_sub(rng)
        self._vary_dynamics(rng)

        self.controller.reset()
        self.builder.reset()
        self.readings = self.core.read_sensors(0.0)
        self.detections = self.core.detect(0.0)
        self.target_heading, self.target_depth = self.readings.heading, self.readings.depth
        self.time, self.energy = 0.0, 0.0
        self._crossings_seen, self._collisions_seen = 0, 0
        self._submerged = self.core.state.z > SUBMERGED_DEPTH_M
        self._on_reset()
        self.potential = self._potential()
        self.last_action = np.zeros(self.ACTION_DIM, dtype=np.float32)
        self.heading_cmd = None
        self.reversals = ReversalCost()
        return self._observe(), {}

    def apply_recorded_start(self, rec: dict):
        """Put the sub in a recorded state (tools/record_handoffs.py): pose, velocities, thrusters."""
        s, t = self.core.state, self.core.thrust
        for k, v in rec.items():
            if k.startswith("thrust_"):
                name = {"vf": "vl"}.get(k[len("thrust_"):], k[len("thrust_"):])   # Older recordings: front/rear
                setattr(t, name, v)
            else:
                setattr(s, k, v)

    def _vary_dynamics(self, rng: random.Random):
        nominal = ControllerGains()
        if not self.randomize:
            self.controller.gains, self.dynamics = nominal, {}
            return
        rc, c = RandomizationConfig(), self.core.config
        # SUB_VARY_GAINS=0 keeps the PID's gains nominal (the physics still vary): the MPC ignores gains, so this
        # compares the two controllers on the same model mismatch. The rng draws are the same either way.
        vary_gains = os.environ.get("SUB_VARY_GAINS", "1") != "0"
        gains = {}
        for k, v in vars(nominal).items():
            if k == "depth_i_clamp":
                gains[k] = v
            else:
                scale = rng.uniform(*rc.pid_scale)
                gains[k] = v * scale if vary_gains else v
        self.controller.gains = ControllerGains(**gains)
        d = {"inertia_yaw": rng.uniform(*rc.inertia_scale), "inertia_pitch": rng.uniform(*rc.inertia_scale),
             "drag_surge": rng.uniform(*rc.drag_scale), "drag_sway": rng.uniform(*rc.drag_scale),
             "drag_heave": rng.uniform(*rc.drag_scale), "drag_yaw": rng.uniform(*rc.drag_scale),
             "drag_pitch": rng.uniform(*rc.drag_scale), "thrust": rng.uniform(*rc.thrust_scale),
             "mass": rng.uniform(*rc.mass_scale)}
        c.subInertia_Z *= d["inertia_yaw"]; c.subInertia_Y *= d["inertia_pitch"]
        c.surgeDragCoeff *= d["drag_surge"]; c.swayDragCoeff *= d["drag_sway"]
        c.heaveDragCoeff *= d["drag_heave"]; c.angularDragCoeff_Z *= d["drag_yaw"]
        c.angularDragCoeff_Y *= d["drag_pitch"]; c.thrusterMaxForce *= d["thrust"]
        extra = c.subMass * (d["mass"] - 1)   # Heavier or lighter at the same net buoyancy
        c.subMass += extra; c.subVolume += extra / c.waterDensity
        self.core.net_buoyancy = c.subVolume * c.waterDensity * c.gravity - c.subMass * c.gravity
        self.dynamics = {**d, **{f"gain_{k}": gains[k] / getattr(nominal, k) for k in gains if k != "depth_i_clamp"}}

    # --- Acting ---
    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        if self.action_steps is not None:
            a = self.last_action + np.clip(a - self.last_action, -self.action_steps, self.action_steps)
        self.target_heading = self._turn_target(float(a[0]))
        self.target_depth = DEPTH_MIN + (float(a[1]) + 1) / 2 * (DEPTH_MAX - DEPTH_MIN)
        if self.MIN_TARGET_DEPTH_M is not None:
            self.target_depth = max(self.target_depth, self.MIN_TARGET_DEPTH_M)
        if self.MAX_TARGET_DEPTH_M is not None:
            self.target_depth = min(self.target_depth, self.MAX_TARGET_DEPTH_M)
        surge = float(a[2])
        sway = float(a[3]) if self.ACTION_DIM > 3 else 0.0

        def driver(r: SensorReadings, detections, dt: float) -> ThrusterCommands:
            return self.controller.update(dt, r.depth, r.depth_rate, r.heading, r.pitch, r.imu.gyro_y,
                                          r.imu.gyro_z, self.target_heading, self.target_depth, surge, sway)
        change_cost = self.action_change_penalty * float(np.sum((a - self.last_action) ** 2))
        self.last_action = a
        rate_before = math.degrees(self.core.state.angular_velocity_z)
        obs, reward, terminated, truncated, info = self.step_with_driver(driver)
        rate = math.degrees(self.core.state.angular_velocity_z)
        wag_cost = self.yaw_wag_penalty * (rate - rate_before) ** 2
        reversal_cost = self.yaw_reversal_penalty * self.reversals.update(rate)
        return obs, reward - change_cost - wag_cost - reversal_cost, terminated, truncated, info

    def _turn_target(self, turn: float) -> float:
        heading = self.readings.heading
        if not self.turn_rate_mode:
            self.heading_cmd = None
            return (heading + HEADING_CHANGE_DEG * turn) % 360
        cmd = heading if self.heading_cmd is None else self.heading_cmd
        cmd += TURN_RATE_DEG_S * self.control_period * turn
        lead = float(np.clip((cmd - heading + 180) % 360 - 180, -HEADING_CHANGE_DEG, HEADING_CHANGE_DEG))
        self.heading_cmd = (heading + lead) % 360
        return self.heading_cmd

    def observed_action(self, action) -> np.ndarray:
        """The last action as the observation shows it: in rate mode the turn slot holds the target's lead (/45)."""
        a = np.array(action, dtype=np.float32)
        if self.turn_rate_mode:
            a[0] = 0.0 if self.heading_cmd is None else \
                ((self.heading_cmd - self.readings.heading + 180) % 360 - 180) / HEADING_CHANGE_DEG
        return a

    def new_crossings(self) -> list:
        """Gate-plane crossings since the last call (for _physics_outcome)."""
        new = self.core.crossings[self._crossings_seen:]
        self._crossings_seen = len(self.core.crossings)
        return new

    def step_with_driver(self, driver: Driver):
        """
        Runs one control period with `driver` choosing thruster commands at every
        physics step from the latest readings and detections. step() uses the
        policy's setpoints; evaluation tools can plug in the scripted tasks instead.
        """
        dt = self.core.config.physicsDt
        n = max(1, round(self.control_period / dt))
        outcome, step_energy = None, 0.0
        for _ in range(n):
            cmd = driver(self.readings, self.detections, dt)
            self.core.advance(dt, cmd)
            step_energy += dt * (abs(cmd.hfl) + abs(cmd.hfr) + abs(cmd.hal) + abs(cmd.har)
                                 + abs(cmd.vl) + abs(cmd.vr)) / 6
            self.readings = self.core.read_sensors(dt)
            self.detections = self.core.detect(dt)
            self.time += dt
            if self.on_physics_step:
                self.on_physics_step(self, cmd)
            z = self.core.state.z
            self._submerged = self._submerged or z > SUBMERGED_DEPTH_M
            if self.core.collision_count > self._collisions_seen:
                outcome = "collision"
            elif self._submerged and z <= SURFACE_DEPTH_M:
                outcome = "surfaced"
            else:
                outcome = self._physics_outcome()
            if outcome:
                break

        obs = self._observe()
        if not outcome:
            outcome = self._step_outcome() or ("success" if self.end_on_complete and self._complete() else None)
        self.energy += step_energy
        new_potential = self._potential()
        reward = self.progress_weight * (new_potential - self.potential) - self.time_penalty
        reward -= self.energy_penalty * step_energy + self._step_cost()
        self.potential = new_potential

        terminated = outcome is not None
        truncated = not terminated and self.time >= self.max_seconds - 1e-9
        if terminated:
            reward += -self.SURFACED_PENALTY if outcome == "surfaced" else self._terminal_reward(outcome)
        elif truncated:
            reward -= self.timeout_penalty
            outcome = "timeout"
        info = {}
        if terminated or truncated:
            info = {k: (k == "is_success" and outcome == "success") or k == outcome for k in self.OUTCOMES}
            info.update(time_s=self.time, energy=self.energy, **self._episode_info())
        return obs, float(reward), terminated, truncated, info

    # --- Helpers ---
    def _observe(self) -> np.ndarray:
        r, d = self.readings, self.detections
        obs = self.builder.update(r.depth, r.depth_rate, r.heading, r.pitch, r.imu.gyro_y, r.imu.gyro_z,
                                  d.red_blobs if d else [], self.last_action, self.control_period,
                                  green_boxes=d.green_blobs if d else [])
        return np.clip(obs, self.observation_space.low, self.observation_space.high)
