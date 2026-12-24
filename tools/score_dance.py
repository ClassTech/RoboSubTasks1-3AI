#!/usr/bin/env python3
"""
Scores the victory dance alone (TasksDanceEnv), flown by the hand controller
(the teacher in tools/imitate_dance.py) or a policy, on either low-level
controller: the PID loops, or the MPC experiment (--controller mpc).

Usage: .venv/bin/python tools/score_dance.py teacher --controller mpc --episodes 100 [--randomize]
       .venv/bin/python tools/score_dance.py runs/tdance_bc8/best_model.zip --controller pid
"""
import argparse
import collections
import os
import statistics
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def fly(job):
    seeds, who, controller, randomize = job
    os.environ["SUB_CONTROLLER"] = controller
    from tasks_dance_env import TasksDanceEnv
    from imitate_dance import teacher_action
    policy = None
    if who != "teacher":
        from gate_controllers import load_policy
        policy = load_policy(who)
    out = []
    for seed in seeds:
        env = TasksDanceEnv(randomize=randomize)
        obs, _ = env.reset(seed=seed)
        while True:
            if policy is None:
                act = teacher_action(env)
            else:
                model, normalizer = policy
                act = model.predict(normalizer.normalize_obs(obs[None]), deterministic=True)[0][0]
            obs, _, term, trunc, info = env.step(act)
            if term or trunc:
                break
        out.append((seed, next(k for k in env.OUTCOMES if info[k]), env.stage, info["time_s"], info["style"],
                    len(env.stages)))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("who", help="teacher, or a dance policy .zip")
    parser.add_argument("--controller", choices=["pid", "mpc"], default="pid")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=10_000)
    parser.add_argument("--randomize", action="store_true", help="Vary the dynamics, as in training")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # For imitate_dance in the workers
    seeds = list(range(args.seed, args.seed + args.episodes))
    with Pool(args.workers) as pool:
        results = [r for part in pool.map(fly, [(seeds[i::args.workers], args.who, args.controller, args.randomize)
                                                for i in range(args.workers)]) for r in part]
    counts = collections.Counter(r[1] for r in results)
    n, ok = len(results), counts["is_success"]
    times = [r[3] for r in results if r[1] == "is_success"]
    print(f"{args.who} on {args.controller}{' (varied)' if args.randomize else ''}: {ok}/{n} ({100 * ok / n:.0f}%) "
          + ", ".join(f"{k} {v}" for k, v in counts.items() if k != "is_success")
          + f"; stops {statistics.mean(r[2] for r in results):.1f} of {results[0][5]}"
          + f"; 2026 style points {statistics.mean(r[4] for r in results):.0f}"
          + (f"; median {statistics.median(times):.0f} s" if times else ""))


if __name__ == "__main__":
    main()
