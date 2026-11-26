"""Two-robot DQN (CS F407, Lab 9, Part III). Re-uses dqn.py unchanged:
only the input size (50) and output size (25) differ. No planner, no action filter."""
import argparse, json
import numpy as np
import torch
from dqn import train_dqn, greedy_action
from two_robot_env import TwoRobotEnv, encode_joint, decode_action
from warehouse_env import ACTION_NAMES, MAX_STEPS


def evaluate_greedy_joint(net, startA=(2, 0), startB=(2, 4), max_steps=MAX_STEPS, verbose=False):
    """Greedy (eps=0, no learning) rollout on the actions the network actually picks."""
    env = TwoRobotEnv(startA, startB, max_steps)
    pos = env.reset()
    pathA, pathB, rows = [pos[0]], [pos[1]], []
    inv, done, info = 0, False, {}
    terminated = truncated = False
    while not done:
        j = greedy_action(net, pos, encode_joint)
        aA, aB = decode_action(j)
        new, r, terminated, truncated, info = env.step(j)
        inv += info["invalid_moves"]
        rows.append((len(rows) + 1, ACTION_NAMES[aA], ACTION_NAMES[aB], new[0], new[1], r,
                     "COLLISION(" + info["collision_type"] + ")" if info["collision"] else ""))
        pos = new; pathA.append(pos[0]); pathB.append(pos[1])
        done = terminated or truncated
    res = {"pathA": pathA, "pathB": pathB, "rows": rows, "steps": len(rows),
           "success": bool(info["success"]), "collision": bool(info["collision"]),
           "timeout": bool(truncated), "invalid": inv}
    if verbose:
        print(f"{'t':>2} | {'A act':<5} {'B act':<5} | {'A pos':<7} {'B pos':<7} | reward")
        print(f"{0:>2} | {'-':<5} {'-':<5} | {str(pathA[0]):<7} {str(pathB[0]):<7} |")
        for t, a1, a2, pA, pB, r, note in rows:
            print(f"{t:>2} | {a1:<5} {a2:<5} | {str(pA):<7} {str(pB):<7} | {r:6.1f} {note}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=60_000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    tag = a.tag or f"s{a.seed}_{a.steps}"
    net, log = train_dqn(TwoRobotEnv(), encode_joint, 50, 25, total_steps=a.steps, seed=a.seed)
    torch.save(net.state_dict(), f"results/dqn_two_{tag}.pt")
    json.dump(log, open(f"results/dqn_two_{tag}_log.json", "w"))
    res = {"default": evaluate_greedy_joint(net, verbose=True),
           "AB_(0,0)_(4,4)": evaluate_greedy_joint(net, (0, 0), (4, 4))}
    json.dump(res, open(f"results/dqn_two_{tag}_eval.json", "w"), indent=1)
    d = res["default"]
    print(f"[{tag}] default start: success={d['success']} collision={d['collision']} "
          f"timeout={d['timeout']} invalid={d['invalid']} steps={d['steps']}")
    e = res["AB_(0,0)_(4,4)"]
    print(f"[{tag}] A(0,0) B(4,4): success={e['success']} collision={e['collision']} "
          f"timeout={e['timeout']} steps={e['steps']}")
