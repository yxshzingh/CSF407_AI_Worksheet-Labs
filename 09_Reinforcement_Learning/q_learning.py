"""Tabular Q-learning on the warehouse (CS F407, Lab 9, Part I)."""
import json
import numpy as np
from warehouse_env import (WarehouseEnv, state_index, START, GAMMA,
                           MAX_STEPS, ACTION_NAMES)

ALPHA = 0.2
SEED = 7
EPISODES = 1500
EPS_START, EPS_END, EPS_DECAY_EPISODES = 1.0, 0.05, 1200


def epsilon_at(ep):
    """Linear decay 1 -> 0.05 over the first 1200 episodes, then constant."""
    frac = min(ep / EPS_DECAY_EPISODES, 1.0)
    return EPS_START + frac * (EPS_END - EPS_START)


def greedy_action(q_row):
    """Deterministic greedy choice, ties -> LOWEST action index (fixed rule)."""
    return int(np.argmax(q_row))


def epsilon_greedy(Q, s, eps, rng):
    """With prob eps: uniform over all 5 actions. Else argmax, random tie-break."""
    if rng.random() < eps:
        return int(rng.integers(Q.shape[1]))
    best = np.flatnonzero(Q[s] == Q[s].max())
    return int(rng.choice(best))


def td_target(r, max_next_q, terminated, gamma=GAMMA):
    """y = r on TRUE termination, else r + gamma * max_a' Q(s', a').
    Truncation is NOT termination, so it bootstraps."""
    return r if terminated else r + gamma * max_next_q


def q_update(Q, s, a, r, s2, terminated, alpha=ALPHA, gamma=GAMMA):
    """One Q-learning update; only Q[s, a] changes. Returns (target, new value)."""
    y = td_target(r, Q[s2].max(), terminated, gamma)
    Q[s, a] += alpha * (y - Q[s, a])
    return y, Q[s, a]


def train(seed=SEED, episodes=EPISODES, epsilon_fn=epsilon_at, alpha=ALPHA):
    rng = np.random.default_rng(seed)
    env = WarehouseEnv()
    Q = np.zeros((25, 5))
    log = {"return": [], "success": [], "epsilon": [], "invalid": [], "timeout": []}
    for ep in range(episodes):
        eps = epsilon_fn(ep)
        pos, done, G, inv, succ, tout = env.reset(), False, 0.0, 0, False, False
        while not done:
            s = state_index(pos)
            a = epsilon_greedy(Q, s, eps, rng)
            pos2, r, terminated, truncated, info = env.step(a)
            # pos2 is the true next state (taken BEFORE any reset)
            q_update(Q, s, a, r, state_index(pos2), terminated, alpha)
            G += r
            inv += info["invalid"]
            pos, done = pos2, terminated or truncated
            succ, tout = terminated, truncated
        for k, v in zip(log, [G, succ, eps, inv, tout]):
            log[k].append(float(v))
    return Q, log


def evaluate_greedy(Q, start=START, max_steps=MAX_STEPS):
    """eps = 0, no updates, fixed tie-breaking. Returns a result dict."""
    env = WarehouseEnv(max_steps=max_steps)
    pos, path, acts, inv, done = env.reset(start), [start], [], 0, False
    terminated = truncated = False
    while not done:
        a = greedy_action(Q[state_index(pos)])
        pos, r, terminated, truncated, info = env.step(a)
        path.append(pos); acts.append(ACTION_NAMES[a]); inv += info["invalid"]
        done = terminated or truncated
    return {"path": path, "actions": acts, "steps": len(acts), "success": terminated,
            "timeout": truncated, "invalid": inv}


def evaluate_random(episodes=100, seed=SEED):
    rng = np.random.default_rng(seed)
    env = WarehouseEnv()
    succ, tout, steps, inv = 0, 0, [], []
    for _ in range(episodes):
        env.reset(); done = False; n = 0; k = 0
        while not done:
            _, _, terminated, truncated, info = env.step(int(rng.integers(5)))
            n += 1; k += info["invalid"]; done = terminated or truncated
        succ += terminated; tout += truncated; inv.append(k)
        if terminated: steps.append(n)
    return {"success_frac": succ / episodes, "timeout_frac": tout / episodes,
            "mean_steps_success": float(np.mean(steps)) if steps else None,
            "mean_invalid": float(np.mean(inv))}


if __name__ == "__main__":
    Q, log = train()
    np.save("results/q_table.npy", Q)
    json.dump(log, open("results/q_training_log.json", "w"))
    print("greedy:", evaluate_greedy(Q))
    print("random:", evaluate_random())
