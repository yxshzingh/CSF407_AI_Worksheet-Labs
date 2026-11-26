"""DQN (PyTorch) for the warehouse (CS F407, Lab 9, Part II).

The learning code is generic: it only needs an env with reset()/step() and an
`encode(state) -> float vector` function, so the two-robot task re-uses it
unchanged except for the input size (50) and the number of outputs (25).
"""
import json
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from warehouse_env import (WarehouseEnv, state_index, START, GAMMA, ACTION_NAMES, MAX_STEPS)

# ---- hyper-parameters fixed by the lab ----
SEED = 7
TOTAL_STEPS = 12_000
CAPACITY, BATCH = 20_000, 64
LEARN_START, TRAIN_EVERY, TARGET_SYNC = 500, 4, 250   # env steps / env steps / optimizer updates
LR = 1e-3
EPS_START, EPS_END, EPS_FRAC = 1.0, 0.05, 0.8


def one_hot_pos(pos):
    v = np.zeros(25, dtype=np.float32); v[state_index(pos)] = 1.0
    return v


class QNet(nn.Module):
    """in -> 64 ReLU -> 64 ReLU -> n_actions linear (raw Q-values, no softmax)."""
    def __init__(self, n_in=25, n_out=5):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, 64), nn.ReLU(),
                                 nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, n_out))

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    """Ring buffer of (s, a, r, s', done). `done` = TRUE termination only."""
    def __init__(self, capacity, n_in):
        self.cap, self.n, self.i = capacity, 0, 0
        self.s = np.zeros((capacity, n_in), np.float32); self.s2 = np.zeros_like(self.s)
        self.a = np.zeros(capacity, np.int64); self.r = np.zeros(capacity, np.float32)
        self.d = np.zeros(capacity, np.float32)

    def add(self, s, a, r, s2, done):
        i = self.i
        self.s[i], self.a[i], self.r[i], self.s2[i], self.d[i] = s, a, r, s2, float(done)
        self.i = (i + 1) % self.cap; self.n = min(self.n + 1, self.cap)

    def sample(self, batch, rng):
        idx = rng.integers(0, self.n, size=batch)     # uniform random minibatch
        return (torch.from_numpy(self.s[idx]), torch.from_numpy(self.a[idx]),
                torch.from_numpy(self.r[idx]), torch.from_numpy(self.s2[idx]),
                torch.from_numpy(self.d[idx]))


def dqn_loss(online, target, batch, gamma=GAMMA):
    """Mean squared TD error.
    * Q_theta(s, a) is taken ONLY for the recorded action (gather).
    * Target uses the frozen target net, under no_grad (no gradient into it).
    * (1 - d) removes the bootstrap only for TRUE termination; truncation has d = 0."""
    s, a, r, s2, d = batch
    q_sa = online(s).gather(1, a.unsqueeze(1)).squeeze(1)
    with torch.no_grad():
        y = r + gamma * (1.0 - d) * target(s2).max(dim=1).values
    return F.mse_loss(q_sa, y)


def epsilon_at_step(step, total=TOTAL_STEPS):
    frac = min(step / (EPS_FRAC * total), 1.0)
    return EPS_START + frac * (EPS_END - EPS_START)


def greedy_action(net, state, encode):
    """eps = 0, no grad; ties broken by lowest action index (np.argmax)."""
    with torch.no_grad():
        q = net(torch.from_numpy(encode(state)).unsqueeze(0))[0].numpy()
    return int(np.argmax(q))


def train_dqn(env, encode, n_in, n_out, total_steps=TOTAL_STEPS, seed=SEED, verbose=True):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    online, target = QNet(n_in, n_out), QNet(n_in, n_out)
    target.load_state_dict(online.state_dict())            # target initialised from online
    for p in target.parameters():
        p.requires_grad_(False)
    opt = torch.optim.Adam(online.parameters(), lr=LR)
    buf = ReplayBuffer(CAPACITY, n_in)
    ep = {"return": [], "success": [], "collision": [], "timeout": [], "invalid": [],
          "end_step": []}
    losses, n_updates = [], 0
    state, G, inv = env.reset(), 0.0, 0
    for step in range(total_steps):
        eps = epsilon_at_step(step, total_steps)
        if rng.random() < eps:
            a = int(rng.integers(n_out))
        else:
            a = greedy_action(online, state, encode)       # (training: argmax, no random ties)
        state2, r, terminated, truncated, info = env.step(a)
        # store the TRUE next state (before reset); done only for true termination
        buf.add(encode(state), a, r, encode(state2), terminated)
        G += r; inv += info.get("invalid_moves", info.get("invalid", 0))
        state = state2

        if step >= LEARN_START and step % TRAIN_EVERY == 0 and buf.n >= BATCH:
            loss = dqn_loss(online, target, buf.sample(BATCH, rng))
            opt.zero_grad(); loss.backward(); opt.step()
            n_updates += 1; losses.append(loss.item())
            if n_updates % TARGET_SYNC == 0:
                target.load_state_dict(online.state_dict())

        if terminated or truncated:
            ep["return"].append(G); ep["invalid"].append(inv); ep["end_step"].append(step)
            ep["success"].append(bool(info.get("success", terminated)))
            ep["collision"].append(bool(info.get("collision", False)))
            ep["timeout"].append(bool(truncated))
            state, G, inv = env.reset(), 0.0, 0
        if verbose and (step + 1) % 2000 == 0:
            k = min(50, len(ep["return"]))
            print(f"step {step+1:6d} eps={eps:.2f} updates={n_updates} "
                  f"last{k}: succ={np.mean(ep['success'][-k:]):.2f} "
                  f"coll={np.mean(ep['collision'][-k:]):.2f} ret={np.mean(ep['return'][-k:]):.2f}")
    return online, {"episodes": ep, "losses": losses, "n_updates": n_updates}


def evaluate_greedy_dqn(net, start=START, max_steps=MAX_STEPS):
    env = WarehouseEnv(max_steps=max_steps)
    pos, path, acts, inv, done = env.reset(start), [start], [], 0, False
    terminated = truncated = False
    while not done:
        a = greedy_action(net, pos, one_hot_pos)
        pos, r, terminated, truncated, info = env.step(a)
        path.append(pos); acts.append(ACTION_NAMES[a]); inv += info["invalid"]
        done = terminated or truncated
    return {"path": path, "actions": acts, "steps": len(acts), "success": terminated,
            "timeout": truncated, "invalid": inv}


if __name__ == "__main__":
    env = WarehouseEnv()
    net, log = train_dqn(env, one_hot_pos, 25, 5)
    torch.save(net.state_dict(), "results/dqn_single.pt")
    json.dump(log, open("results/dqn_single_log.json", "w"))
    res = {"default": evaluate_greedy_dqn(net), "start_(0,0)": evaluate_greedy_dqn(net, (0, 0))}
    json.dump(res, open("results/dqn_single_eval.json", "w"), indent=1)
    for k, v in res.items():
        print(k, v["path"], "success", v["success"], "invalid", v["invalid"])
