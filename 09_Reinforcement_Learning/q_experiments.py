"""Task 5/8 extras for the Q-table agent: plots, no-exploration run, other start."""
import json
import numpy as np
import matplotlib.pyplot as plt
from q_learning import (train, evaluate_greedy, evaluate_random, epsilon_at)
from plot_utils import moving_avg, draw_grid, plot_path

W = 50  # moving-average window
Q = np.load("results/q_table.npy")
log = json.load(open("results/q_training_log.json"))

fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
ax[0].plot(log["return"], alpha=.25, label="per episode")
ax[0].plot(range(W - 1, len(log["return"])), moving_avg(log["return"], W), label=f"{W}-ep moving avg")
ax[0].set(title="Q-learning: training return", xlabel="episode", ylabel="return"); ax[0].legend()
ax[1].plot(range(W - 1, len(log["success"])), moving_avg(log["success"], W))
ax[1].set(title=f"Training success rate ({W}-ep moving avg)", xlabel="episode", ylim=(0, 1.02))
ax[2].plot(log["epsilon"]); ax[2].set(title="epsilon during training", xlabel="episode")
plt.tight_layout(); plt.savefig("plots/q_training.png", dpi=130); plt.close()

res = {"default": evaluate_greedy(Q), "start_(0,0)": evaluate_greedy(Q, start=(0, 0))}
fig, ax = plt.subplots(1, 2, figsize=(9, 4.2))
for a, (k, c) in zip(ax, [("default", "tab:blue"), ("start_(0,0)", "tab:orange")]):
    draw_grid(a, f"Greedy Q-policy, {k} ({res[k]['steps']} steps, success={res[k]['success']})")
    plot_path(a, res[k]["path"], c, "path", time_labels=True)
    a.text(0, 2, "S", ha="center", va="center", fontsize=11, color="g") if k == "default" else None
    a.text(4, 2, "G", ha="center", va="center", fontsize=11, color="r")
plt.tight_layout(); plt.savefig("plots/q_greedy_paths.png", dpi=130); plt.close()

# Optional: no exploration (eps=0), same settings; seeds 7 and 8
noexp = {}
for seed in (7, 8):
    Qn, ln = train(seed=seed, epsilon_fn=lambda ep: 0.0)
    ev = evaluate_greedy(Qn)
    noexp[seed] = {"train_success_last100": float(np.mean(ln["success"][-100:])),
                   "train_success_overall": float(np.mean(ln["success"])), "greedy": ev}
eg = {}
for seed in (7, 8):
    Qe, le = train(seed=seed)
    eg[seed] = {"train_success_last100": float(np.mean(le["success"][-100:])),
                "train_success_overall": float(np.mean(le["success"])), "greedy": evaluate_greedy(Qe)}
out = {"greedy_eval": res, "random_100": evaluate_random(),
       "train_success_last100_seed7": float(np.mean(log["success"][-100:])),
       "train_return_last100_seed7": float(np.mean(log["return"][-100:])),
       "no_exploration": noexp, "eps_greedy_seeds": eg}
json.dump(out, open("results/q_experiments.json", "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
