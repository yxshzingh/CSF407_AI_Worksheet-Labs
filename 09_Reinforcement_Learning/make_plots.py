"""Builds all DQN / two-robot plots and results/summary.json from the saved logs."""
import json
import numpy as np
import matplotlib.pyplot as plt
from plot_utils import moving_avg, draw_grid, plot_path

W = 50
ld = lambda p: json.load(open(p))

# ---------- single-robot DQN ----------
log = ld("results/dqn_single_log.json"); ep = log["episodes"]
ev = ld("results/dqn_single_eval.json")
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
ax[0].plot(ep["return"], alpha=.25); ax[0].plot(range(W - 1, len(ep["return"])), moving_avg(ep["return"], W))
ax[0].set(title=f"DQN (1 robot): training return ({W}-ep moving avg)", xlabel="episode")
ax[1].plot(range(W - 1, len(ep["success"])), moving_avg(ep["success"], W))
ax[1].set(title=f"DQN (1 robot): training success ({W}-ep moving avg)", xlabel="episode", ylim=(0, 1.02))
ax[2].plot(np.convolve(log["losses"], np.ones(20) / 20, mode="valid")); ax[2].set_yscale("log")
ax[2].set(title="TD loss (20-update moving avg)", xlabel="optimizer update")
plt.tight_layout(); plt.savefig("plots/dqn_single_training.png", dpi=130); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(9, 4.2))
for a, (k, c) in zip(ax, [("default", "tab:green"), ("start_(0,0)", "tab:red")]):
    draw_grid(a, f"Greedy DQN, {k} ({ev[k]['steps']} steps, success={ev[k]['success']})")
    plot_path(a, [tuple(p) for p in ev[k]["path"]], c, "path", time_labels=True)
plt.tight_layout(); plt.savefig("plots/dqn_single_greedy_paths.png", dpi=130); plt.close()

# ---------- two robots ----------
runs = {"seed 7, 60k": "s7_60000", "seed 8, 60k": "s8_60000",
        "seed 9, 60k (failed)": "s9_60000", "seed 9, 120k": "s9_120000"}
fig, ax = plt.subplots(1, 3, figsize=(16, 3.8))
for name, tag in runs.items():
    e = ld(f"results/dqn_two_{tag}_log.json")["episodes"]
    x = np.array(e["end_step"])[W - 1:]
    ax[0].plot(x, moving_avg(e["success"], W), label=name)
    ax[1].plot(x, moving_avg(e["collision"], W), label=name)
    ax[2].plot(x, moving_avg(e["return"], W), label=name)
ax[0].set(title=f"Two robots: training success ({W}-ep moving avg)", xlabel="env step", ylim=(0, 1.02))
ax[1].set(title="Training collision rate", xlabel="env step")
ax[2].set(title="Training team return", xlabel="env step"); ax[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig("plots/two_robot_training.png", dpi=130); plt.close()

def traj_plot(res, fname, title):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    A, B = [tuple(p) for p in res["pathA"]], [tuple(p) for p in res["pathB"]]
    draw_grid(ax[0], f"{title}: trajectories (labels = time step)")
    plot_path(ax[0], A, "tab:blue", "Robot A", offset=-0.12, time_labels=True)
    plot_path(ax[0], B, "tab:red", "Robot B", offset=0.12, time_labels=True)
    ax[0].legend(loc="lower right", fontsize=8)
    T = range(len(A))
    for k, (P, col, nm) in enumerate([(A, "tab:blue", "A"), (B, "tab:red", "B")]):
        ax[1].plot(T, [5 * p[0] + p[1] for p in P], "-o", color=col, label=f"Robot {nm}")
    ax[1].set(title="Cell index 5r+c over time", xlabel="joint step", ylabel="cell index"); ax[1].legend()
    ax[1].grid(alpha=.3)
    plt.tight_layout(); plt.savefig(fname, dpi=130); plt.close()

for tag in ("s7_60000", "s8_60000", "s9_120000"):
    r = ld(f"results/dqn_two_{tag}_eval.json")
    traj_plot(r["default"], f"plots/two_robot_greedy_{tag}.png", f"{tag} default start")
    traj_plot(r["AB_(0,0)_(4,4)"], f"plots/two_robot_extra_start_{tag}.png", f"{tag} A(0,0), B(4,4)")

# ---------- summary ----------
summ = {"two_robot": {}}
for name, tag in runs.items():
    r = ld(f"results/dqn_two_{tag}_eval.json")
    e = ld(f"results/dqn_two_{tag}_log.json")["episodes"]
    summ["two_robot"][name] = {k: {kk: v[kk] for kk in ("success", "collision", "timeout", "steps", "invalid")}
                               for k, v in r.items()}
    summ["two_robot"][name]["train_last50_success"] = float(np.mean(e["success"][-50:]))
    summ["two_robot"][name]["train_collision_overall"] = float(np.mean(e["collision"]))
json.dump(summ, open("results/summary.json", "w"), indent=1)
print(json.dumps(summ, indent=1))
