"""Task 4: test the ENVIRONMENT and the Q-UPDATE separately (no learner involved).
Expected values below were worked out by hand from the lab specification."""
import numpy as np
from warehouse_env import WarehouseEnv
from q_learning import q_update, td_target

U, D, L, R, W = 0, 1, 2, 3, 4
ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name}")


print("=== Environment tests (position set explicitly) ===")
env = WarehouseEnv()
cases = [  # pos, action, expected pos, expected reward, expected terminated
    ((0, 0), U, (0, 0), -1.0, False),   # boundary
    ((1, 1), R, (1, 1), -1.0, False),   # obstacle (1,2)
    ((2, 1), R, (2, 2), -0.1, False),   # the door
    ((2, 1), W, (2, 1), -0.1, False),   # wait is valid
    ((2, 3), R, (2, 4), 10.0, True),    # goal
]
for pos, a, epos, er, eterm in cases:
    p2, r, term, trunc, info = env.test_step(pos, a)
    check(f"{pos} action {a} -> {p2}, r={r}, term={term}",
          p2 == epos and abs(r - er) < 1e-12 and term == eterm and not trunc)

# 40-step rollout of waits must report truncation and stop (not termination)
env.reset()
for i in range(40):
    _, _, term, trunc, _ = env.step(W)
    if term or trunc:
        break
check(f"40 waits -> truncated at step {i + 1}, terminated={term}", trunc and not term and i == 39)
# Reaching goal on exactly step 40 is TERMINATION, not truncation
_, _, term, trunc, _ = env.test_step((2, 3), R, t=39)
check("goal reached on step 40 -> terminated=True, truncated=False", term and not trunc)

print("\n=== Q-learning update tests (synthetic numbers) ===")
gamma, alpha = 0.95, 0.2
Q = np.zeros((25, 5)); Q[0, 0] = 0.4; Q[1] = [2, 0, 0, 0, 0]       # max_a' Q(s',a') = 2
# (1) non-terminal: y = 1 + 0.95*2 = 2.9 ; Q = 0.4 + 0.2*(2.9-0.4) = 0.9
y, q = q_update(Q.copy(), 0, 0, 1.0, 1, terminated=False)
check(f"non-terminal: y={y:.3f} (hand 2.900), Q={q:.4f} (hand 0.9000)",
      abs(y - 2.9) < 1e-12 and abs(q - 0.9) < 1e-12)
# (2) terminal reward 5: y = 5 ; Q = 0.4 + 0.2*(5-0.4) = 1.32
y, q = q_update(Q.copy(), 0, 0, 5.0, 1, terminated=True)
check(f"terminal r=5: y={y:.3f} (hand 5.000), Q={q:.4f} (hand 1.3200)",
      abs(y - 5.0) < 1e-12 and abs(q - 1.32) < 1e-12)
# (3) truncated (not terminal): must bootstrap, identical to case (1)
y, q = q_update(Q.copy(), 0, 0, 1.0, 1, terminated=False)  # truncated -> terminated=False
check(f"truncated: bootstraps like non-terminal, Q={q:.4f} (hand 0.9000)", abs(q - 0.9) < 1e-12)
# only the taken action's entry changes
Q2 = Q.copy(); q_update(Q2, 0, 0, 1.0, 1, False)
check("only Q[s,a] changed", np.count_nonzero(Q2 != Q) == 1)
print("Terminal case ignores next-state value:",
      td_target(5, 123456, True) == 5)

print("\nALL PASSED" if ok else "\nSOME FAILED")
raise SystemExit(0 if ok else 1)
