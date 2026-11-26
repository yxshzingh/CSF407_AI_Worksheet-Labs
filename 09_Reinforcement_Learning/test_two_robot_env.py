"""Task 7: predictions (written BEFORE running the environment) vs. generated environment."""
from two_robot_env import TwoRobotEnv, decode_action, GOAL_A, GOAL_B
U, D, L, R, W = 0, 1, 2, 3, 4
ok = True
env = TwoRobotEnv()


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name}")


print("joint-action encoding round trip:",
      all(decode_action(5 * a + b) == (a, b) for a in range(5) for b in range(5)), "| 25 joint actions")

print("\n=== Predictions (made by hand before running) ===")
# (A, B, aA, aB, predicted collision, predicted type, predicted reward, predicted resulting positions)
preds = [
    ((2, 1), (2, 3), R, L, True, "same", -10.0, ((2, 1), (2, 3))),   # both want (2,2)
    ((2, 1), (2, 2), R, L, True, "swap", -10.0, ((2, 1), (2, 2))),   # exchange cells
    ((2, 1), (2, 2), R, R, False, None, -0.1, ((2, 2), (2, 3))),     # A follows into vacated cell
    ((2, 1), (2, 2), U, W, False, None, -0.1, ((1, 1), (2, 2))),     # A steps aside, B waits
]
for pa, pb, aa, ab, pc, pt, pr, ppos in preds:
    pos, r, term, trunc, info = env.test_step(pa, pb, aa, ab)
    check(f"A{pa} B{pb} actions ({aa},{ab}): collision={info['collision']} ({info['collision_type']}), "
          f"r={r}, pos={pos}, term={term}",
          info["collision"] == pc and info["collision_type"] == pt and abs(r - pr) < 1e-12
          and pos == ppos and term == pc)

print("\n=== Robot already at its goal ===")
pos, r, term, _, info = env.test_step(GOAL_A, (2, 2), L, W)       # A at goal asks Left
check(f"A at goal asks Left: stays {pos[0]}, r={r} (-0.1, no invalid, no arrival bonus)",
      pos[0] == GOAL_A and abs(r + 0.1) < 1e-12 and info["invalid_moves"] == 0 and not term)
pos, r, _, _, info = env.test_step(GOAL_A, (2, 2), U, W)          # (1,4) is free, but a robot at its goal ignores the request
check("A at goal asks Up (free cell): still stays", pos[0] == GOAL_A)
pos, r, term, _, info = env.test_step((2, 3), (1, 1), R, W)       # A newly arrives
check(f"A newly arrives: r={r:.1f} (-0.1+5=4.9), k={info['newly_arrived']}, term={term}",
      abs(r - 4.9) < 1e-12 and info["newly_arrived"] == 1 and not term)
pos, r, term, _, info = env.test_step(GOAL_A, (1, 1), W, W)       # next step, A still at goal
check(f"A already at goal, next step: r={r} (-0.1), no repeated +5", abs(r + 0.1) < 1e-12 and info["newly_arrived"] == 0)
pos, r, term, _, info = env.test_step((2, 3), (2, 1), R, L)       # both arrive same step? B (2,1)->(2,0)
check(f"both arrive together: r={r:.1f} (-0.1+10+5=14.9), term={term}, success={info['success']}",
      abs(r - 14.9) < 1e-9 and term and info["success"])
pos, r, term, _, info = env.test_step((2, 4), (2, 1), W, L)       # A at goal, B arrives -> I=1, k=1
check(f"second robot arrives last: r={r:.1f} (-0.1+5+5=9.9), term={term}",
      abs(r - 9.9) < 1e-9 and term and info["success"])
pos, r, _, _, info = env.test_step((1, 1), (3, 3), R, U)          # invalid x1 (A into (1,2)); B up -> (2,3)
check(f"one invalid move: r={r:.1f} (-0.1-1=-1.1), b={info['invalid_moves']}",
      abs(r + 1.1) < 1e-12 and info["invalid_moves"] == 1)
pos, r, _, _, info = env.test_step(GOAL_A, (4, 4), R, D)          # A at goal asks Right (off-grid): not counted; B asks Down (off-grid): counted
check(f"invalid by a robot at goal is not counted: b={info['invalid_moves']} (only B)", info["invalid_moves"] == 1)

print("\n=== Entering a waiting robot's cell is a collision ===")
_, r, term, _, info = env.test_step((2, 3), (2, 4), R, W)   # A walks into B, who is just waiting at (2,4)
check(f"A enters waiting B's cell: collision={info['collision']}, r={r}", info["collision"] and r == -10.0)

print("\n=== 40-step truncation ===")
env.reset()
for i in range(40):
    _, _, term, trunc, _ = env.step(5 * W + W)
    if term or trunc: break
check(f"40 joint waits -> truncated at step {i+1}, terminated={term}", trunc and not term and i == 39)

print("\n=== A hand-drawn collision-free route is accepted by the environment (NOT a planner) ===")
route = [(R, U), (R, L), (R, W), (R, D), (W, L), (W, L), (W, L)]
env.reset(); tot = 0; fine = True
for aa, ab in route:
    pos, r, term, trunc, info = env.step(5 * aa + ab); tot += r
    fine &= not info["collision"]
check(f"7-step route: no collision, finishes at {pos}, return={tot:.1f} ",
      fine and term and info["success"] and pos == (GOAL_A, GOAL_B))
print(f"   return = {tot:.2f}   (hand: 5 plain steps -0.5, + step4 4.9, + step7 9.9 = 14.30)")
check("hand return matches", abs(tot - 14.3) < 1e-9)

print("\nALL PASSED" if ok else "\nSOME FAILED")
raise SystemExit(0 if ok else 1)
