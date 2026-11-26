"""Two-robot warehouse (CS F407, Lab 9, Part III).

State  : (pA, pB), each a (r, c) cell.   Joint action j = 5*aA + aB, 25 values.
Moves are simultaneous: both proposals come from the SAME old state.
Collision (episode terminates, OLD positions retained, reward -10):
  * same cell  : proposed positions equal (this includes entering a waiting robot's cell)
  * swap       : A->old B and B->old A in one step
Following a robot into a cell it is vacating is allowed (final cells differ, no swap).
Reward (team): -10 on collision, else -0.1 - b + 5k + 5I
  b = invalid moves by robots NOT already at their goal, k = newly arrived, I = both now at goals.
"""
import numpy as np
from warehouse_env import MOVES, is_free, MAX_STEPS, state_index

START_A, GOAL_A = (2, 0), (2, 4)
START_B, GOAL_B = (2, 4), (2, 0)


def encode_joint(state):
    """Two concatenated length-25 one-hots -> 50 inputs."""
    pA, pB = state
    v = np.zeros(50, dtype=np.float32)
    v[state_index(pA)] = 1.0
    v[25 + state_index(pB)] = 1.0
    return v


def decode_action(j):
    return divmod(j, 5)          # (aA, aB)


class TwoRobotEnv:
    def __init__(self, startA=START_A, startB=START_B, max_steps=MAX_STEPS):
        self.startA, self.startB, self.max_steps = startA, startB, max_steps
        self.goals = (GOAL_A, GOAL_B)
        self.pos, self.t = (startA, startB), 0

    def reset(self, startA=None, startB=None):
        self.pos = (startA or self.startA, startB or self.startB)
        self.t = 0
        return self.pos

    def _propose(self, p, a, goal):
        """Return (proposed cell, invalid?). A robot at its goal stays, never 'invalid'."""
        if p == goal:
            return p, False
        dr, dc = MOVES[a]
        tgt = (p[0] + dr, p[1] + dc)
        if a != 4 and not is_free(tgt):
            return p, True
        return tgt, False

    def step(self, j):
        aA, aB = decode_action(j)
        oldA, oldB = self.pos
        newA, invA = self._propose(oldA, aA, self.goals[0])
        newB, invB = self._propose(oldB, aB, self.goals[1])
        b = int(invA) + int(invB)
        self.t += 1

        same = newA == newB
        swap = (newA == oldB) and (newB == oldA) and oldA != oldB
        collision = same or swap
        if collision:
            reward, new_pos = -10.0, (oldA, oldB)           # old positions retained
            k, both = 0, False
        else:
            new_pos = (newA, newB)
            k = int(newA == GOAL_A and oldA != GOAL_A) + int(newB == GOAL_B and oldB != GOAL_B)
            both = newA == GOAL_A and newB == GOAL_B
            reward = -0.1 - b + 5 * k + 5 * int(both)
        self.pos = new_pos
        terminated = collision or both
        truncated = (self.t >= self.max_steps) and not terminated
        info = {"collision": collision, "collision_type": "same" if same else ("swap" if swap else None),
                "success": both and not collision, "invalid_moves": b, "newly_arrived": k}
        return self.pos, reward, terminated, truncated, info

    def test_step(self, posA, posB, aA, aB, t=0):
        self.pos, self.t = (posA, posB), t
        return self.step(5 * aA + aB)
