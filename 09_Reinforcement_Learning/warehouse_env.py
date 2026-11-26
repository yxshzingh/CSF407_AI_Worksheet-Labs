"""Single-robot warehouse environment (CS F407, Lab 9).

5x5 grid, positions are (r, c), rows grow downwards.
Actions: 0=Up, 1=Down, 2=Left, 3=Right, 4=Wait.
Movement is deterministic. Termination = reaching the goal.
Truncation = the 40-step collection cutoff (NOT part of the task).
"""

N = 5
OBSTACLES = frozenset({(0, 2), (1, 2), (3, 2), (4, 2)})
START = (2, 0)
GOAL = (2, 4)
MAX_STEPS = 40
GAMMA = 0.95

ACTION_NAMES = ["Up", "Down", "Left", "Right", "Wait"]
# (d_row, d_col) for each action code
MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1), (0, 0)]

R_GOAL, R_INVALID, R_STEP = 10.0, -1.0, -0.1


def state_index(pos):
    """Cell (r, c) -> table / one-hot index 5r + c."""
    return N * pos[0] + pos[1]


def is_free(pos):
    r, c = pos
    return 0 <= r < N and 0 <= c < N and pos not in OBSTACLES


class WarehouseEnv:
    def __init__(self, start=START, goal=GOAL, max_steps=MAX_STEPS):
        self.start, self.goal, self.max_steps = start, goal, max_steps
        self.pos, self.t = start, 0

    def reset(self, start=None):
        self.pos = self.start if start is None else start
        self.t = 0
        return self.pos

    def step(self, action):
        """Return (next_pos, reward, terminated, truncated, info).

        The environment never resets itself, so next_pos is always the
        true next state (needed for the TD target at truncation)."""
        dr, dc = MOVES[action]
        target = (self.pos[0] + dr, self.pos[1] + dc)
        # Wait is a valid action; only a *move* into a wall/obstacle is invalid.
        invalid = action != 4 and not is_free(target)
        if not invalid:
            self.pos = target
        self.t += 1

        terminated = self.pos == self.goal
        if terminated:
            reward = R_GOAL
        elif invalid:
            reward = R_INVALID
        else:
            reward = R_STEP
        truncated = (self.t >= self.max_steps) and not terminated
        return self.pos, reward, terminated, truncated, {"invalid": invalid}

    # ---- test mode: put the robot anywhere, take ONE action, no learning ----
    def test_step(self, pos, action, t=0):
        self.pos, self.t = pos, t
        return self.step(action)
