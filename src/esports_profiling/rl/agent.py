"""Tabular Q-learning from observations and rewards in the two-lane task."""

import random

from .env import ACTIONS, STEP_MS


def greedy(table, state):
    """Wait on ties, including states never visited during training."""
    values = table.get(state, (0.0, 0.0, 0.0))
    return ACTIONS[values.index(max(values))]


def rule(state, threshold=0, deadline=100, start=100):
    """Commit on enough evidence after the opening time, or at the deadline."""
    t, evidence, _ = state
    if t > deadline and (t > start or abs(evidence) < threshold):
        return "wait"
    return "right" if evidence > 0 else "left"


def train(envs, episodes, seed):
    """Cycle conditions and return Q values, action counts and block rewards."""
    rng = random.Random(seed)
    table, counts, history = {}, {}, []
    hits = 0
    block = max(1, episodes // 30)
    for i in range(episodes):
        env = envs[i % len(envs)]
        state = env.reset()
        # Explore complete wait sequences so late actions remain reachable.
        explore = rng.random() < 0.5 - 0.45 * i / episodes
        if explore:
            press_at = rng.choice(range(state.remaining_ms, -state.window_ms, -STEP_MS))
        while state is not None:
            if explore:
                action = "wait" if state.remaining_ms > press_at else rng.choice(("left", "right"))
            else:
                action = greedy(table, state)
            following, reward, done = env.step(action)
            target = reward if done else reward + max(table.get(following, (0.0,)))
            values = table.setdefault(state, [0.0, 0.0, 0.0])
            visits = counts.setdefault(state, [0, 0, 0])
            j = ACTIONS.index(action)
            visits[j] += 1
            values[j] += (target - values[j]) / visits[j] ** 0.7
            state = following
        hits += reward
        if (i + 1) % block == 0 or i + 1 == episodes:
            history.append((i + 1, hits / (i % block + 1)))
            hits = 0
    return table, counts, history
