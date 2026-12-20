"""One note per episode. Only the observation is available for choosing actions."""

import csv
import math
import tomllib
from pathlib import Path
from typing import NamedTuple

import numpy as np


STEP_MS = 20
MEAN_DELAY_MS = 100
LANES = ("left", "right")
ACTIONS = ("wait", *LANES)


class Observation(NamedTuple):
    remaining_ms: int
    evidence: int  # Right cues minus left cues.
    window_ms: int


class RhythmEnv:
    """Call reset() for each note, then step(action) until the episode ends."""

    def __init__(self, *, seed, player_id, cue_reliability, motor_sd_ms,
                 preview_ms, window_ms, known_lane=False):
        if not 0.5 <= cue_reliability <= 1:
            raise ValueError("cue_reliability must be between 0.5 and 1.")
        if not math.isfinite(motor_sd_ms) or motor_sd_ms <= 0:
            raise ValueError("motor_sd_ms must be positive and finite.")
        if any(type(t) is not int or t <= 0 for t in (preview_ms, window_ms)):
            raise ValueError("preview_ms and window_ms must be positive integer milliseconds.")
        if not isinstance(known_lane, bool):
            raise ValueError("known_lane must be a boolean.")

        self.player_id = player_id
        self.preview_ms = preview_ms
        self.window_ms = window_ms
        self.known_lane = known_lane
        self._p = cue_reliability
        self._motor_sd_ms = motor_sd_ms
        variance = math.log1p((motor_sd_ms / MEAN_DELAY_MS) ** 2)
        self._log_mean = math.log(MEAN_DELAY_MS) - variance / 2
        self._log_sd = math.sqrt(variance)
        # Extra waits must not change the next target or the motor noise sequence.
        streams = np.random.SeedSequence(seed).spawn(3)
        self._targets, self._cues, self._motor = map(np.random.default_rng, streams)
        self._note_id = 0
        self._state = None
        self.gameplay = self.internals = None

    def _observe(self, remaining_ms, evidence):
        correct = self.known_lane or self._cues.random() < self._p
        signal = 1 if self._target == "right" else -1
        evidence += signal if correct else -signal
        self._state = Observation(remaining_ms, evidence, self.window_ms)
        return self._state

    def reset(self):
        """Start a new note. Collect the previous log rows before resetting."""
        self._note_id += 1
        self.gameplay = self.internals = None
        self._target = LANES[self._targets.integers(2)]
        return self._observe(self.preview_ms, 0)

    def step(self, action):
        """Return (next observation or None, reward, done). No waiting penalty."""
        if self._state is None:
            raise RuntimeError("Call reset() before taking an action.")
        if action not in ACTIONS:
            raise ValueError(f"Expected one of {ACTIONS}.")

        remaining, evidence, window = self._state
        omission = action == "wait"
        if omission:
            remaining -= STEP_MS
            if remaining > -window:
                return self._observe(remaining, evidence), 0, False
            delay = offset = None
        else:
            delay = self._motor.lognormal(self._log_mean, self._log_sd)
            offset = delay - remaining

        hit = offset is not None and action == self._target and abs(offset) <= window
        ids = {"player_id": self.player_id, "note_id": self._note_id}
        self.gameplay = {
            **ids, "target": self._target, "key": None if omission else action,
            "offset_ms": offset, "hit": hit, "omission": omission,
            "preview_ms": self.preview_ms, "window_ms": window, "known_lane": self.known_lane,
        }
        self.internals = {
            **ids, "cue_reliability": self._p, "motor_sd_ms": self._motor_sd_ms,
            "evidence": evidence, "commit_remaining_ms": None if omission else remaining,
            "delay_ms": delay,
        }
        self._state = None
        return None, int(hit), True


def main():
    """Trace a fixed rule that waits for two votes in the lead or an 80 ms deadline."""
    config = tomllib.loads(Path("configs/rl.toml").read_text(encoding="utf-8"))
    env = RhythmEnv(**config["environment"])
    state = env.reset()
    print("Remaining (ms)   Evidence   Action   Reward")
    while state is not None:
        action = "wait"
        if abs(state.evidence) >= 2 or state.remaining_ms <= 80:
            action = "right" if state.evidence > 0 else "left"
        next_state, reward, _ = env.step(action)
        print(f"{state.remaining_ms:14d}   {state.evidence:+8d}   {action:6}   {reward}")
        state = next_state

    output = Path("data/synthetic/rl")
    output.mkdir(parents=True, exist_ok=True)
    for name, row in (("gameplay", env.gameplay), ("internals", env.internals)):
        with (output / f"trace_{name}.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=row.keys())
            writer.writeheader()
            writer.writerow(row)
    print(f"Target {env.gameplay['target']}, offset {env.gameplay['offset_ms']:+.2f} ms")
    print(f"Saved gameplay and simulator logs in {output}")


if __name__ == "__main__":
    main()
