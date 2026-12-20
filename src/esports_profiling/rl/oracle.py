"""Finite-horizon hit probabilities given noisy cues and a lognormal movement delay."""

import math
from functools import cache
from statistics import NormalDist

import numpy as np

from .env import ACTIONS, MEAN_DELAY_MS, STEP_MS, Observation


def solve(cue_reliability, motor_sd_ms, preview_ms, window_ms, policy=None):
    """Return exact expected reward and actions for the optimal or a supplied policy."""
    p = cue_reliability
    variance = math.log1p((motor_sd_ms / MEAN_DELAY_MS) ** 2)
    log_delay = NormalDist(math.log(MEAN_DELAY_MS) - variance / 2, math.sqrt(variance))
    actions = {}

    def cdf(t):
        return log_delay.cdf(math.log(t)) if t > 0 else 0.0

    @cache
    def value(t, d):
        if t <= -window_ms:
            return 0.0
        # With equal lane priors the accumulated vote difference is sufficient.
        majority = 1 / (1 + ((1 - p) / p) ** abs(d))
        right = majority if d >= 0 else 1 - majority
        next_right = p * right + (1 - p) * (1 - right)
        wait = (next_right * value(t - STEP_MS, d + 1)
                + (1 - next_right) * value(t - STEP_MS, d - 1))
        timed = cdf(t + window_ms) - cdf(t - window_ms)
        rewards = {"wait": wait, "left": (1 - right) * timed, "right": right * timed}
        state = Observation(t, d, window_ms)
        action = max(ACTIONS, key=rewards.get) if policy is None else policy(state)
        actions[state] = action
        return rewards[action]

    # A learned policy can behave differently after the two initial signals.
    score = (value(preview_ms, -1) + value(preview_ms, 1)) / 2
    return score, actions


CONDITIONS = ('standard', 'preview', 'wide')


def gains(rates):
    """Preview and wider-window gains relative to the same standard condition, in pp."""
    standard, preview, wide = rates
    return 100 * np.array([preview - standard, wide - standard])


def forward(p, sd, conditions, policy=None):
    """Integrate the simulator over cue and delay draws for a given profile."""
    return gains([solve(float(p), float(sd), *conditions[c], policy)[0] for c in CONDITIONS])
