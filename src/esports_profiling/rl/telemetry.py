import numpy as np


TIMING_FEATURES = ("hit_rate", "wrong_lane", "omission", "early", "late",
                   "offset_q25_ms", "offset_median_ms", "offset_q75_ms", "offset_sd_ms")


def timing_features(offset, wrong):
    """The fixed 100-note, two-lane calibration used by the pilot."""
    offset, wrong = np.asarray(offset, dtype=float), np.asarray(wrong)
    if offset.ndim != 2 or offset.shape[1] != 100 or wrong.shape != offset.shape:
        raise ValueError("Expected matching batches of 100 baseline notes.")
    if (wrong.dtype.kind != "b" or np.isinf(offset).any() or (np.isnan(offset) & wrong).any()):
        raise ValueError("Invalid baseline offsets or wrong-lane flags.")
    return np.column_stack((events(offset, wrong), timing(offset)))


def timing(offset):
    """Signed offset quartiles and population SD over actual key presses."""
    valid = np.isfinite(offset).any(axis=1)
    stats = np.zeros((len(offset), 4))
    if not valid.any():
        return stats
    stats[valid, :3] = np.nanquantile(offset[valid], [0.25, 0.5, 0.75], axis=1).T
    stats[valid, 3] = np.nanstd(offset[valid], axis=1)
    return stats


def events(offset, wrong):
    """All attempted notes count. A wrong key can also be early or late."""
    missing = np.isnan(offset)
    hit = ~wrong & (np.abs(offset) <= 50)
    flags = [hit, wrong & ~missing, missing, offset < -50, offset > 50]
    return np.column_stack([flag.mean(axis=1) for flag in flags])
