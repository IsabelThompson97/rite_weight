"""Generate synthetic 1D double-well trajectory data for the rite_weight tutorial.

Simulates N_TRAJ short Brownian-dynamics trajectories of N_FRAMES frames each
in the double-well potential from theory.py, seeded uniformly across x
(SEED_RANGE) rather than from equilibrium -- that mismatch is what the
tutorial's reweighting corrects.

Consecutive frames within each trajectory become one trans_from/trans_to
pair (N_FRAMES - 1 pairs per trajectory), each inheriting its trajectory's
weight. No weights_in file is written; the tutorial relies on
rite_weight_iter's default uniform starting weights.

Also writes trans_from_state.npy / trans_to_state.npy (source/sink/
intermediate labels, for the rate calculation) and trajectories.npy (the
raw (N_TRAJ, N_FRAMES) array).
"""
import os

import numpy as np

from theory import D, X_S, dU

N_TRAJ = 100
N_FRAMES = 100
LAG_TIME = 0.01
DT = 0.0005
SEED_RANGE = (-0.3,0.3)
SEED = 0

OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')


def simulate_trajectories(n_traj, n_frames, lag_time, dt, seed_range, rng):
    """Return an (n_traj, n_frames) array of recorded x positions."""
    n_sub = max(1, int(round(lag_time / dt)))
    step = np.sqrt(2.0 * D * dt)

    x = rng.uniform(seed_range[0], seed_range[1], size=n_traj)
    frames = np.empty((n_traj, n_frames))
    frames[:, 0] = x
    for f in range(1, n_frames):
        for _ in range(n_sub):
            x = x - D * dU(x) * dt + step * rng.standard_normal(n_traj)
        frames[:, f] = x
    return frames


def label_states(x):
    """0 = source (x <= -X_S), 1 = sink (x >= X_S), 2 = intermediate."""
    labels = np.full(x.shape, 2, dtype=np.int64)
    labels[x <= -X_S] = 0
    labels[x >= X_S] = 1
    return labels


def main():
    rng = np.random.default_rng(SEED)
    frames = simulate_trajectories(N_TRAJ, N_FRAMES, LAG_TIME, DT, SEED_RANGE, rng)

    trans_from = frames[:, :-1].reshape(-1)
    trans_to = frames[:, 1:].reshape(-1)
    labels_from = label_states(trans_from)
    labels_to = label_states(trans_to)

    os.makedirs(OUTDIR, exist_ok=True)
    np.save(os.path.join(OUTDIR, 'trans_from_Rfeat.npy'), trans_from[:, None])
    np.save(os.path.join(OUTDIR, 'trans_to_Rfeat.npy'), trans_to[:, None])
    np.save(os.path.join(OUTDIR, 'trans_from_state.npy'), labels_from)
    np.save(os.path.join(OUTDIR, 'trans_to_state.npy'), labels_to)
    np.save(os.path.join(OUTDIR, 'trajectories.npy'), frames)

    print("wrote %d transition pairs (%d trajectories x %d frames) to %s"
          % (len(trans_from), N_TRAJ, N_FRAMES, OUTDIR))
    print("lag_time = %g, lag/trajectory = %g" % (LAG_TIME, LAG_TIME * (N_FRAMES - 1)))
    print("from-labels  source: %5d   sink: %5d   intermediate: %5d"
          % ((labels_from == 0).sum(), (labels_from == 1).sum(), (labels_from == 2).sum()))
    print("to-labels    source: %5d   sink: %5d   intermediate: %5d"
          % ((labels_to == 0).sum(), (labels_to == 1).sum(), (labels_to == 2).sum()))


if __name__ == '__main__':
    main()
