"""Plots for reweighting runs.

plot_weight_evolution  density along one coordinate, one line per iteration.
plot_rate_convergence  MFPT / rate / flux against iteration.

matplotlib is imported inside the functions, so the rest of the package works
without it.
"""

import numpy as np
import h5py


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _read_weights_history(h5_path, max_lines=None):
    """Read weights_history and the iteration number of each saved row."""
    with h5py.File(h5_path, 'r') as f:
        if 'weights_history' not in f:
            raise KeyError("'weights_history' not found in %s" % h5_path)
        weights = np.array(f['weights_history'])
        weightout_fq = int(f.attrs.get('weightout_fq', 1))

    # A run that stopped early leaves trailing all-zero rows; drop them.
    keep = weights.sum(axis=1) > 0
    if not keep.any():
        raise ValueError("no non-empty rows in weights_history of %s" % h5_path)
    saved_idx = np.flatnonzero(keep)
    weights = weights[saved_idx]
    iterations = saved_idx * weightout_fq

    if max_lines is not None and len(weights) > max_lines:
        pick = np.unique(np.linspace(0, len(weights) - 1, max_lines).astype(int))
        weights, iterations = weights[pick], iterations[pick]

    return weights, iterations


def _density(coord, weights, edges):
    """Weight-normalised probability density on the given bin edges."""
    w = np.clip(np.asarray(weights, dtype=np.float64), 0.0, None)
    total = w.sum()
    if total <= 0:
        return np.zeros(len(edges) - 1)
    hist, _ = np.histogram(coord, bins=edges, weights=w / total)
    return hist / np.diff(edges)


# --------------------------------------------------------------------------
# 1. equilibrium reweighting: distribution vs iteration
# --------------------------------------------------------------------------
def plot_weight_evolution(h5_path, feat, coord_column=0, bins=60,
                          input_weights=None, coord_range=None,
                          max_lines=None, cmap='cividis', ax=None,
                          xlabel=None, ylabel='Probability Density',
                          cbar_label='RiteWeight Iteration',
                          input_label='Input Data', linewidth=0.8,
                          ylim=None, show_input=True):
    """Reweighted density along one coordinate, one line per saved iteration.
    """
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable

    if isinstance(feat, str):
        feat = np.load(feat)
    feat = np.asarray(feat)
    if feat.ndim == 1:
        feat = feat[:, None]
    coord = feat[:, coord_column].astype(np.float64)

    weights, iterations = _read_weights_history(h5_path, max_lines=max_lines)
    if weights.shape[1] != len(coord):
        raise ValueError(
            "weights_history has %d segments but the feature array has %d. "
            "Pass the same trans_from features the run used."
            % (weights.shape[1], len(coord)))

    if coord_range is None:
        coord_range = (coord.min(), coord.max())
    edges = (np.histogram_bin_edges(coord, bins=bins, range=coord_range)
             if np.isscalar(bins) else np.asarray(bins))
    centers = 0.5 * (edges[:-1] + edges[1:])

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.5))

    # LineCollection so a run with thousands of saved frames still renders fast.
    curves = [np.column_stack([centers, _density(coord, w, edges)])
              for w in weights]
    norm = Normalize(vmin=iterations.min(), vmax=iterations.max())
    lc = LineCollection(curves, cmap=cmap, norm=norm, linewidths=linewidth)
    lc.set_array(iterations.astype(float))
    ax.add_collection(lc)

    if show_input and input_weights is not None:
        if isinstance(input_weights, str):
            input_weights = np.load(input_weights)
        ax.plot(centers, _density(coord, input_weights, edges),
                'r--', linewidth=2.0, label=input_label, zorder=5)
        ax.legend(loc='upper right')

    ax.set_xlim(edges[0], edges[-1])
    if ylim is None:
        ymax = max(c[:, 1].max() for c in curves)
        ax.set_ylim(0, ymax * 1.05)
    else:
        ax.set_ylim(*ylim)
    ax.set_xlabel(xlabel if xlabel is not None
                  else 'Coordinate %d' % coord_column,
                  fontsize=13, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=13, fontweight='bold')

    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = ax.figure.colorbar(sm, ax=ax)
    cbar.set_label(cbar_label, fontsize=13, fontweight='bold')

    return ax, cbar


# --------------------------------------------------------------------------
# 2. rate run: estimate vs iteration
# --------------------------------------------------------------------------
def plot_rate_convergence(h5_path, quantity='mfpt', lag_time=1.0,
                          time_per_lag=1.0, ax=None, logy=False,
                          n_last=100, show_average=True, ylabel=None,
                          color='#1f4e79', label=None):
    """MFPT, rate or flux as a function of reweighting iteration.
    """
    import matplotlib.pyplot as plt
    from rite_weight import rate_utils as ru

    quantity = quantity.lower()
    if quantity not in ('mfpt', 'rate', 'flux'):
        raise ValueError("quantity must be 'mfpt', 'rate' or 'flux'")

    iterations, flux = ru.read_flux_history(h5_path)
    if quantity == 'flux':
        values, default_label = flux, 'Flux into sink'
    elif quantity == 'rate':
        values = ru.flux_to_rate(flux, lag_time) / float(time_per_lag)
        default_label = 'Rate'
    else:
        values = ru.flux_to_mfpt(flux, lag_time) * float(time_per_lag)
        default_label = 'MFPT'

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.5))

    ax.plot(iterations, values, '-', color=color, linewidth=1.5,
            label=label if label is not None else default_label)

    if show_average:
        avg = ru.average_last(values, n_last)
        if np.isfinite(avg):
            ax.axhline(avg, color='r', linestyle='--', linewidth=1.5,
                       label='mean of last %d: %.4g'
                             % (min(n_last, len(values)), avg))

    if logy:
        ax.set_yscale('log')
    ax.set_xlabel('RiteWeight Iteration', fontsize=13, fontweight='bold')
    ax.set_ylabel(ylabel if ylabel is not None else default_label,
                  fontsize=13, fontweight='bold')
    ax.legend(loc='best')

    return ax, values
