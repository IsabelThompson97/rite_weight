"""Bootstrap error bars and a convergence check for rite_weight.
"""

from __future__ import annotations

import glob
import os
import tempfile

import numpy as np

from rite_weight.rite_weight import rite_weight_model
from rite_weight import rate_utils as ru
from rite_weight.plotting_utils import _read_weights_history

__all__ = [
    'data_bootstrap_equilibrium',
    'data_bootstrap_rate',
    'bootstrap_equilibrium_histogram',
    'convergence_check',
    'estimate_rel_thresh',
    'rate_convergence_check',
    'equilibrium_convergence_check',
    'plot_bootstrap_equilibrium',
]


# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------
def _mean_std_ci95(x, axis=0):
    """Mean, std, and 2.5/97.5 percentile edges along `axis`."""
    return (np.nanmean(x, axis=axis), np.nanstd(x, axis=axis, ddof=1),
           np.nanpercentile(x, 2.5, axis=axis), np.nanpercentile(x, 97.5, axis=axis))


def _remove_if_exists(path):
    if os.path.exists(path):
        os.remove(path)


def _replicate_paths(out_dir, b):
    """idx/avg_last file paths for bootstrap replicate b."""
    return (os.path.join(out_dir, 'boot_%d_idx.npy' % b),
           os.path.join(out_dir, 'boot_%d_avg_last.npy' % b))


def _resample_transition_pairs(config, rng, tmp_dir, idx=None, weights_started=None):
    """One bootstrap resample of the transition-pair data, written to tmp_dir.

    Resamples with replacement (or reuses `idx` if given) so each
    transition pair stays intact. `weights_started`, if given, is resampled
    with the same idx so each entry still lines up with its pair.
    Returns (new_config, idx, resampled_weights_started).
    """
    trans_from = np.load(config['trans_from_Rfeat_path'])
    if idx is None:
        idx = rng.integers(0, len(trans_from), size=len(trans_from))

    new_config = dict(config)
    for key in ('trans_from_Rfeat_path', 'trans_to_Rfeat_path',
               'trans_from_state_path', 'trans_to_state_path'):
        if key in config:
            path = os.path.join(tmp_dir, key + '.npy')
            np.save(path, np.load(config[key])[idx])
            new_config[key] = path

    boot_weights_started = (None if weights_started is None
                            else np.asarray(weights_started)[idx])
    return new_config, idx, boot_weights_started


def _list_bootstrap_replicates(out_dir):
    """(idx_path, avg_path) pairs for every boot_<b> replicate in out_dir."""
    idx_paths = sorted(glob.glob(os.path.join(out_dir, 'boot_*_idx.npy')),
                       key=lambda p: int(os.path.basename(p).split('_')[1]))
    pairs = [(p, p.replace('_idx.npy', '_avg_last.npy')) for p in idx_paths]
    return [(i, a) for i, a in pairs if os.path.exists(a)]


def _equilibrium_replicate(config, clusters, total_iterations, weightout_fq,
                           save_last, seed, out_dir, b, rng, keep_h5,
                           weights_started=None, overwrite=False, **run_kwargs):
    """Replicate b's equilibrium bootstrap weights, reusing out_dir if already run.

    `weights_started`, if given, is resampled with the same bootstrap index
    as the transition pairs before seeding rite_weight_iter. `overwrite`
    reruns and overwrites an existing replicate instead of reusing it.
    Returns (idx, weights).
    """
    idx_path, avg_path = _replicate_paths(out_dir, b)
    if not overwrite and os.path.exists(idx_path) and os.path.exists(avg_path):
        return np.load(idx_path), np.load(avg_path)

    os.makedirs(out_dir, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp_dir:
        boot_config, idx, boot_weights_started = _resample_transition_pairs(
            config, rng, tmp_dir, weights_started=weights_started)
        np.save(idx_path, idx)
        out_file = os.path.join(out_dir, 'boot_%d' % b)
        model = rite_weight_model(boot_config)
        model.rite_weight_iter(weights_started=boot_weights_started,
                               clusters=clusters, total_iterations=total_iterations,
                               weightout_fq=weightout_fq, output_file=out_file,
                               save_last=save_last, seed=seed + b, **run_kwargs)
    if not keep_h5:
        _remove_if_exists(out_file + '.h5')
    return idx, np.load(out_file + '_avg_last.npy')


# ---------------------------------------------------------------------------
# data (case) bootstrap
# ---------------------------------------------------------------------------
def data_bootstrap_equilibrium(config, clusters, total_iterations, weightout_fq,
                               feat, coord_column=0, n_bins=30, coord_range=None,
                               n_boot=20, save_last=100, seed=0,
                               out_dir='bootstrap_equilibrium', keep_h5=False,
                               weights_started=None, overwrite=True, **run_kwargs):
    """Case bootstrap for the equilibrium weight distribution.

    Resamples the transition pairs n_boot times, refits rite_weight_iter on
    each, and bins the resulting weights along one feature coordinate (see
    bootstrap_equilibrium_histogram). `feat` is the trans_from feature array
    (or a path to it), same as trans_from_Rfeat_path. `weights_started`, if
    given, is resampled along with the transition pairs for each replicate,
    same as rite_weight_iter's own weights_started -- otherwise every
    replicate starts from the uniform default regardless of what the real
    run used. `overwrite` (default True) reruns every replicate even if
    out_dir already has one from a previous call; pass False to reuse
    existing replicates instead, as data_bootstrap_rate does with eq_dir.
    """
    rng = np.random.default_rng(seed)
    for b in range(n_boot):
        _equilibrium_replicate(config, clusters, total_iterations, weightout_fq,
                               save_last, seed, out_dir, b, rng, keep_h5,
                               weights_started=weights_started, overwrite=overwrite,
                               **run_kwargs)

    return bootstrap_equilibrium_histogram(out_dir, feat, coord_column=coord_column,
                                           n_bins=n_bins, coord_range=coord_range)


def data_bootstrap_rate(config, clusters, total_iterations, weightout_fq,
                        n_boot=20, save_last=100, seed=0,
                        out_dir='bootstrap_rate', eq_dir='bootstrap_equilibrium',
                        keep_h5=False, eq_weights_started=None, **run_kwargs):
    """Case bootstrap for the rate / MFPT estimate.

    Each replicate seeds rite_weight_rate_iter with the matching
    equilibrium bootstrap replicate's converged weights (reused from
    eq_dir, or run there if missing), then resamples and refits. Returns
    mean/std/95% edges of flux, rate and MFPT across n_boot replicates.
    `eq_weights_started`, if given, seeds that underlying equilibrium
    bootstrap the same way data_bootstrap_equilibrium's weights_started does.
    """
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)

    fluxes, rates, mfpts = [], [], []
    for b in range(n_boot):
        idx, weights_started = _equilibrium_replicate(
            config, clusters, total_iterations, weightout_fq, save_last,
            seed, eq_dir, b, rng, keep_h5, weights_started=eq_weights_started)

        with tempfile.TemporaryDirectory() as tmp_dir:
            boot_config, idx, _ = _resample_transition_pairs(config, rng, tmp_dir, idx=idx)
            idx_path, _ = _replicate_paths(out_dir, b)
            np.save(idx_path, idx)

            out_file = os.path.join(out_dir, 'boot_%d' % b)
            model = rite_weight_model(boot_config)
            summary = model.rite_weight_rate_iter(
                weights_started=weights_started, clusters=clusters,
                total_iterations=total_iterations, weightout_fq=weightout_fq,
                output_file=out_file, save_last=save_last, seed=seed + b,
                **run_kwargs)

        if not keep_h5:
            _remove_if_exists(out_file + '.h5')

        fluxes.append(summary['flux_avg_last'])
        rates.append(summary['rate_avg_last'])
        mfpts.append(summary['mfpt_avg_last'])

    def summarize(values):
        mean, std, lo, hi = _mean_std_ci95(np.array(values))
        return {'mean': float(mean), 'std': float(std), 'ci_lo': float(lo), 'ci_hi': float(hi)}

    return {'flux': summarize(fluxes), 'rate': summarize(rates), 'mfpt': summarize(mfpts),
           'n_boot': n_boot, 'out_dir': out_dir, 'eq_dir': eq_dir}


def bootstrap_equilibrium_histogram(out_dir, feat, coord_column=0, n_bins=30,
                                    coord_range=None):
    """Bin every replicate's weights along one coordinate; summarize the spread.

    Reads the saved boot_<b>_idx.npy / boot_<b>_avg_last.npy files (not the
    .h5 runs), so this can be rerun anytime with different binning. `feat`
    must be the same trans_from feature array the bootstrap run used.
    """
    if isinstance(feat, str):
        feat = np.load(feat)
    coord = np.asarray(feat)[:, coord_column]
    if coord_range is None:
        coord_range = (coord.min(), coord.max())
    edges = np.histogram_bin_edges(coord, bins=n_bins, range=coord_range)
    centers = 0.5 * (edges[:-1] + edges[1:])

    replicates = _list_bootstrap_replicates(out_dir)
    if not replicates:
        raise FileNotFoundError(
            "no boot_<b>_idx.npy / boot_<b>_avg_last.npy pairs found in %s" % out_dir)

    hists = np.empty((len(replicates), len(centers)))
    for i, (idx_path, avg_path) in enumerate(replicates):
        boot_coord = coord[np.load(idx_path)]
        hist, _ = np.histogram(boot_coord, bins=edges, weights=np.load(avg_path))
        hists[i] = hist / hist.sum()

    mean, std, lo, hi = _mean_std_ci95(hists, axis=0)
    return {
        'bin_centers': centers, 'mean': mean, 'std': std, 'ci_lo': lo, 'ci_hi': hi,
        'max_std': float(std.max()), 'min_std': float(std.min()),
        'n_boot': len(replicates), 'out_dir': out_dir,
    }


# ---------------------------------------------------------------------------
# convergence check
# ---------------------------------------------------------------------------
def _tail_windows(values):
    """Last 20% of values, split into an earlier and later 10% window."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    tail = values[int(len(values) * 0.8):]
    mid = len(tail) // 2
    return tail[:mid], tail[mid:]


def _window_iat(x, max_lag=None):
    """Integrated autocorrelation time from the empirical autocorrelation function.

    Initial positive sequence estimator (Geyer 1992): sum autocorrelations
    until the first non-positive one. Floored at the AR(1) closed form from
    the lag-1 correlation alone: a short window (e.g. a rate run's tail
    window) often can't measure more than a lag or two reliably, so the raw
    sum stops early and misses the geometric tail the AR(1) formula
    extrapolates -- without the floor that under-corrects, giving a
    too-tight rel_thresh. Falls back to 1.0 (no correction) for a constant
    or too-short input.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 2:
        return 1.0
    x = x - x.mean()

    fft = np.fft.rfft(x, n=2 * n)
    acf = np.fft.irfft(fft * np.conjugate(fft))[:n]
    if acf[0] == 0:
        return 1.0
    acf /= acf[0]

    phi = np.clip(acf[1], 0.0, 0.999)
    tau_ar1 = (1.0 + phi) / (1.0 - phi)

    max_lag = n - 1 if max_lag is None else min(max_lag, n - 1)
    positive = acf[1:max_lag + 1] > 0
    first_negative = np.where(~positive)[0]
    cutoff = first_negative[0] + 1 if first_negative.size else max_lag + 1
    tau_ips = 1.0 + 2.0 * np.sum(acf[1:cutoff])

    return max(float(tau_ips), float(tau_ar1), 1.0)


def _window_se(x):
    """Standard error of x's mean, corrected for autocorrelation.

    n_eff = n / tau_int independent-equivalent samples, with tau_int the
    integrated autocorrelation time from _window_iat.
    """
    if len(x) < 2:
        return 0.0
    n_eff = max(len(x) / _window_iat(x), 1.0)
    return x.std(ddof=1) / np.sqrt(n_eff)


def estimate_rel_thresh(values, z=2.0):
    """Suggest a rel_thresh for convergence_check from the trace's own noise.

    Estimates the autocorrelation-corrected standard error of the early/late
    window means (see _window_se) and returns z * combined_SE / |mean_early|:
    the relative change that's actually resolvable above the trace's noise,
    at about z sigma confidence. Pass rel_thresh='auto' to convergence_check
    to apply this automatically.
    """
    early, late = _tail_windows(values)
    se = np.hypot(_window_se(early), _window_se(late))
    mean_early = early.mean()
    return float(z * se / abs(mean_early)) if mean_early != 0 else np.inf


def convergence_check(values, rel_thresh=0.02):
    """Compare the last 10% of `values` against the 10% before it.

    Flags the run as not converged if the two window means differ by more
    than rel_thresh, relative to the earlier mean. Uses window means rather
    than a standard z-test because reweighting iterations are strongly
    autocorrelated, which makes std(ddof=1)/sqrt(n) understate the noise.
    Pass rel_thresh='auto' to set it from the trace's own noise instead
    (see estimate_rel_thresh); the fixed default of 0.02 is just a rule of
    thumb.
    """
    early, late = _tail_windows(values)
    if rel_thresh == 'auto':
        rel_thresh = estimate_rel_thresh(values)

    mean_early, mean_late = early.mean(), late.mean()
    rel_change = (abs(mean_late - mean_early) / abs(mean_early)
                 if mean_early != 0 else np.inf)

    return {
        'converged': bool(rel_change < rel_thresh),
        'mean_early': float(mean_early),
        'mean_late': float(mean_late),
        'rel_change': float(rel_change),
        'rel_thresh': float(rel_thresh) if np.isfinite(rel_thresh) else rel_thresh,
        'n_early': len(early),
        'n_late': len(late),
    }


def rate_convergence_check(h5_path, quantity='mfpt', lag_time=1.0, time_per_lag=1.0,
                           rel_thresh=0.02):
    """convergence_check on a rate run's saved flux/rate/MFPT trace."""
    _, flux = ru.read_flux_history(h5_path)
    if quantity == 'flux':
        values = flux
    elif quantity == 'rate':
        values = ru.flux_to_rate(flux, lag_time) / float(time_per_lag)
    else:
        values = ru.flux_to_mfpt(flux, lag_time) * float(time_per_lag)
    return convergence_check(values, rel_thresh=rel_thresh)


def equilibrium_convergence_check(h5_path, feat=None, coord_column=0,
                                  indices_A=None, indices_B=None, rel_thresh=0.02):
    """convergence_check on an equilibrium run.

    Default: weighted mean and variance of feat[:, coord_column] at every
    saved iteration, each checked independently ('converged' requires both).
    Pass indices_A/indices_B to instead check K_eq = sum(w[B]) / sum(w[A]).
    """
    weights, _ = _read_weights_history(h5_path)

    if indices_A is not None and indices_B is not None:
        idx_a, idx_b = np.asarray(indices_A), np.asarray(indices_B)
        keq = np.array([w[idx_b].sum() / w[idx_a].sum() for w in weights])
        return convergence_check(keq, rel_thresh=rel_thresh)

    if isinstance(feat, str):
        feat = np.load(feat)
    coord = np.asarray(feat)[:, coord_column]
    mean_trace = np.array([np.average(coord, weights=w) for w in weights])
    var_trace = np.array([np.average((coord - m) ** 2, weights=w)
                          for w, m in zip(weights, mean_trace)])

    mean_result = convergence_check(mean_trace, rel_thresh=rel_thresh)
    var_result = convergence_check(var_trace, rel_thresh=rel_thresh)
    return {
        'converged': mean_result['converged'] and var_result['converged'],
        'mean': mean_result,
        'variance': var_result,
    }


# ---------------------------------------------------------------------------
# plotting
# ---------------------------------------------------------------------------
def plot_bootstrap_equilibrium(out_dir, feat, coord_column=0, n_bins=30,
                               coord_range=None, band='ci', ax=None,
                               xlabel='Coordinate', ylabel='Weight fraction',
                               color='#1f4e79', label='Bootstrap mean'):
    """Plot mean +/- band weight fraction along one coordinate from a bootstrap run.

    band: 'ci' (95% bootstrap CI, default) or 'std' (+/- 1 std). Recomputes
    the histogram via bootstrap_equilibrium_histogram, so any coord_column /
    n_bins / coord_range works, even ones the original run didn't use.
    Returns (ax, result).
    """
    import matplotlib.pyplot as plt

    result = bootstrap_equilibrium_histogram(out_dir, feat, coord_column=coord_column,
                                             n_bins=n_bins, coord_range=coord_range)

    if band == 'ci':
        lo, hi, band_label = result['ci_lo'], result['ci_hi'], '95% CI'
    elif band == 'std':
        lo, hi, band_label = result['mean'] - result['std'], result['mean'] + result['std'], '+/- 1 std'
    else:
        raise ValueError("band must be 'ci' or 'std'")

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.5))

    ax.fill_between(result['bin_centers'], lo, hi, color=color, alpha=0.25, label=band_label)
    ax.plot(result['bin_centers'], result['mean'], '-', color=color, linewidth=1.8, label=label)
    ax.set_xlabel(xlabel, fontsize=13, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=13, fontweight='bold')
    ax.legend(loc='best')
    return ax, result
