import numpy as np


def reweights_calculate(weights_input, trans_from_to, pSSarray,
                        learning_rate=1, smoothing_factor=0.01,
                        no_smooth_states=None):
    """Rescale segment weights so each state's total matches the steady state.

    Each segment in state i is scaled by pSS[i] / (current weight of i),
    fixing state totals while preserving relative weights within each state.
    The optional nudge then pulls segments toward their state's mean by
    `smoothing_factor` -- the only step that redistributes weight within a
    state.

    no_smooth_states
        States exempt from the nudge (e.g. source/sink macrostates that
        should keep their given internal ratios). None nudges every state.
    """
    weights_input = np.asarray(weights_input, dtype=np.float64)
    states = np.asarray(trans_from_to)[:, 0]
    n_states = len(pSSarray)

    # Weight and population currently in each state.
    state_sums = np.bincount(states, weights=weights_input, minlength=n_states)
    state_counts = np.bincount(states, minlength=n_states)

    # Empty states keep a scaling of 0; they hold no segments to rescale.
    with np.errstate(divide='ignore', invalid='ignore'):
        scaling = np.where(state_sums > 0, pSSarray / state_sums, 0.0)
    weights_output = weights_input * scaling[states]

    if smoothing_factor > 0:
        # After rescaling a state holds pSS[i], so its mean is pSS[i]/count.
        with np.errstate(divide='ignore', invalid='ignore'):
            state_means = np.where(state_counts > 0,
                                   pSSarray / np.maximum(state_counts, 1), 0.0)
        nudge = np.full(n_states, smoothing_factor)
        if no_smooth_states is not None:
            nudge[np.asarray(list(no_smooth_states), dtype=np.int64)] = 0.0
        f = nudge[states]
        weights_output = (1.0 - f) * weights_output + f * state_means[states]

    weights_output /= weights_output.sum()

    weights_new = (1.0 - learning_rate) * weights_input \
        + learning_rate * weights_output
    return weights_new / weights_new.sum()
