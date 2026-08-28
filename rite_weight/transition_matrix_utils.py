import numpy as np
from scipy import sparse


def get_Tmatrix(weights, trans_from_to):
    """Row-normalised transition matrix from weighted transition pairs.

    Each pair deposits its weight into cell (start state, end state); the row
    sums are the total outgoing flux, so dividing by them gives conditional
    hop probabilities. A state that receives but never emits leaves a zero
    row, hence a NaN row here -- see get_steady_state_checked.
    """
    n_cluster = np.max(trans_from_to) + 1
    flux_matrix = sparse.coo_matrix(
        (weights, (trans_from_to[:, 0], trans_from_to[:, 1])),
        shape=(n_cluster, n_cluster)).toarray()

    fluxes_out = flux_matrix.sum(axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        transitionMatrix = flux_matrix / fluxes_out[:, None]

    return transitionMatrix


def get_steady_state(Tmatrix_solve, max_iters_matrix_power=100):
    # Dominant left eigenvector of Tmatrix_solve.
    eigenvalues, eigenvectors = np.linalg.eig(np.transpose(Tmatrix_solve))
    pSS = np.real(eigenvectors[:, np.argmax(np.real(eigenvalues))])
    pSS = pSS.squeeze()
    assert not np.isclose(np.sum(pSS), 0), "EigenValue solver probability distribution sums to 0!"
    pSS = pSS / np.sum(pSS)
    
    #Solving with matrix power
    if sum(pSS < 0) > 0 and max_iters_matrix_power > 0:
        # Same power sequence as before (T^1, T^3, T^6, ... triangular),
        # via vector-matrix products (O(n^2)) instead of full matrix
        # powers (O(n^3)).
        pSS_new = pSS
        applications = 1
        for N in range(max_iters_matrix_power):
            for _ in range(applications):
                pSS_new = pSS_new @ Tmatrix_solve
            num_negative_elements = sum(pSS_new < 0)
            if num_negative_elements == 0:
                break
            applications += 1
        pSS = pSS_new
    
    algebraic_pSS = pSS
    return algebraic_pSS
    

# ---------------------------------------------------------------------------
# Rate extension
# ---------------------------------------------------------------------------

def is_valid_tmatrix(Tmatrix):
    """True if the transition matrix has no NaN/Inf.

    A cluster that receives transitions but emits none gives a zero row in the
    flux matrix, hence a NaN row after normalisation, on which np.linalg.eig
    raises. Callers use this to resample instead of crashing.
    """
    return bool(np.all(np.isfinite(Tmatrix)))


def get_steady_state_checked(Tmatrix_solve, max_iters_matrix_power=100):
    """get_steady_state, but returns None instead of raising on a bad matrix."""
    if not is_valid_tmatrix(Tmatrix_solve):
        return None
    try:
        pSS = get_steady_state(Tmatrix_solve, max_iters_matrix_power)
    except (AssertionError, np.linalg.LinAlgError):
        return None
    return pSS if pSS is not None and np.all(np.isfinite(pSS)) else None
