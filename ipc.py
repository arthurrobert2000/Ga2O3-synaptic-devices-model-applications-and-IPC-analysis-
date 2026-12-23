import numpy as np
from scipy.special import eval_legendre
from itertools import combinations

def combinatorics(delay, degree, max_gap):

    def is_valid(counts):
        nonzero_indices = [i for i, x in enumerate(counts) if x != 0]
        if len(nonzero_indices) < 2:
            return True
        return nonzero_indices[-1] - nonzero_indices[0] <= max_gap     # discard combinations with cross-terms further than max_gap apart that produce capacities below threshold  

    result = []
    for dividers in combinations(range(degree + delay - 1), delay - 1):
        bars = (-1,) + dividers + (degree + delay - 1,)
        counts = tuple(bars[i+1] - bars[i] - 1 for i in range(delay))
        if is_valid(counts):
            result.append(counts)
    return result

def degree_specific_ipc(input, output, delay, degree, epsilon):
    vn  = output.shape[0]      # output shape is (vn, T) where vn is the virtual nodes count

    input = 1 - 2 * input      # change of basis to make Legendre polynomials orthogonal
    n = len(input)

    input_delayed = np.array([input[delay - 1 - i : n - i] for i in range(delay)])  
    output = output[:, delay - 1:]    
    
    assert input_delayed.shape[1] == output.shape[1]
    T = output.shape[1]   

    XX = np.empty((len(output), len(output)))
    for i, x in enumerate(output) :
        for j, xx in enumerate(output) :
            XX[i, j] = np.mean(x * xx)
    XX_inv = np.linalg.pinv(XX)

    comb_exp = combinatorics(delay, degree)
    capacities = []
    exps = []

    for comb in comb_exp :
        z = 1
        for _ in range(delay) :
            z *= eval_legendre(comb[_], input_delayed[_])
        Xz = np.array([np.mean(z * out_i) for out_i in output])
        capacity = Xz @ XX_inv @ Xz
        if capacity/np.mean(z * z) > epsilon :
            capacities.append(capacity/np.mean(z * z))
            exps.append(comb)
    
    return exps, capacities
