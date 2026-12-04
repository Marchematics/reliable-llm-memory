"""Paired excess-loss fitting and prediction for retained positions and precision."""
import math
import numpy as np
from scipy.optimize import least_squares

def excess_prediction(x, params):
    n, m, bits, length = x.T
    C, alpha_m, gamma_n = params[:3]
    coverage = C * n**(-gamma_n) * (m**(-alpha_m) - length**(-alpha_m))
    if len(params) == 3:
        return coverage
    Q, alpha_b, delta_n = params[3:6]
    distortion = Q * n**(-delta_n) * np.exp2(-2 * alpha_b * bits)
    return coverage + distortion * ((m / length)**params[6] if len(params) == 7 else 1)

def excess_fit(x, y, precision=True, interaction=False):
    # A common prespecified box and deterministic starts for all families and folds.
    # Positive loss amplitudes and decay in positions/precision; model-size slopes may change sign.
    lower = [0., .001, -2., 0., .001, -2., -1.]
    upper = [np.inf, 2., 2., np.inf, 4., 2., 1.]
    size = (7 if interaction else 6) if precision else 3
    # A length fold can retain a single checkpoint. Freeze its unidentified slopes
    # to zero instead of letting the optimizer assign arbitrary size dependence.
    free = [i for i in range(size) if i not in (2, 5) or np.ptp(x[:, 0]) > 0]

    def expand(par):
        all_params = np.zeros(size)
        all_params[free] = par
        return all_params

    fits = [least_squares(lambda par: excess_prediction(x, expand(par)) - y,
                          [start[i] for i in free], bounds=([lower[i] for i in free],
                                                          [upper[i] for i in free]),
                          x_scale="jac", max_nfev=5000, ftol=1e-11, xtol=1e-11, gtol=1e-11)
            for start in ([1., .2, 0., 10., 1.4, 0., 0.],
                          [1., .5, .25, 1., .5, .25, 0.])[:(2 if precision else 1)]]
    return expand(min((f for f in fits if f.success), key=lambda f: f.cost).x)

def loss_score(y, pred):
    sse = float(np.sum((y - pred)**2))
    sst = float(np.sum((y - y.mean())**2))
    return {"rmse": math.sqrt(sse/len(y)), "r2": 1-sse/sst if sst > 0 else None}
