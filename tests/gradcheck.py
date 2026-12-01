"""Central finite differences for any scalar function of a NumPy array."""

import numpy as np


def numerical_grad(f, x, h=1e-6):
    """d f / d x by central differences, perturbing x in place."""
    grad = np.zeros_like(x, dtype=float)
    for idx in np.ndindex(x.shape):
        old = x[idx]
        x[idx] = old + h
        f_plus = f()
        x[idx] = old - h
        f_minus = f()
        x[idx] = old
        grad[idx] = (f_plus - f_minus) / (2 * h)
    return grad


def rel_error(a, b):
    """||a - b|| / (||a|| + ||b||), 0 when both are 0."""
    denom = np.linalg.norm(a) + np.linalg.norm(b)
    return 0.0 if denom == 0 else float(np.linalg.norm(a - b) / denom)


def grads_match(analytic, numeric, rtol=1e-6, atol=1e-8):
    """
    Relative error below rtol, or (for gradients that are exactly zero, e.g. a
    bias feeding BatchNorm) every entry within atol of the numerical value.
    """
    return rel_error(analytic, numeric) < rtol or np.allclose(analytic, numeric, rtol=0, atol=atol)
