"""Characteristic roots of a learned linear forecaster."""
import numpy as np


def characteristic_roots(W):
    """Roots of the one-step-ahead rule the model learned.

    Column 0 of W predicts the next value from the last L values:
        next - m = sum_i w_i * (x_i - m),   m = average of the L inputs
    Moving the average back in gives plain weights a_i = w_i + (1 - sum(w)) / L, so
        next = a_0*x_0 + a_1*x_1 + ... + a_{L-1}*x_{L-1}
    Trying next = r^t gives the polynomial
        r^L - a_{L-1} r^{L-1} - ... - a_1 r - a_0 = 0,
    whose L solutions r are the characteristic roots.
    The a_i always sum to 1, so r = 1 is always a root (a constant level)."""
    w = np.asarray(W)[:, 0]
    a = w + (1 - w.sum()) / len(w)
    return np.roots(np.concatenate([[1.0], -a[::-1]]))


def spectrum(W, periods):
    """The roots seen as frequencies. The learned one-step rule is
        next = sum_k a_k * (value k steps back).
    Its spectrum 1 / |1 - sum_k a_k e^{-i w k}|^2 becomes large at a frequency w when a root
    lies close to the unit circle at that angle, so every persistent cycle the model has
    learned shows up as a peak at its period 2*pi/w (in hours). Peaks at periods that are not
    really in the data come from spurious roots."""
    w = np.asarray(W)[:, 0]
    a = w + (1 - w.sum()) / len(w)                 # mean folded back in, as above
    lags = np.arange(len(a), 0, -1)                # a[i] multiplies the value L-i steps back
    om = 2 * np.pi / np.asarray(periods)
    A = (a[None, :] * np.exp(-1j * om[:, None] * lags[None, :])).sum(1)
    return 1 / np.abs(1 - A) ** 2
