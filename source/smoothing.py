"""Heat-kernel smoothing of discontinuous inputs and differentiable interpolation.

For a smoothing scale tau > 0 the input S is convolved with the heat kernel
K_tau(t) = exp(-t^2 / (4 tau)) / sqrt(4 pi tau) (Eq. (3) of the manuscript).
The kernel is truncated to 2K+1 grid points and renormalised to sum to one.
"""

import math

import torch


def compute_K(tau, dt, c=3):
    """Kernel half-width K = ceil(c * sqrt(2 tau) / dt), at least one grid point."""
    sigma = math.sqrt(2 * tau)
    K = int(math.ceil(c * sigma / dt))
    return max(K, 1)


def gaussian_kernel(dt, tau, K, device, dtype=torch.float32):
    """Discrete, normalised heat kernel on the grid {-K dt, ..., K dt}."""
    k = torch.arange(-K, K + 1, device=device, dtype=dtype)
    x = k * dt
    g = torch.exp(-x**2 / (4 * tau)) / math.sqrt(4 * math.pi * tau)
    g = g / g.sum()
    return g.view(1, 1, -1)


def heat_diffusion_convolve(S, dt, tau, K):
    """Return S_tau = K_tau * S on the same grid (zero padding outside the window)."""
    if S.dim() == 1:
        S = S.view(1, 1, -1)
    kernel = gaussian_kernel(dt, tau, K, device=S.device, dtype=S.dtype)
    u = torch.nn.functional.conv1d(S, kernel, padding=K)
    return u.view(-1)


class TorchInterp1d:
    """Piecewise-linear interpolation of a sampled signal, usable inside torch graphs."""

    def __init__(self, t_pts, u_pts):
        self.t_pts = t_pts
        self.u_pts = u_pts
        self.slopes = (u_pts[1:] - u_pts[:-1]) / (t_pts[1:] - t_pts[:-1])

    def __call__(self, t):
        idx = torch.searchsorted(self.t_pts, t) - 1
        idx = idx.clamp(0, len(self.slopes) - 1)
        return self.u_pts[idx] + self.slopes[idx] * (t - self.t_pts[idx])
