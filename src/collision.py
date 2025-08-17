import numpy as np
from scipy.fft import fft2, ifft2

def _sincc(x):
    # Add a small epsilon to avoid division by zero
    eps = np.finfo(float).eps
    return np.sin(x + eps) / (x + eps)

def _alpha2(s, R, L):
    return 2 * R * _sincc(np.pi / L * R * s)

def boltzmann_collision_operator(f, g, N, R, L, Ntheta, b_gamma):
    """
    Carleman spectral method for the 2D Maxwell molecule Boltzmann collision operator.
    """
    l1, l2 = np.meshgrid(
        np.concatenate([np.arange(0, N/2), np.arange(-N/2, 0)]),
        np.concatenate([np.arange(0, N/2), np.arange(-N/2, 0)]),
        indexing='ij'
    )

    f = f.reshape(N, N)
    g = g.reshape(N, N)
    FTf = fft2(f)
    FTg = fft2(g)

    QG = np.zeros((N, N), dtype=complex)
    bb = np.zeros((N, N), dtype=complex)

    wtheta = np.pi / Ntheta
    thetas = np.arange(wtheta / 2, np.pi, wtheta)

    for theta in thetas:
        sig1, sig2 = np.cos(theta), np.sin(theta)
        
        # Note: In Python, element-wise operations are the default
        aa1 = _alpha2(l1 * sig1 + l2 * sig2, R, L)
        l_perp_sq = l1**2 + l2**2 - (l1 * sig1 + l2 * sig2)**2
        # Handle potential floating point inaccuracies leading to small negative numbers
        l_perp_sq[l_perp_sq < 0] = 0
        aa2 = _alpha2(np.sqrt(l_perp_sq), R, L)
        
        QG += 2 * wtheta * ifft2(aa1 * FTf) * ifft2(aa2 * FTg)
        bb += 2 * wtheta * aa1 * aa2

    QL = f * ifft2(bb * FTg)
    
    Q = np.real(QG - QL) * b_gamma
    return Q.flatten()