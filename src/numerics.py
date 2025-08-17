# In src/numerics.py

import numpy as np

def minmod(a, b):
    """Minmod function for two slopes."""
    return (np.sign(a) + np.sign(b)) / 2 * np.minimum(np.abs(a), np.abs(b))

def muscl(u_j, bc_type, dx, theta=1.1):
    """
    MUSCL reconstruction. This version now pads the output arrays
    to match the original MATLAB implementation for easier flux calculation.
    """
    N, num_vars = u_j.shape
    u_j_extended = np.zeros((N + 2, num_vars))

    # Apply boundary conditions
    if bc_type == 'Periodic':
        u_j_extended[0, :] = u_j[-1, :]
        u_j_extended[1:-1, :] = u_j
        u_j_extended[-1, :] = u_j[0, :]
    else: # Default to Neumann
        u_j_extended[0, :] = u_j[0, :]
        u_j_extended[1:-1, :] = u_j
        u_j_extended[-1, :] = u_j[-1, :]

    # Calculate backward and forward slopes on the original grid size
    backward_slope = (u_j_extended[1:N+1, :] - u_j_extended[0:N, :]) / dx
    forward_slope = (u_j_extended[2:N+2, :] - u_j_extended[1:N+1, :]) / dx

    slopes = minmod(theta * backward_slope, theta * forward_slope)

    # Reconstruct u_half_minus and u_half_plus using the slopes
    u_half_minus_unpadded = u_j + slopes * dx / 2
    u_half_plus_unpadded = u_j - slopes * dx / 2

    # Pad the outputs to handle boundary conditions in the flux calculation easily
    u_half_minus = np.zeros((N + 2, num_vars))
    u_half_plus = np.zeros((N + 2, num_vars))

    if bc_type == 'Periodic':
        u_half_minus[0, :] = u_half_minus_unpadded[-1, :]
        u_half_minus[1:-1, :] = u_half_minus_unpadded
        u_half_minus[-1, :] = u_half_minus_unpadded[0, :]

        u_half_plus[0, :] = u_half_plus_unpadded[-1, :]
        u_half_plus[1:-1, :] = u_half_plus_unpadded
        u_half_plus[-1, :] = u_half_plus_unpadded[0, :]
    else: # Neumann
        u_half_minus[0, :] = u_half_minus_unpadded[0, :]
        u_half_minus[1:-1, :] = u_half_minus_unpadded
        u_half_minus[-1, :] = u_half_minus_unpadded[-1, :]

        u_half_plus[0, :] = u_half_plus_unpadded[0, :]
        u_half_plus[1:-1, :] = u_half_plus_unpadded
        u_half_plus[-1, :] = u_half_plus_unpadded[-1, :]

    return u_half_minus, u_half_plus

def diffx_muscl(u, dx, bc_type):
    """
    Computes numerical fluxes using MUSCL reconstruction.
    This is a direct translation of the MATLAB slicing logic.
    """
    u_half_minus, u_half_plus = muscl(u, bc_type, dx)

    F1 = (u_half_minus[1:-1, :] - u_half_minus[0:-2, :]) / dx
    F2 = (u_half_plus[2:, :] - u_half_plus[1:-1, :]) / dx
    
    return F1, F2

def diffx_simplified(f, dx, bc_type):
    """
    Computes backward (F1) and forward (F2) differences using a
    first-order upwind scheme with periodic boundary conditions.
    """
    # Create a padded array with periodic ghost cells
    full = np.vstack([f[-1, :], f, f[0, :]])
    
    # Backward difference: (f_i - f_{i-1}) / dx
    F1 = (full[1:-1, :] - full[0:-2, :]) / dx
    
    # Forward difference: (f_{i+1} - f_i) / dx
    F2 = (full[2:, :] - full[1:-1, :]) / dx
    
    return F1, F2

def qrdx(K, dx):
    """Orthogonalizes matrix K w.r.t. spatial discretization dx."""
    X, S = np.linalg.qr(K, mode='reduced')
    X = X * (1 / np.sqrt(dx))
    S = S * np.sqrt(dx)
    return X, S

def qrdv(L_transpose, dv):
    """Orthogonalizes matrix L^T w.r.t. velocity discretization dv."""
    V, S_transpose = np.linalg.qr(L_transpose, mode='reduced')
    V = V / dv
    S = S_transpose.T * dv
    return V, S