# In src/solvers.py

import numpy as np
# Change 1: Use eigh for symmetric matrices instead of eig/inv
from scipy.linalg import svd, eigh
from .numerics import diffx_muscl, qrdx, qrdv
from .collision import boltzmann_collision_operator

def solve_full(f0, bc, params):
    """
    Solves the Boltzmann equation using the Euler splitting method.
    This is a direct translation of the `eulersplit` MATLAB function.
    """
    print("Running Full solver...")
    # Change 2: Use Fortran (column-major) ordering to match MATLAB
    f = f0.reshape(params['Nx'], params['Nv']**2, order='F')
    
    # Pre-calculate velocity vectors
    v = np.arange(-params['L'] + params['dv']/2, params['L'], params['dv'])
    vy, vx = np.meshgrid(v, v, indexing='ij')
    # Change 2: Use Fortran (column-major) ordering to match MATLAB
    v1 = vx.flatten(order='F')
    vv1p = np.maximum(0, v1)
    vv1n = np.minimum(0, v1)
    
    Nt = int(params['tmax'] / params['dt'])
    for n in range(Nt):
        if n % 10 == 0:
            print(f"  Full Step: {n}/{Nt}")
            
        # Advection step (uses MUSCL)
        D1, D2 = diffx_muscl(f, params['dx'], bc)
        f = f - params['dt'] * (D1 * vv1p + D2 * vv1n)
        
        # Collision step
        scaling_factor = params['eps0'] / params['dt'] + params['lambda']
        for j in range(params['Nx']):
            Q_f = boltzmann_collision_operator(
                f[j,:], f[j,:], params['Nv'], params['R'], 
                params['L'], params['Ntheta'], params['b_gamma']
            )
            f[j,:] = f[j,:] + (1 / scaling_factor) * Q_f

    return f.reshape(params['Nx'], params['Nv'], params['Nv'], order='F')

def solve_dlr(f0, bc, params):
    """
    Solves the Boltzmann equation using a direct and faithful translation of the 
    original MATLAB script's DLR algorithm, including the K-S-L advection
    and the DLR-XL collision steps.
    """
    print(f"Running DLR solver with rank r={params['r']}...")
    # Change 2: Use Fortran (column-major) ordering to match MATLAB
    f_flat = f0.reshape(params['Nx'], params['Nv']**2, order='F')
    
    # --- STEP 1: Initial SVD and Normalization ---
    U, s, Vt = svd(f_flat, full_matrices=False)
    V = Vt.T

    U = U[:, :params['r']]
    S = np.diag(s[:params['r']])
    V = V[:, :params['r']]
    
    U = U / np.sqrt(params['dx'])
    V = V / params['dv']
    S = S * np.sqrt(params['dx']) * params['dv']
    
    # Pre-calculate velocity vectors
    v = np.arange(-params['L'] + params['dv']/2, params['L'], params['dv'])
    vy, vx = np.meshgrid(v, v, indexing='ij')
    # Change 2: Use Fortran (column-major) ordering to match MATLAB
    vv1 = vx.flatten(order='F')
    vv1p = np.maximum(0, vv1)
    vv1n = np.minimum(0, vv1)

    Nt = int(params['tmax'] / params['dt'])
    for n in range(Nt):
        if n % 10 == 0:
            print(f"  DLR Step: {n}/{Nt}")

        # --- STEP 2: K-S-L ADVECTION STEP (uses MUSCL throughout) ---
        K = U @ S
        
        # -- K-step --
        A = V.T @ (vv1[:, np.newaxis] * V) * params['dv']**2
        # Change 1: Use eigh for symmetric matrix A
        Lambda_vals, RA = eigh(A)
        Lambda = np.diag(Lambda_vals)
        D1, D2 = diffx_muscl(K, params['dx'], bc)
        C1vp = np.diag((Lambda_vals >= 0).astype(float))
        C1vn = np.diag((Lambda_vals < 0).astype(float))
        # Use RA.T for the inverse, which is guaranteed by eigh
        gradK = (D1 @ RA @ C1vp @ Lambda @ RA.T) + \
                (D2 @ RA @ C1vn @ Lambda @ RA.T)
        K_new = K - params['dt'] * gradK
        U, S = qrdx(K_new, params['dx'])
        
        # -- S-step --
        K = U @ S
        c1vp = V.T @ (vv1p[:, np.newaxis] * V) * params['dv']**2
        c1vn = V.T @ (vv1n[:, np.newaxis] * V) * params['dv']**2
        D1, D2 = diffx_muscl(K, params['dx'], bc)
        k_diff = D1 @ c1vp + D2 @ c1vn
        S = S + params['dt'] * (U.T @ k_diff * params['dx'])

        # -- L-step --
        K = U @ S
        D1, D2 = diffx_muscl(K, params['dx'], bc)
        Lm = S @ V.T
        term1 = (D1 @ V.T) * vv1p
        term2 = (D2 @ V.T) * vv1n
        update = U.T @ (term1 + term2) * params['dx']
        L_new = Lm - params['dt'] * update
        V, S_T = qrdv(L_new.T, params['dv'])
        S = S_T.T

        # --- STEP 3: COLLISION (DLR-XL Method) ---
        K = U @ S
        K_new_coll = K.copy()
        
        QVmn = np.zeros((params['Nv']**2, params['r'], params['r']))
        for m in range(params['r']):
            for k in range(params['r']):
                QVmn[:, m, k] = boltzmann_collision_operator(
                    V[:, m], V[:, k], params['Nv'], params['R'],
                    params['L'], params['Ntheta'], params['b_gamma']
                )

        # Change 3: Fix c2v indexing
        # einsum builds c2v with axes (m,n,i)
        c2v = np.einsum('vij,vk->ijk', QVmn, V, optimize=True) * params['dv']**2
        scaling_factor = params['eps0'] / params['dt'] + params['lambda']

        for i in range(params['r']):
            # Use the 3rd axis for the slice to match MATLAB's c2v(:,:,i)
            KC = K @ c2v[:, :, i]
            K_new_coll[:, i] += np.sum(KC * K, axis=1) / scaling_factor
        
        U_hat, _ = qrdx(np.hstack([U, K_new_coll]), params['dx'])
        r_aug = U_hat.shape[1]
        
        S_aug = np.zeros((r_aug, params['r']))
        S_aug[:params['r'], :] = S
        
        # Change 4: Re-implement c2x and L-update to match MATLAB axis order 1:1
        Upair = np.einsum('im,in->imn', U_hat, U_hat)
        # c2x(m,n,j) = sum_i U_hat(i,m)*U_hat(i,n)*U_hat(i,j) * dx
        c2x = np.einsum('imn,ij->mnj', Upair, U_hat, optimize=True) * params['dx']

        # R1[m,l,j] = sum_k c2x(m,k,j) * S_aug(k,l)
        R1 = np.einsum('mkj,kl->mlj', c2x, S_aug, optimize=True)
        # R2[l,i,j] = sum_m R1(l,m,j) * S_aug(m,i) -> Note: mistake in text, R1 is mlj
        R2 = np.einsum('mlj,mi->lij', R1, S_aug, optimize=True)
        # coeffs[j,i,l] = permute R2(l,i,j)
        coeffs = np.transpose(R2, (2, 1, 0))

        # coll_term_L[j,v] = sum_{i,l} coeffs(j,i,l) * QVmn(v,i,l)
        coll_term_L = np.einsum('jil,vil->jv', coeffs, QVmn, optimize=True)

        L_new = S_aug @ V.T # L_new must be re-initialized here
        L_new += (1 / scaling_factor) * coll_term_L
        
        V_hat, S_hat_T = qrdv(L_new.T, params['dv'])

        # --- STEP 4: Truncation Step ---
        U_pre_trunc, s_final, Vt_final = svd(S_hat_T.T, full_matrices=False)
        
        U = U_hat @ U_pre_trunc
        V = V_hat @ Vt_final.T
        S = np.diag(s_final)
        
        U = U[:, :params['r']]
        V = V[:, :params['r']]
        S = S[:params['r'], :params['r']]

    # Reconstruct the final distribution function
    f_final_flat = U @ S @ V.T
    return f_final_flat.reshape(params['Nx'], params['Nv'], params['Nv'], order='F')