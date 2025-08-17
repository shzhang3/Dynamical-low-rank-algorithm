import matplotlib.pyplot as plt
import numpy as np
import os

def compute_macroscopic(f, vx, vy, dv):
    """Computes density, velocity, and temperature."""
    rho = np.sum(f, axis=(1, 2)) * dv**2
    
    # Avoid division by zero for vacuum regions
    rho_safe = np.where(rho == 0, 1, rho)

    u1 = np.sum(f * vx, axis=(1, 2)) * dv**2 / rho_safe
    u2 = np.sum(f * vy, axis=(1, 2)) * dv**2 / rho_safe
    
    T = (np.sum(f * (vx**2 + vy**2), axis=(1, 2)) * dv**2 / (2*rho_safe) - 
         (u1**2 + u2**2) / 2)
         
    return rho, u1, T

def plot_and_save_results(results, x, output_dir):
    """
    Plots rho, u, and T for all methods and saves the figures.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Define plot styles
    styles = {
        'Full': {'color': 'k', 'linestyle': '-', 'marker': 'None'},
        'DLR': {'color': 'r', 'linestyle': 'None', 'marker': 'o'}
    }

    # Plot Rho
    plt.figure(figsize=(8, 6))
    for method, data in results.items():
        plt.plot(x, data['rho'], label=method, **styles.get(method, {}))
    plt.title('Density (ρ)')
    plt.xlabel('x')
    plt.ylabel('ρ(x)')
    plt.grid(True)
    plt.legend()
    plt.savefig(os.path.join(output_dir, 'rho_comparison.png'))
    plt.close()
    
    # Plot Velocity
    plt.figure(figsize=(8, 6))
    for method, data in results.items():
        plt.plot(x, data['u'], label=method, **styles.get(method, {}))
    plt.title('Velocity (u)')
    plt.xlabel('x')
    plt.ylabel('u(x)')
    plt.ylim((0.16,0.22))
    plt.grid(True)
    plt.legend()
    plt.savefig(os.path.join(output_dir, 'u_comparison.png'))
    plt.close()

    # Plot Temperature
    plt.figure(figsize=(8, 6))
    for method, data in results.items():
        plt.plot(x, data['T'], label=method, **styles.get(method, {}))
    plt.title('Temperature (T)')
    plt.xlabel('x')
    plt.ylabel('T(x)')
    plt.grid(True)
    plt.legend()
    plt.savefig(os.path.join(output_dir, 'T_comparison.png'))
    plt.close()

    print(f"Results saved in '{output_dir}' directory.")