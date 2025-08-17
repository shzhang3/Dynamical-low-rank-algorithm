import argparse
import time

import numpy as np
from src.initial_conditions import setup_initial_conditions
from src.solvers import solve_full, solve_dlr
from src.visualization import compute_macroscopic, plot_and_save_results

def main(args):
    """
    Main function to run the Boltzmann solver simulation.
    """
    # --- 1. Setup Simulation Parameters ---
    params = {
        'Nx': 100, 'xmin': 0.0, 'xmax': 1.0,
        'Nv': 32, 'Sv': 3.3,
        'Ntheta': 4, 'b_gamma': 1 / (2 * np.pi),
        'r': args.rank,
        'tmax': args.tmax,
        'dt': 1e-4,
        'eps0': 1e-0,
        'lambda': 1.1,
        'problem_type': args.problem
    }
    params['dx'] = (params['xmax'] - params['xmin']) / params['Nx']
    params['L'] = (3 * np.sqrt(2) + 1) / 2 * params['Sv']
    params['R'] = 2 * params['Sv']
    params['dv'] = 2 * params['L'] / params['Nv']
    
    # --- 2. Initial Conditions ---
    f0, x, vx, vy, bc = setup_initial_conditions(params)
    
    results = {}
    
    # --- 3. Run Solvers ---
    methods_to_run = {
        'Full': solve_full,
        'DLR': solve_dlr
    }
    
    for method_name, solver_func in methods_to_run.items():
        if method_name.lower() in args.methods:
            start_time = time.time()
            f_final = solver_func(f0.copy(), bc, params)
            end_time = time.time()
            
            print(f"Method '{method_name}' completed in {end_time - start_time:.2f} seconds.")
            
            rho, u, T = compute_macroscopic(f_final, vx, vy, params['dv'])
            results[method_name] = {'rho': rho, 'u': u, 'T': T}

    # --- 4. Plot and Save Results ---
    if results:
        plot_and_save_results(results, x, 'simulation_results')
    else:
        print("No methods were run. Check the --methods argument.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="A simplified DLR solver for the Boltzmann equation.")
    
    parser.add_argument('--methods', nargs='+', default=['full', 'dlr'],
                        help="Which methods to run. Choices: 'full', 'dlr'.")
    parser.add_argument('--problem', type=str, default='sin',
                        help="The initial condition problem type. Choices: 'sin', 'shock'.")
    parser.add_argument('--tmax', type=float, default=0.001,
                        help="Maximum simulation time.")
    parser.add_argument('--rank', type=int, default=10,
                        help="Rank for the DLR method.")
                        
    args = parser.parse_args()
    main(args)