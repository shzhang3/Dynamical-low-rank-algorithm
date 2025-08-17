import numpy as np

def setup_initial_conditions(params):
    """
    Sets up the grid and initial distribution function.
    """
    # Spatial grid
    x = np.linspace(
        params['xmin'] + params['dx']/2,
        params['xmax'] - params['dx']/2,
        params['Nx']
    )

    # Velocity grid
    v = np.arange(-params['L'] + params['dv']/2, params['L'], params['dv'])
    vy, vx = np.meshgrid(v, v, indexing='ij')

    # Initial physical conditions
    if params['problem_type'] == 'sin':
        rho = (2 + np.sin(2 * np.pi * x)) / 3
        T = (3 + np.cos(2 * np.pi * x)) / 4
        u_l = np.array([0.2, 0.0])
        bc = 'Periodic'
    else: # Default to shock problem
        rho = np.full(params['Nx'], 0.125)
        T = np.full(params['Nx'], 0.25)
        rho[x <= 0.5] = 1.0
        T[x <= 0.5] = 1.0
        u_l = np.array([0.0, 0.0])
        bc = 'Neumann'

    # Create initial distribution function f0
    f0 = np.zeros((params['Nx'], params['Nv'], params['Nv']))
    for i in range(params['Nx']):
        exponent = -((vx - u_l[0])**2 + (vy - u_l[1])**2) / (2 * T[i])
        f0[i, :, :] = rho[i] / (2 * np.pi * T[i]) * np.exp(exponent)
        
    return f0, x, vx, vy, bc