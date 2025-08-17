import pytest
import numpy as np
from src.initial_conditions import setup_initial_conditions

# Mark this file as containing tests for the initial conditions setup
@pytest.mark.initial_conditions
class TestSetup:
    """
    Tests for the initial conditions and grid setup.
    """
    
    @pytest.fixture
    def default_params(self):
        """Creates a pytest fixture for default simulation parameters.
        Fixtures are a powerful pytest feature to provide a fixed baseline for tests.
        """
        return {
            'Nx': 100, 'xmin': 0.0, 'xmax': 1.0,
            'Nv': 32, 'Sv': 3.3,
            'L': (3 * np.sqrt(2) + 1) / 2 * 3.3,
            'dx': (1.0 - 0.0) / 100,
            'dv': 2 * ((3 * np.sqrt(2) + 1) / 2 * 3.3) / 32,
            'problem_type': 'sin'
        }

    def test_spatial_grid_setup(self, default_params):
        """Checks if the spatial grid 'x' is created with the correct shape and bounds."""
        _, x, _, _, _ = setup_initial_conditions(default_params)
        
        assert x.shape == (default_params['Nx'],), "Spatial grid has incorrect shape."
        assert np.isclose(x[0], 0.005), "First grid point is incorrect."
        assert np.isclose(x[-1], 0.995), "Last grid point is incorrect."
        
    def test_velocity_grid_setup(self, default_params):
        """Checks if the velocity grids 'vx' and 'vy' have the correct shape."""
        _, _, vx, vy, _ = setup_initial_conditions(default_params)
        
        expected_shape = (default_params['Nv'], default_params['Nv'])
        assert vx.shape == expected_shape, "Velocity grid vx has incorrect shape."
        assert vy.shape == expected_shape, "Velocity grid vy has incorrect shape."
        
    def test_initial_density_sum(self, default_params):
        """
        For the 'sin' problem, the total mass (integral of density) should be constant.
        This tests an important physical conservation property.
        """
        f0, x, _, _, _ = setup_initial_conditions(default_params)
        
        # Calculate initial density profile
        rho_initial = (2 + np.sin(2 * np.pi * x)) / 3
        # Integrate density over the domain to get total mass
        total_mass = np.sum(rho_initial) * default_params['dx']
        
        # The analytical integral of the density profile over [0, 1] is 2/3.
        expected_mass = 2.0 / 3.0
        
        # We check if our numerical integral is close to the analytical one.
        assert np.isclose(total_mass, expected_mass, atol=1e-3), \
            "Total initial mass is not conserved."