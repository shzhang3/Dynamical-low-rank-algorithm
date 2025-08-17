import pytest
import numpy as np
from src.numerics import minmod

# Mark this file as containing tests for the numerics module
@pytest.mark.numerics
class TestMinmod:
    """
    Tests for the minmod function.
    The minmod function is crucial for preventing oscillations in the MUSCL scheme.
    """

    def test_positive_slopes(self):
        """Tests if minmod correctly returns the minimum of two positive numbers."""
        a, b = 2.0, 5.0
        expected = 2.0
        assert minmod(a, b) == expected, "Failed on two positive inputs."

    def test_negative_slopes(self):
        """Tests if minmod correctly returns the maximum of two negative numbers."""
        a, b = -3.0, -1.0
        expected = -1.0
        assert minmod(a, b) == expected, "Failed on two negative inputs."

    def test_opposite_sign_slopes(self):
        """Tests if minmod correctly returns zero for inputs with opposite signs."""
        a, b = 4.0, -4.0
        expected = 0.0
        assert minmod(a, b) == expected, "Failed on inputs with opposite signs."

    def test_array_input(self):
        """Tests if minmod works correctly with NumPy array inputs."""
        a = np.array([1.0, -2.0, 3.0])
        b = np.array([2.0, -1.0, -3.0])
        expected = np.array([1.0, -1.0, 0.0])
        # Use np.testing.assert_allclose for robust float array comparison
        np.testing.assert_allclose(minmod(a, b), expected)