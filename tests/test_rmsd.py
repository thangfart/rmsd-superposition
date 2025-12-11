from rmsd_calc import RMSDComputer
import numpy as np
import pytest as pt

def test_shape_mismatch_raise_valueerror():
    """
    Tests the condition: if self.A.shape != self.B.shape: raise ValueError(...)
    
    We provide two arrays that both have 3 rows, but different numbers of columns (points).
    """
    
    # Array A: (3 rows/XYZ, 2 columns/points)
    A = np.array([
        [1.0, 2.0],  # X coordinates for 2 points
        [3.0, 4.0],  # Y coordinates for 2 points
        [5.0, 6.0]   # Z coordinates for 2 points
    ])
    
    # Array B: (3 rows/XYZ, 3 columns/points) - this has a different shape length
    B = np.array([
        [1.0, 2.0, 3.0], # X coordinates for 3 points
        [4.0, 5.0, 6.0], # Y coordinates for 3 points
        [7.0, 8.0, 9.0]  # Z coordinates for 3 points
    ])


    # We use pytest.raises to assert that the code block raises the expected error
    with pt.raises(ValueError, match="Array shape mismatch"):
        # The constructor calls the internal validation method
        RMSDComputer(A, B)