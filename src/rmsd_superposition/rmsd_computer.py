import numpy as np


class RMSDComputer:
    def __init__(self, A, B, verbose: bool = False):
        """
        Parameters
        ----------
        A : array-like, shape (3, N)
            Reference coordinates (target). B will be rotated onto A.
        B : array-like, shape (3, N)
            Mobile coordinates (to be rotated).
        verbose : bool, optional
            If True, print debugging information during computation.
        """
        self._A: np.ndarray = np.array(A, dtype=float)
        self._B: np.ndarray = np.array(B, dtype=float)

        self.verbose = verbose
        self._N: int | None = None
        self._validate_shapes()

    # ---------------------------------------------------------
    # Shape handling
    # ---------------------------------------------------------
    def _validate_shapes(self):
        """
        Validate that A and B are 3×N and have identical shapes.
        """
        if self._A.shape[0] != 3:
            raise ValueError(
                f"A has an invalid number of rows. Expected 3 (X, Y, Z), "
                f"but got {self._A.shape}."
            )

        if self._B.shape[0] != 3:
            raise ValueError(
                f"B has an invalid number of rows. Expected 3 (X, Y, Z), "
                f"but got {self._B.shape}."
            )

        if self._A.shape != self._B.shape:
            raise ValueError(
                "Array shape mismatch: Both have 3 rows, but their full shapes differ: "
                f"{self._A.shape} vs {self._B.shape}."
            )

        self._N = self._A.shape[1]

    @property
    def N(self) -> int:
        return self._N

    # ---------------------------------------------------------
    # Centering and E0
    # ---------------------------------------------------------
    def _perform_centering(self):
        """
        Compute centers of mass and centered versions of A and B.
        Produces:
            _com_A, _com_B : (3, 1)
            _A_c, _B_c     : (3, N)
        """
        self._com_A = np.mean(self._A, axis=1, keepdims=True)
        self._com_B = np.mean(self._B, axis=1, keepdims=True)
        self._A_c = self._A - self._com_A
        self._B_c = self._B - self._com_B

        if self.verbose:
            mean_Ac = np.mean(self._A_c, axis=1)
            mean_Bc = np.mean(self._B_c, axis=1)
            print(f"[DEBUG] mean of A^c, B^c (should be close to 0): {mean_Ac}, {mean_Bc}")
            print(f"[DEBUG] shapes of A^c, B^c: {self._A_c.shape}, {self._B_c.shape}")

    def _compute_E0(self):
        """
        Compute E0 = sum_i ||x_i^c||^2 + sum_i ||y_i^c||^2.
        In matrix terms: sum of squares of all entries of A_c plus B_c.
        """
        self._E0 = float(np.sum(self._A_c ** 2) + np.sum(self._B_c ** 2))
        if self.verbose:
            print(f"[DEBUG] E0 = {self._E0:.6f}")

    # ---------------------------------------------------------
    # Kabsch core: covariance, SVD, rotation
    # ---------------------------------------------------------
    def _compute_covar_matrix(self):
        """
        Compute the 3×3 covariance matrix C = A^(c) (B^(c))^T.
        """
        self._C = self._A_c @ self._B_c.T
        if self.verbose:
            print(f"[DEBUG] C (covariance matrix):\n{self._C}")

    def _compute_svd(self):
        """
        Compute SVD of C:
            C = U S V^T
        """
        self._U, self._S, self._V_t = np.linalg.svd(self._C)
        if self.verbose:
            print(f"[DEBUG] U:\n{self._U}")
            print(f"[DEBUG] singular values S: {self._S}")
            print(f"[DEBUG] V^T:\n{self._V_t}")

    def _compute_rotation(self):
        """
        Compute the optimal rotation matrix R mapping B_c to A_c.

        R is constructed as U * D * V^T where D fixes reflections
        (ensures det(R) = +1).

        Also stores the reflection sign used in D for the closed-form RMSD.
        """
        R_raw = self._U @ self._V_t
        det_UV_t = np.linalg.det(R_raw)

        # reflection sign s = sign(det(UV^T))
        s = np.sign(det_UV_t)

        self._reflection_sign = float(s)
        D = np.diag([1.0, 1.0, s])

        self._R = self._U @ D @ self._V_t

        if self.verbose:
            print(f"[DEBUG] det(R_raw)  = {det_UV_t:.6f}")
            print(f"[DEBUG] reflection_sign s = {self._reflection_sign:+.1f}")
            print(f"[DEBUG] det(R_corr) = {np.linalg.det(self._R):.6f}")
            print(f"[DEBUG] R (optimal rotation):\n{self._R}")

    @property
    def R(self) -> np.ndarray:
        """
        Optimal 3×3 rotation matrix R that superimposes B onto A (centered).
        """
        if not hasattr(self, "_R"):
            raise AttributeError("Rotation matrix R not available. Call run() first.")
        return self._R

    # ---------------------------------------------------------
    # Rotation / alignment of B and translation
    # ---------------------------------------------------------
    def _rotate_B(self):
        """
        Apply the optimal rotation R to the centered coords of B:
            B_r = R @ B_c.
        Produces _B_r of shape (3, N).
        """
        self._B_r = self._R @ self._B_c
        if self.verbose:
            print(f"[DEBUG] B_r (rotated B_c):\n{self._B_r}")

    def _aligned_B(self):
        """
        Translate the rotated B coordinates into A's original frame:
            B_sp = B_r + COM_A.
        Produces _B_sp of shape (3, N).
        """
        self._B_sp = self._B_r + self._com_A

    @property
    def aligned_B(self) -> np.ndarray:
        """
        Rotated + translated coordinates of B in A's coordinate frame.

        Returns
        -------
        aligned_B : np.ndarray, shape (3, N)
        """
        if (not hasattr(self, "_B_r") or not hasattr(self, "_com_A")):
            raise AttributeError("Aligned coordinates not available. Call run() first.")
        if not hasattr(self, "_B_sp"):
            self._aligned_B()
        return self._B_sp

    @property
    def translation(self) -> np.ndarray:
        """
        Optimal translation vector t such that:
            a_k ≈ R b_k + t.
        Returned as shape (3,) (like a Biopython Atom coordinate vector).
        """
        if (not hasattr(self, "_R")
                or not hasattr(self, "_com_A")
                or not hasattr(self, "_com_B")):
            raise AttributeError("Translation not computed yet. Call run() first.")
        if not hasattr(self, "_t"):
            t = self._com_A - self._R @ self._com_B  # (3,1)
            self._t = t.flatten()                     # (3,)
        return self._t

    # ---------------------------------------------------------
    # RMSD: coordinate-based
    # ---------------------------------------------------------
    def _calc_rmsd_val_coordinate_based(self):
        """
        Coordinate-based RMSD:
        sqrt( (1/N) * sum_i || A_c[:,i] - B_r[:,i] ||^2 ).
        """
        diff_matrix = self._A_c - self._B_r          # shape (3, N)
        sq_eu_norms = np.linalg.norm(diff_matrix, axis=0) ** 2  # length N
        self._rmsd_val_coordinate_based = float(np.sqrt(np.mean(sq_eu_norms)))
        if self.verbose:
            print(f"[DEBUG] RMSD (coordinate-based): {self._rmsd_val_coordinate_based:.6f}")

    @property
    def rmsd_val_coordinate_based(self) -> float:
        """
        RMSD value between A and optimally superimposed B, computed
        directly in coordinate space using the aligned centered coordinates.
        """
        if not hasattr(self, "_rmsd_val_coordinate_based"):
            raise AttributeError(
                "Coordinate-based RMSD has not been calculated yet. Call run() first."
            )
        return self._rmsd_val_coordinate_based

    # ---------------------------------------------------------
    # RMSD: closed-form SVD
    # ---------------------------------------------------------
    def _calc_rmsd_val_svd_closed_form(self):
        """
        Closed-form RMSD based on singular values and E0:

            E_min = E0 - 2 (s1 + s2 + s * s3)
            RMSD  = sqrt(E_min / N)

        where s1,s2,s3 are the singular values of C and
        s = reflection_sign = sign(det(U V^T)).
        """
        s1, s2, s3 = self._S
        s = self._reflection_sign

        E_min = self._E0 - 2.0 * (s1 + s2 + s * s3)
        self._rmsd_val_svd_closed_form = float(np.sqrt(E_min / self._N))

        if self.verbose:
            print(f"[DEBUG] E_min (closed-form) = {E_min:.6f}")
            print(f"[DEBUG] RMSD (SVD closed-form): {self._rmsd_val_svd_closed_form:.6f}")

    @property
    def rmsd_val_svd_closed_form(self) -> float:
        """
        RMSD value computed via the closed-form SVD expression.
        """
        if not hasattr(self, "_rmsd_val_svd_closed_form"):
            raise AttributeError(
                "Closed-form RMSD has not been calculated yet. Call run() first."
            )
        return self._rmsd_val_svd_closed_form

    # ---------------------------------------------------------
    # Main pipeline
    # ---------------------------------------------------------
    def run(self):
        """
        Execute the full Kabsch + RMSD pipeline:

        1. Center A and B to their centers of mass.
        2. Compute E0 (constant term for closed-form RMSD).
        3. Compute covariance matrix C = A_c @ B_c^T.
        4. Perform SVD of C.
        5. Construct optimal rotation matrix R (correcting reflections).
        6. Rotate B_c with R to obtain B_r.
        7. Translate B_r to A's frame to get aligned_B.
        8. Compute coordinate-based RMSD between A_c and B_r.
        9. Compute closed-form RMSD using E0 and the singular values.
        """
        self._perform_centering()
        self._compute_E0()
        self._compute_covar_matrix()
        self._compute_svd()
        self._compute_rotation()
        self._rotate_B()
        self._aligned_B()
        self._calc_rmsd_val_coordinate_based()
        self._calc_rmsd_val_svd_closed_form()
