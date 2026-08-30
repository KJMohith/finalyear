"""Interference estimation and cancellation algorithms for CDMA."""

from __future__ import annotations

import numpy as np


class InterferenceEstimator:
    """Implements MAI detection, MMSE estimation, and iterative cancellation."""

    def __init__(self, codes: np.ndarray, noise_power: float):
        self.codes = codes
        self.noise_power = noise_power
        self.users = codes.shape[0]
        self._mmse_matrix = np.linalg.inv(codes @ codes.T + noise_power * np.eye(self.users)) @ codes

    def estimate_interference_power(self, chip_matrix: np.ndarray, symbol_estimates: np.ndarray) -> float:
        """Estimate average interference power from residual reconstruction error."""
        reconstructed = (symbol_estimates.T @ self.codes)
        residual = chip_matrix - reconstructed
        return float(np.mean(residual**2))

    def mmse_detect(self, chip_matrix: np.ndarray) -> np.ndarray:
        """MMSE symbol estimation.

        Args:
            chip_matrix: shape (bits, chips)

        Returns:
            estimated symbols (users, bits)
        """
        est = (self._mmse_matrix @ chip_matrix.T)
        return est

    def iterative_parallel_interference_cancellation(
        self,
        chip_matrix: np.ndarray,
        iterations: int = 3,
    ) -> np.ndarray:
        """Perform iterative PIC using MMSE initialization."""
        estimates = np.sign(self.mmse_detect(chip_matrix))
        estimates[estimates == 0] = 1

        for _ in range(iterations):
            for u in range(self.users):
                interference = np.zeros(chip_matrix.shape)
                for k in range(self.users):
                    if k == u:
                        continue
                    interference += estimates[k][:, None] * self.codes[k][None, :]
                user_clean = chip_matrix - interference
                user_projection = user_clean @ self.codes[u]
                estimates[u] = np.sign(user_projection)
                estimates[u][estimates[u] == 0] = 1
        return estimates

    def adaptive_lms_refinement(self, chip_matrix: np.ndarray, initial_estimates: np.ndarray, mu: float = 0.05) -> np.ndarray:
        """Decision-directed lightweight LMS refinement over code coefficients."""
        weights = self.codes.copy()
        num_bits = chip_matrix.shape[0]
        refined = initial_estimates.copy().astype(float)

        for b in range(num_bits):
            y = chip_matrix[b]
            x = refined[:, b]
            pred = x @ weights
            err = y - pred
            weights += mu * np.outer(x, err)
            refined[:, b] = np.sign(y @ weights.T)
            refined[:, b][refined[:, b] == 0] = 1

        return refined
