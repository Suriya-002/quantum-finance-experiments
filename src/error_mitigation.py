"""Quantum error mitigation for NISQ devices."""

import numpy as np


class ErrorMitigation:
    @staticmethod
    def zero_noise_extrapolation(results, noise_factors):
        coeffs = np.polyfit(noise_factors, results, len(noise_factors)-1)
        return np.polyval(coeffs, 0)

    @staticmethod
    def measurement_correction(raw_counts, cal_matrix):
        corrected = np.linalg.pinv(cal_matrix) @ raw_counts
        corrected = np.maximum(corrected, 0)
        return corrected / corrected.sum()
