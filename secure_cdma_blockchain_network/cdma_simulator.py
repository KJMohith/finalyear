"""CDMA communication simulator with multi-user interference and recovery."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from .interference_estimator import InterferenceEstimator
from .signal_processing import add_awgn, bits_to_bpsk, bpsk_to_bits, bytes_to_bits, despread, random_spreading_codes, spread_symbols


@dataclass
class CDMASimulationResult:
    tx_bits: np.ndarray
    rx_bits_mf: np.ndarray
    rx_bits_mmse: np.ndarray
    rx_bits_pic: np.ndarray
    mixed_signal: np.ndarray
    noisy_signal: np.ndarray
    snr_db: float
    sir_db: float
    ber_mf: float
    ber_mmse: float
    ber_pic: float
    interference_power_est: float


class CDMASimulator:
    def __init__(self, num_users: int, spreading_factor: int = 64, noise_power: float = 0.25, seed: int | None = None):
        self.num_users = num_users
        self.spreading_factor = spreading_factor
        self.noise_power = noise_power
        self.seed = seed
        self.codes = random_spreading_codes(num_users, spreading_factor, seed=seed)

    @staticmethod
    def _ber(tx_bits: np.ndarray, rx_bits: np.ndarray) -> float:
        return float(np.mean(tx_bits != rx_bits))

    def run(self, user_payloads: Dict[int, bytes]) -> CDMASimulationResult:
        user_ids = sorted(user_payloads.keys())
        tx_bits = np.stack([bytes_to_bits(user_payloads[uid]) for uid in user_ids], axis=0)

        symbols = bits_to_bpsk(tx_bits)
        mixed = spread_symbols(symbols, self.codes)
        noisy = add_awgn(mixed, noise_power=self.noise_power, seed=self.seed)

        mf_symbols = despread(noisy, self.codes)
        rx_bits_mf = bpsk_to_bits(mf_symbols)

        estimator = InterferenceEstimator(self.codes, noise_power=self.noise_power)
        mmse_symbols = estimator.mmse_detect(noisy)
        rx_bits_mmse = bpsk_to_bits(mmse_symbols)

        pic_symbols = estimator.iterative_parallel_interference_cancellation(noisy, iterations=3)
        pic_symbols = estimator.adaptive_lms_refinement(noisy, pic_symbols)
        rx_bits_pic = bpsk_to_bits(pic_symbols)

        # Root-cause fix: SNR must reflect a single user's own link condition,
        # not the combined multi-user waveform. Using the mixed signal's power
        # made "SNR" grow with the number of active users (more users -> more
        # summed power) even though noise_power never changed -- so the metric
        # was secretly standing in for traffic load, not channel quality.
        single_user_signal = symbols[0][:, None] * self.codes[0][None, :]
        signal_power = float(np.mean(single_user_signal**2))
        snr_db = 10 * np.log10(signal_power / self.noise_power)

        total_corr = np.abs(self.codes @ self.codes.T)
        interference_component = float(np.sum(total_corr) - np.trace(total_corr)) / (self.num_users * (self.num_users - 1) + 1e-12)
        sir_db = 10 * np.log10(1.0 / (interference_component + 1e-12))

        interference_est = estimator.estimate_interference_power(noisy, 2 * rx_bits_pic - 1)

        return CDMASimulationResult(
            tx_bits=tx_bits,
            rx_bits_mf=rx_bits_mf,
            rx_bits_mmse=rx_bits_mmse,
            rx_bits_pic=rx_bits_pic,
            mixed_signal=mixed,
            noisy_signal=noisy,
            snr_db=float(snr_db),
            sir_db=float(sir_db),
            ber_mf=self._ber(tx_bits, rx_bits_mf),
            ber_mmse=self._ber(tx_bits, rx_bits_mmse),
            ber_pic=self._ber(tx_bits, rx_bits_pic),
            interference_power_est=interference_est,
        )
