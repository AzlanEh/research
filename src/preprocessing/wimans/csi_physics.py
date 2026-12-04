"""Physics-based Wi-Fi CSI signal processing (Widar 3.0 / SAGE / Kalman Refinement).

Implements the five core components for domain-independent CSI sensing:
1. CSI Multipath Model: steering vectors for ToF, DFS, and AoA.
2. Conjugate Multiplication: reference-antenna selection, static-dynamic
   cross-term preservation, and bandpass suppression of static DC.
3. SAGE Algorithm: Space-Alternating Generalized EM for joint (ToF, AoA, DFS, alpha)
   multipath parameter estimation.
4. Time-Frequency DFS Profile & Kalman Smoother Range Refinement: STFT Doppler
   profile + RTS Kalman smoother fusing coarse ToF with fine DFS range-rate.
5. BVP Generation, Normalization & Outlier Detection: FISTA L1 compressed-sensing
   BVP solver (when link geometry is available), normalized velocity profile, and
   MAD/innovation outlier detection.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.signal import butter, sosfiltfilt

SPEED_OF_LIGHT = 299_792_458.0


@dataclass(frozen=True)
class MultipathComponent:
    """Single estimated multipath component from SAGE."""

    tof_s: float
    aoa_rad: float
    dfs_hz: float
    amplitude: complex
    power: float


def synthesize_csi_multipath(
    *,
    num_time: int,
    num_subcarriers: int,
    num_antennas: int,
    sample_rate_hz: float,
    subcarrier_spacing_hz: float,
    carrier_freq_hz: float,
    antenna_spacing_m: float,
    paths: list[dict[str, Any]],
    noise_std: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthesize a 3D CSI tensor H(t, f, s) from the physical multipath model.

    H(t, f, s) = sum_l alpha_l * exp(-j*2*pi*(df_j*tau_l - f_D_l*dt_i + (1/lambda)*ds_k*sin(phi_l))) + N
    Returns shape (num_time, num_subcarriers, num_antennas), complex128.
    """
    t = np.arange(num_time, dtype=np.float64) / sample_rate_hz
    f = np.arange(num_subcarriers, dtype=np.float64) * subcarrier_spacing_hz
    s = np.arange(num_antennas, dtype=np.float64) * antenna_spacing_m
    wavelength = SPEED_OF_LIGHT / carrier_freq_hz

    csi = np.zeros((num_time, num_subcarriers, num_antennas), dtype=np.complex128)
    for p in paths:
        alpha = complex(p["alpha"])
        tau = float(p["tof_s"])
        dfs = float(p["dfs_hz"])
        aoa = float(p["aoa_rad"])

        phase_t = np.exp(1j * 2.0 * np.pi * dfs * t)[:, None, None]
        phase_f = np.exp(-1j * 2.0 * np.pi * f * tau)[None, :, None]
        phase_s = np.exp(-1j * 2.0 * np.pi * (s * np.sin(aoa) / wavelength))[None, None, :]
        csi += alpha * phase_t * phase_f * phase_s

    if noise_std > 0.0:
        gen = rng if rng is not None else np.random.default_rng(0)
        noise = (gen.normal(0.0, noise_std, csi.shape) + 1j * gen.normal(0.0, noise_std, csi.shape)) / np.sqrt(2.0)
        csi = csi + noise
    return csi


def select_reference_antenna(csi: np.ndarray) -> int:
    """Select the reference antenna k_0 with highest mean amplitude (SNR proxy).

    Expects shape (T, ..., A) where the last axis (or specified axis) is antennas.
    Here we expect (T, F, A) or (T, Tx, Rx, F) -> caller passes (T, F, A).
    """
    mean_amp_per_ant = np.mean(np.abs(csi), axis=(0, 1))
    return int(np.argmax(mean_amp_per_ant))


def conjugate_multiply(
    csi: np.ndarray,
    ref_antenna: int | None = None,
    *,
    sample_rate_hz: float = 1000.0,
    bandpass_hz: tuple[float, float] | None = (1.5, 60.0),
    beta_frac: float = 0.0,
    gamma_frac: float = 0.0,
    keep_ref_antenna: bool = False,
) -> tuple[np.ndarray, int]:
    """Compute conjugate multiplication C(i, j, k) = H(i, j, k) * conj(H(i, j, k_0)).

    Args:
        csi: Complex CSI tensor of shape (T, F, A) where T=time, F=subcarriers, A=antennas.
        ref_antenna: Index of reference antenna k_0. If None, selects highest-amplitude antenna.
        sample_rate_hz: Packet sampling rate in Hz.
        bandpass_hz: Optional (low_hz, high_hz) Butterworth bandpass filter to suppress the
            static-static DC term sum_{n1,n2 in Ps} P_n1 * P_n2^* while preserving dynamic
            target terms. Set to None to skip filtering.
        beta_frac: Widar2.0 Eq. (12) static-amplitude subtraction fraction on non-reference
            antennas (0.0 disables; e.g. 0.5 subtracts 0.5 * median(|H|) from |H|).
        gamma_frac: Widar2.0 Eq. (12) amplitude boost fraction on the reference antenna
            (0.0 disables; e.g. 1.0 adds 1.0 * median(|H_ref|) to |H_ref|).
        keep_ref_antenna: If True, keep k_0 in output (shape (T, F, A)) as in Widar2.0
            Sec. 3.3 to preserve all A antennas for AoA estimation.

    Returns:
        (conj_mult, ref_antenna) where conj_mult has shape (T, F, A - 1) or (T, F, A).
    """
    if csi.ndim != 3:
        raise ValueError(f"Expected 3D CSI tensor (T, F, A), got shape {csi.shape}")
    if csi.shape[2] < 2:
        raise ValueError(f"Need at least 2 antennas for conjugate multiplication, got {csi.shape[2]}")

    k0 = select_reference_antenna(csi) if ref_antenna is None else int(ref_antenna)
    ref = csi[:, :, k0 : k0 + 1]
    if gamma_frac > 0.0:
        ref_mag = np.abs(ref)
        gamma = gamma_frac * float(np.median(ref_mag))
        ref = ref * ((ref_mag + gamma) / np.where(ref_mag > 1e-12, ref_mag, 1.0))

    if keep_ref_antenna:
        others = csi.copy()
        if beta_frac > 0.0:
            mask = [k for k in range(csi.shape[2]) if k != k0]
            o_mag = np.abs(others[:, :, mask])
            beta = beta_frac * float(np.median(o_mag))
            scale = np.maximum(o_mag - beta, 0.0) / np.where(o_mag > 1e-12, o_mag, 1.0)
            others[:, :, mask] = others[:, :, mask] * scale
    else:
        other_idx = [k for k in range(csi.shape[2]) if k != k0]
        others = csi[:, :, other_idx]
        if beta_frac > 0.0:
            o_mag = np.abs(others)
            beta = beta_frac * float(np.median(o_mag))
            scale = np.maximum(o_mag - beta, 0.0) / np.where(o_mag > 1e-12, o_mag, 1.0)
            others = others * scale

    # Preserves amplitude weighting alpha_l * alpha_n^* and cancels CFO/SFO
    prod = others * np.conj(ref)

    if bandpass_hz is not None and csi.shape[0] > 32:
        low_hz, high_hz = bandpass_hz
        nyq = 0.5 * sample_rate_hz
        low = max(low_hz / nyq, 1e-4)
        high = min(high_hz / nyq, 0.99)
        if low < high:
            sos = butter(3, [low, high], btype="bandpass", output="sos")
            # Filter real and imag parts along time axis (axis=0)
            real_f = sosfiltfilt(sos, np.real(prod), axis=0)
            imag_f = sosfiltfilt(sos, np.imag(prod), axis=0)
            prod = real_f + 1j * imag_f

    return prod, k0


def _sage_correlate(
    residual: np.ndarray,
    t_vec: np.ndarray,
    f_vec: np.ndarray,
    s_vec: np.ndarray,
    wavelength: float,
    tau_grid: np.ndarray,
    aoa_grid: np.ndarray,
    dfs_grid: np.ndarray,
    tau_init: float,
    aoa_init: float,
    dfs_init: float,
) -> tuple[float, float, float, complex]:
    """Single SAGE M-step coordinate-wise update for (tau, aoa, dfs, alpha)."""
    t_len, f_len, a_len = residual.shape
    norm_factor = float(t_len * f_len * a_len)

    # 1. Optimize tau holding (aoa_init, dfs_init) fixed
    e_t = np.exp(-1j * 2.0 * np.pi * dfs_init * t_vec)  # (T,)
    e_s = np.exp(1j * 2.0 * np.pi * (s_vec * np.sin(aoa_init) / wavelength))  # (A,)
    # Contract over T and A -> (F,)
    collapsed_f = np.einsum("tfa,t,a->f", residual, e_t, e_s)
    z_tau = np.exp(1j * 2.0 * np.pi * np.outer(tau_grid, f_vec)) @ collapsed_f
    tau_best = float(tau_grid[int(np.argmax(np.abs(z_tau)))])

    # 2. Optimize aoa holding (tau_best, dfs_init) fixed
    e_f = np.exp(1j * 2.0 * np.pi * f_vec * tau_best)  # (F,)
    collapsed_a = np.einsum("tfa,t,f->a", residual, e_t, e_f)
    z_aoa = np.exp(1j * 2.0 * np.pi * np.outer(np.sin(aoa_grid) / wavelength, s_vec)) @ collapsed_a
    aoa_best = float(aoa_grid[int(np.argmax(np.abs(z_aoa)))])

    # 3. Optimize dfs holding (tau_best, aoa_best) fixed
    e_s_best = np.exp(1j * 2.0 * np.pi * (s_vec * np.sin(aoa_best) / wavelength))
    collapsed_t = np.einsum("tfa,f,a->t", residual, e_f, e_s_best)
    z_dfs = np.exp(-1j * 2.0 * np.pi * np.outer(dfs_grid, t_vec)) @ collapsed_t
    best_dfs_idx = int(np.argmax(np.abs(z_dfs)))
    dfs_best = float(dfs_grid[best_dfs_idx])
    alpha_best = complex(z_dfs[best_dfs_idx] / norm_factor)

    return tau_best, aoa_best, dfs_best, alpha_best


def _render_path(
    t_vec: np.ndarray,
    f_vec: np.ndarray,
    s_vec: np.ndarray,
    wavelength: float,
    tau: float,
    aoa: float,
    dfs: float,
    alpha: complex,
) -> np.ndarray:
    """Reconstruct a single multipath component P_l(t, f, s)."""
    p_t = np.exp(1j * 2.0 * np.pi * dfs * t_vec)[:, None, None]
    p_f = np.exp(-1j * 2.0 * np.pi * f_vec * tau)[None, :, None]
    p_s = np.exp(-1j * 2.0 * np.pi * (s_vec * np.sin(aoa) / wavelength))[None, None, :]
    return alpha * p_t * p_f * p_s


def sage_estimate_multipath(
    csi: np.ndarray,
    *,
    num_paths: int = 3,
    num_iters: int = 3,
    sample_rate_hz: float = 1000.0,
    subcarrier_spacing_hz: float = 312_500.0 * 2.0,
    carrier_freq_hz: float = 5.2e9,
    antenna_spacing_m: float | None = None,
    tof_range_s: tuple[float, float] = (-50e-9, 150e-9),
    dfs_range_hz: tuple[float, float] = (-60.0, 60.0),
    n_tof_grid: int = 81,
    n_aoa_grid: int = 61,
    n_dfs_grid: int = 121,
) -> list[MultipathComponent]:
    """Estimate multipath parameters (ToF, AoA, DFS, alpha) via the SAGE algorithm.

    Args:
        csi: Complex CSI tensor of shape (T, F, A).
        num_paths: Number of multipath components L to extract.
        num_iters: Number of EM/SAGE coordinate-ascent sweeps.
        sample_rate_hz: Time sampling rate (Hz).
        subcarrier_spacing_hz: Subcarrier spacing (Hz).
        carrier_freq_hz: Carrier frequency (Hz).
        antenna_spacing_m: Linear antenna spacing (m). Defaults to half-wavelength.
        tof_range_s: Search range for ToF (seconds).
        dfs_range_hz: Search range for Doppler frequency shift (Hz).

    Returns:
        List of MultipathComponent sorted by descending power.
    """
    if csi.ndim != 3:
        raise ValueError(f"Expected 3D CSI tensor (T, F, A), got {csi.shape}")

    t_len, f_len, a_len = csi.shape
    wavelength = SPEED_OF_LIGHT / carrier_freq_hz
    d_ant = 0.5 * wavelength if antenna_spacing_m is None else float(antenna_spacing_m)

    t_vec = np.arange(t_len, dtype=np.float64) / sample_rate_hz
    f_vec = np.arange(f_len, dtype=np.float64) * subcarrier_spacing_hz
    s_vec = np.arange(a_len, dtype=np.float64) * d_ant

    tau_grid = np.linspace(tof_range_s[0], tof_range_s[1], n_tof_grid)
    aoa_grid = np.linspace(-0.5 * np.pi, 0.5 * np.pi, n_aoa_grid)
    dfs_grid = np.linspace(dfs_range_hz[0], dfs_range_hz[1], n_dfs_grid)

    # Successive Interference Cancellation (SIC) initialization
    params: list[tuple[float, float, float, complex]] = []
    rendered: list[np.ndarray] = []
    residual = csi.copy()

    for _ in range(num_paths):
        tau_l, aoa_l, dfs_l, alpha_l = _sage_correlate(
            residual, t_vec, f_vec, s_vec, wavelength,
            tau_grid, aoa_grid, dfs_grid,
            0.0, 0.0, 0.0,
        )
        comp = _render_path(t_vec, f_vec, s_vec, wavelength, tau_l, aoa_l, dfs_l, alpha_l)
        params.append((tau_l, aoa_l, dfs_l, alpha_l))
        rendered.append(comp)
        residual = residual - comp

    # SAGE refinement sweeps (beta_l = 1.0 -> full residual reassignment)
    total_recon = np.sum(rendered, axis=0)
    for _ in range(max(0, num_iters - 1)):
        for l_idx in range(num_paths):
            tau_cur, aoa_cur, dfs_cur, _ = params[l_idx]
            # E-step: p_hat_l = P_l + (H - sum_{l'} P_{l'})
            p_hat_l = rendered[l_idx] + (csi - total_recon)
            # M-step: coordinate-wise update
            tau_new, aoa_new, dfs_new, alpha_new = _sage_correlate(
                p_hat_l, t_vec, f_vec, s_vec, wavelength,
                tau_grid, aoa_grid, dfs_grid,
                tau_cur, aoa_cur, dfs_cur,
            )
            comp_new = _render_path(t_vec, f_vec, s_vec, wavelength, tau_new, aoa_new, dfs_new, alpha_new)
            total_recon = total_recon - rendered[l_idx] + comp_new
            rendered[l_idx] = comp_new
            params[l_idx] = (tau_new, aoa_new, dfs_new, alpha_new)

    components = [
        MultipathComponent(
            tof_s=tau,
            aoa_rad=aoa,
            dfs_hz=dfs,
            amplitude=alpha,
            power=float(abs(alpha) ** 2),
        )
        for tau, aoa, dfs, alpha in params
    ]
    components.sort(key=lambda c: c.power, reverse=True)
    return components


def compute_dfs_profile(
    conj_csi: np.ndarray,
    *,
    sample_rate_hz: float = 1000.0,
    win_samples: int = 250,
    hop_samples: int = 25,
    nfft: int = 512,
    max_dfs_hz: float = 60.0,
    pca_components: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Time-Frequency DFS Profile (STFT spectrogram) from conjugate-multiplied CSI.

    Args:
        conj_csi: Complex tensor (T, F, A_pairs).
        sample_rate_hz: Packet rate (Hz).
        win_samples: STFT window length in samples (default 250 = 250 ms).
        hop_samples: STFT hop length in samples (default 25 = 25 ms).
        nfft: FFT size (default 512 -> ~1.95 Hz resolution at 1000 Hz).
        max_dfs_hz: Symmetric Doppler cutoff [-max_dfs_hz, +max_dfs_hz].
        pca_components: Optional number of top PCA components across subcarriers/antennas
            (Widar3.0 Sec. 5.1 / CARM) to denoise before STFT.

    Returns:
        (dfs_spectrogram, time_s, freq_hz) where dfs_spectrogram has shape (N_frames, N_freqs).
    """
    t_len = conj_csi.shape[0]
    flat = conj_csi.reshape(t_len, -1)
    if pca_components is not None and 0 < pca_components < flat.shape[1] and t_len > 2:
        centered = flat - flat.mean(axis=0, keepdims=True)
        # Complex SVD across time x (F*A) -> keep top pca_components
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        flat = centered @ vt[:pca_components].conj().T
    if t_len < win_samples:
        win_samples = max(16, t_len)
        hop_samples = max(1, win_samples // 4)

    hann = np.hanning(win_samples)[:, None]
    freqs = np.fft.fftshift(np.fft.fftfreq(nfft, d=1.0 / sample_rate_hz))
    freq_mask = (freqs >= -max_dfs_hz) & (freqs <= max_dfs_hz)
    freqs_sel = freqs[freq_mask]

    starts = range(0, t_len - win_samples + 1, hop_samples)
    specs = []
    times = []
    for st in starts:
        seg = flat[st : st + win_samples]
        seg = seg - seg.mean(axis=0, keepdims=True)
        fft_out = np.fft.fftshift(np.fft.fft(seg * hann, n=nfft, axis=0), axes=0)
        psd = np.mean(np.abs(fft_out) ** 2, axis=1)
        specs.append(psd[freq_mask])
        times.append((st + 0.5 * win_samples) / sample_rate_hz)

    if not specs:
        return np.zeros((0, len(freqs_sel)), dtype=np.float64), np.zeros(0), freqs_sel

    return np.asarray(specs, dtype=np.float64), np.asarray(times, dtype=np.float64), freqs_sel


def estimate_coarse_tof_series(
    conj_csi: np.ndarray,
    *,
    win_samples: int = 250,
    hop_samples: int = 25,
    subcarrier_spacing_hz: float = 312_500.0 * 2.0,
) -> np.ndarray:
    """Estimate coarse relative ToF (seconds) per STFT frame from subcarrier phase slope."""
    t_len, f_len, _ = conj_csi.shape
    if t_len < win_samples:
        win_samples = max(16, t_len)
        hop_samples = max(1, win_samples // 4)

    starts = range(0, t_len - win_samples + 1, hop_samples)
    tofs = []
    denom = 2.0 * np.pi * subcarrier_spacing_hz
    for st in starts:
        seg = conj_csi[st : st + win_samples]  # (W, F, A)
        # Adjacent subcarrier cross-correlation averaged over time and antennas
        adj = np.mean(seg[:, 1:, :] * np.conj(seg[:, :-1, :]))
        # Negative phase slope corresponds to positive delay tau
        tau = -np.angle(adj) / denom
        tofs.append(float(tau))
    return np.asarray(tofs, dtype=np.float64)


def kalman_smooth_range(
    coarse_range_m: np.ndarray,
    dfs_velocity_mps: np.ndarray,
    dt_s: float,
    *,
    process_var_r: float = 1e-3,
    process_var_v: float = 0.25,
    meas_var_tof: float = 2.5,
    meas_var_dfs: float = 0.04,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fuse coarse ToF range and fine DFS range-rate via a 2-state RTS Kalman smoother.

    State x_k = [range_m, velocity_mps]^T.
    Transition: r_k = r_{k-1} + dt * v_{k-1}, v_k = v_{k-1}.
    Observation: z_k = [coarse_range_m[k], dfs_velocity_mps[k]]^T.

    Returns:
        (smoothed_range_m, smoothed_velocity_mps, innovations_r)
    """
    n = len(coarse_range_m)
    if n == 0:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    if len(dfs_velocity_mps) != n:
        raise ValueError("coarse_range_m and dfs_velocity_mps must have equal length")

    F = np.array([[1.0, dt_s], [0.0, 1.0]], dtype=np.float64)
    Q = np.diag([process_var_r, process_var_v])
    R = np.diag([meas_var_tof, meas_var_dfs])
    H = np.eye(2, dtype=np.float64)

    x_filt = np.zeros((n, 2), dtype=np.float64)
    P_filt = np.zeros((n, 2, 2), dtype=np.float64)
    x_pred = np.zeros((n, 2), dtype=np.float64)
    P_pred = np.zeros((n, 2, 2), dtype=np.float64)
    innovations_r = np.zeros(n, dtype=np.float64)

    x = np.array([float(coarse_range_m[0]), float(dfs_velocity_mps[0])], dtype=np.float64)
    P = np.diag([meas_var_tof, meas_var_dfs])

    for k in range(n):
        if k == 0:
            xp, Pp = x.copy(), P.copy()
        else:
            xp = F @ x_filt[k - 1]
            Pp = F @ P_filt[k - 1] @ F.T + Q
        x_pred[k] = xp
        P_pred[k] = Pp

        z = np.array([float(coarse_range_m[k]), float(dfs_velocity_mps[k])], dtype=np.float64)
        y = z - H @ xp
        innovations_r[k] = y[0]
        S = H @ Pp @ H.T + R
        K = Pp @ H.T @ np.linalg.inv(S)
        x_filt[k] = xp + K @ y
        P_filt[k] = (np.eye(2) - K @ H) @ Pp

    # Rauch-Tung-Striebel (RTS) backward pass
    x_smooth = x_filt.copy()
    P_smooth = P_filt.copy()
    for k in range(n - 2, -1, -1):
        C_k = P_filt[k] @ F.T @ np.linalg.inv(P_pred[k + 1])
        x_smooth[k] = x_filt[k] + C_k @ (x_smooth[k + 1] - x_pred[k + 1])
        P_smooth[k] = P_filt[k] + C_k @ (P_smooth[k + 1] - P_pred[k + 1]) @ C_k.T

    return x_smooth[:, 0], x_smooth[:, 1], innovations_r


def estimate_bvp_compressed_sensing(
    dfs_links: np.ndarray,
    link_proj_vectors: np.ndarray,
    freq_hz: np.ndarray,
    *,
    wavelength_m: float,
    vel_grid_mps: np.ndarray | None = None,
    l1_lambda: float = 0.05,
    num_iters: int = 80,
) -> tuple[np.ndarray, np.ndarray]:
    """Compressed-Sensing (FISTA L1) Body-coordinate Velocity Profile (BVP) estimator.

    Solves min_{V >= 0} 0.5 * ||A V - D||_2^2 + lambda * ||V||_1 per time frame,
    mapping observed multi-link DFS profiles D to 2D body-coordinate velocities (vx, vy).

    Args:
        dfs_links: Observed DFS spectra of shape (N_frames, N_links, N_freqs).
        link_proj_vectors: Unit projection vectors (N_links, 2) in body coordinates
            (tx_unit + rx_unit) / wavelength_m, or normalized direction vectors;
            expected Doppler for velocity (vx, vy) on link m is (p_m . v) / wavelength_m.
        freq_hz: Frequency bins of shape (N_freqs,).
        wavelength_m: Carrier wavelength (meters).
        vel_grid_mps: 1D velocity grid in m/s (default -2.0 to +2.0, 9 bins -> 81 2D cells).
        l1_lambda: L1 sparsity regularization weight.
        num_iters: FISTA iterations per frame.

    Returns:
        (bvp_series, vel_grid_mps) where bvp_series has shape (N_frames, G, G).
    """
    if vel_grid_mps is None:
        vel_grid_mps = np.linspace(-2.0, 2.0, 9)
    g = len(vel_grid_mps)
    vx_g, vy_g = np.meshgrid(vel_grid_mps, vel_grid_mps, indexing="ij")
    v_pairs = np.stack([vx_g.ravel(), vy_g.ravel()], axis=1)  # (G*G, 2)

    n_frames, n_links, n_freqs = dfs_links.shape
    df = float(np.mean(np.diff(freq_hz))) if n_freqs > 1 else 1.0
    sigma_f = max(1.5 * df, 1.0)

    # Build sensing matrix A of shape (N_links * N_freqs, G*G)
    A_blocks = []
    for m in range(n_links):
        # Expected DFS for each (vx, vy) on link m
        f_exp = (v_pairs @ link_proj_vectors[m]) / wavelength_m  # (G*G,)
        # Gaussian kernel assignment to frequency bins
        diff = freq_hz[:, None] - f_exp[None, :]  # (N_freqs, G*G)
        block = np.exp(-0.5 * (diff / sigma_f) ** 2)
        col_sums = np.sum(block, axis=0, keepdims=True)
        block = block / np.where(col_sums > 1e-12, col_sums, 1.0)
        A_blocks.append(block)
    A = np.vstack(A_blocks)  # (M*F, G*G)

    # Lipschitz constant L = ||A^T A||_2
    AtA = A.T @ A
    L = float(np.linalg.norm(AtA, ord=2)) + 1e-8
    step = 1.0 / L
    thresh = l1_lambda * step

    bvp_out = np.zeros((n_frames, g * g), dtype=np.float64)
    for t_idx in range(n_frames):
        d = dfs_links[t_idx].ravel()
        d_norm = float(np.linalg.norm(d))
        if d_norm < 1e-12:
            continue
        d = d / d_norm
        Atd = A.T @ d

        x = np.zeros(g * g, dtype=np.float64)
        y = x.copy()
        t_fista = 1.0
        for _ in range(num_iters):
            grad = AtA @ y - Atd
            # Non-negative soft thresholding (proximal operator for L1 + non-negativity)
            x_next = np.maximum(0.0, y - step * grad - thresh)
            t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_fista * t_fista))
            y = x_next + ((t_fista - 1.0) / t_next) * (x_next - x)
            x = x_next
            t_fista = t_next
        bvp_out[t_idx] = x

    return bvp_out.reshape(n_frames, g, g), vel_grid_mps


def normalize_profile_and_detect_outliers(
    profile: np.ndarray,
    *,
    mad_thresh: float = 3.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize a time-frequency / BVP series per-frame and flag outlier frames via MAD.

    Args:
        profile: Array of shape (N_frames, ...).
        mad_thresh: Robust z-score threshold on log-energy for outlier flagging.

    Returns:
        (normalized_profile, outlier_mask) where outlier_mask is boolean of shape (N_frames,).
    """
    n_frames = profile.shape[0]
    if n_frames == 0:
        return profile.copy(), np.zeros(0, dtype=bool)

    flat = profile.reshape(n_frames, -1)
    frame_energy = np.sum(flat, axis=1)
    log_e = np.log1p(np.maximum(frame_energy, 0.0))
    med = float(np.median(log_e))
    mad = float(np.median(np.abs(log_e - med)))
    if mad > 1e-9:
        robust_z = 0.6745 * np.abs(log_e - med) / mad
        outlier_mask = robust_z > mad_thresh
    else:
        outlier_mask = np.zeros(n_frames, dtype=bool)

    # L1 normalization per frame (scale/AGC invariant)
    denom = np.where(frame_energy > 1e-12, frame_energy, 1.0)[:, None]
    norm_flat = flat / denom
    return norm_flat.reshape(profile.shape), outlier_mask


def normalize_velocity_series_time(
    vel_series: np.ndarray,
    target_frames: int,
) -> np.ndarray:
    """Time-domain BVP/velocity normalization (Widar3.0 Sec. 6.1).

    Resamples a velocity/profile series from length T to `target_frames` (t_0) and
    scales velocity magnitudes by (T / t_0) so total displacement is preserved.
    """
    t_len = vel_series.shape[0]
    if t_len == 0 or target_frames <= 0:
        raise ValueError("vel_series and target_frames must be non-empty/positive")
    if t_len == target_frames:
        return vel_series.copy()

    scale = float(t_len) / float(target_frames)
    src_idx = np.linspace(0.0, t_len - 1.0, target_frames)
    if vel_series.ndim == 1:
        return np.interp(src_idx, np.arange(t_len, dtype=np.float64), vel_series) * scale

    flat = vel_series.reshape(t_len, -1)
    out = np.empty((target_frames, flat.shape[1]), dtype=np.float64)
    x_old = np.arange(t_len, dtype=np.float64)
    for col in range(flat.shape[1]):
        out[:, col] = np.interp(src_idx, x_old, flat[:, col]) * scale
    return out.reshape((target_frames,) + vel_series.shape[1:])


def knn_outlier_detect(
    resident_features: np.ndarray,
    resident_labels: list[str] | np.ndarray,
    test_sample: np.ndarray,
    *,
    k: int = 20,
    tau: float = 1.188,
) -> dict[str, Any]:
    """Widar3.0 Algorithm 1: KNN-based local-density outlier detection.

    Args:
        resident_features: Array of shape (N, D) for known/resident samples.
        resident_labels: Sequence of length N with class labels.
        test_sample: Feature vector of shape (D,).
        k: Neighborhood size K (default 20 from Widar3.0 Sec. 7.5).
        tau: Density ratio threshold tau (default 1.188 from Widar3.0 Sec. 7.5).

    Returns:
        Dict with `potential_class`, `ld_k`, `eld_k`, `rho`, and `is_outlier`.
    """
    labels_arr = np.asarray(resident_labels)
    n_res = len(labels_arr)
    if resident_features.shape[0] != n_res or n_res == 0:
        raise ValueError("resident_features and resident_labels must be non-empty and aligned")

    k_eff = min(k, n_res)
    dists_all = np.linalg.norm(resident_features - test_sample[None, :], axis=1)
    nn_idx = np.argsort(dists_all)[:k_eff]
    nn_labels = labels_arr[nn_idx]

    # 1. Potential class = most prevalent label among K-nearest neighbors
    unique_cls, counts = np.unique(nn_labels, return_counts=True)
    potential_class = str(unique_cls[int(np.argmax(counts))])

    # 2. Restrict to resident samples belonging to potential_class
    cls_mask = labels_arr == potential_class
    s_tilde = resident_features[cls_mask]
    k_cls = min(k, s_tilde.shape[0])

    # 3-4. Local density LD_K of test_sample in potential_class
    dists_cls = np.linalg.norm(s_tilde - test_sample[None, :], axis=1)
    cls_nn_idx = np.argsort(dists_cls)[:k_cls]
    ld_k = float(np.mean(dists_cls[cls_nn_idx]))

    # 5-6. Expected local density ELD_K of those K neighbors within potential_class
    if s_tilde.shape[0] <= 1:
        eld_k = max(ld_k, 1e-12)
    else:
        k_inner = min(k, s_tilde.shape[0] - 1)
        inner_means = []
        for idx in cls_nn_idx:
            d_i = np.linalg.norm(s_tilde - s_tilde[idx : idx + 1], axis=1)
            # Exclude self-distance (0)
            d_sorted = np.sort(d_i)[1 : 1 + k_inner]
            inner_means.append(float(np.mean(d_sorted)))
        eld_k = max(float(np.mean(inner_means)), 1e-12)

    rho = ld_k / eld_k
    return {
        "potential_class": potential_class,
        "ld_k": ld_k,
        "eld_k": eld_k,
        "rho": rho,
        "is_outlier": bool(rho > tau),
    }


def hampel_filter(series: np.ndarray, *, window_half: int = 2, n_sigma: float = 3.0) -> np.ndarray:
    """Apply a Hampel median/MAD outlier filter to a 1D parameter series (Widar2.0 Sec. 4.1)."""
    n = len(series)
    if n < 3:
        return series.copy()
    out = series.astype(np.float64).copy()
    for i in range(n):
        lo = max(0, i - window_half)
        hi = min(n, i + window_half + 1)
        win = series[lo:hi]
        med = float(np.median(win))
        mad = float(np.median(np.abs(win - med)))
        sigma = 1.4826 * mad
        if sigma > 1e-12 and abs(series[i] - med) > n_sigma * sigma:
            out[i] = med
    return out


def match_multipath_segments(
    segments: list[list[MultipathComponent]],
    *,
    param_weights: tuple[float, float, float, float] = (1e9 / 50.0, 1.0 / 0.5, 1.0 / 15.0, 1.0),
    hampel_window: int = 2,
    hampel_n_sigma: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Track the dominant reflection path across consecutive SAGE segments (Widar2.0 Sec. 4.1).

    Uses minimum-cost dynamic programming (Viterbi path matching) over normalized
    (ToF, AoA, DFS, power) parameter vectors, followed by a Hampel filter on each
    matched parameter trajectory.

    Returns:
        (tof_s, aoa_rad, dfs_hz, power) arrays of length len(segments).
    """
    n_seg = len(segments)
    if n_seg == 0:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty, empty, empty

    w_tof, w_aoa, w_dfs, w_pow = param_weights

    def _feat(c: MultipathComponent) -> np.ndarray:
        return np.array([c.tof_s * w_tof, c.aoa_rad * w_aoa, c.dfs_hz * w_dfs, c.power * w_pow], dtype=np.float64)

    # DP over segments: prefer high-power, smooth-transition trajectories
    dp_cost: list[np.ndarray] = []
    backptr: list[np.ndarray] = []

    first = segments[0]
    max_p0 = max((c.power for c in first), default=1.0) + 1e-12
    # Negative log power reward for initial path selection
    dp_cost.append(np.array([-np.log(c.power / max_p0 + 1e-6) for c in first], dtype=np.float64))

    for t in range(1, n_seg):
        prev = segments[t - 1]
        curr = segments[t]
        max_pt = max((c.power for c in curr), default=1.0) + 1e-12
        costs_t = np.full(len(curr), np.inf, dtype=np.float64)
        bp_t = np.zeros(len(curr), dtype=np.int64)
        for j, cj in enumerate(curr):
            fj = _feat(cj)
            unary = -2.0 * np.log(cj.power / max_pt + 1e-6)
            for i, ci in enumerate(prev):
                trans = float(np.linalg.norm(fj - _feat(ci)))
                cand = dp_cost[t - 1][i] + trans + unary
                if cand < costs_t[j]:
                    costs_t[j] = cand
                    bp_t[j] = i
        dp_cost.append(costs_t)
        backptr.append(bp_t)

    # Backtrack optimal path
    chosen_idx = [0] * n_seg
    chosen_idx[-1] = int(np.argmin(dp_cost[-1]))
    for t in range(n_seg - 2, -1, -1):
        chosen_idx[t] = int(backptr[t][chosen_idx[t + 1]])

    matched = [segments[t][chosen_idx[t]] for t in range(n_seg)]
    tof_arr = hampel_filter(np.array([c.tof_s for c in matched]), window_half=hampel_window, n_sigma=hampel_n_sigma)
    aoa_arr = hampel_filter(np.array([c.aoa_rad for c in matched]), window_half=hampel_window, n_sigma=hampel_n_sigma)
    dfs_arr = hampel_filter(np.array([c.dfs_hz for c in matched]), window_half=hampel_window, n_sigma=hampel_n_sigma)
    pow_arr = np.array([c.power for c in matched], dtype=np.float64)
    return tof_arr, aoa_arr, dfs_arr, pow_arr
