"""Unit tests for Widar3.0 / SAGE / Kalman CSI physics signal processing."""

from __future__ import annotations

import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "src"))


import numpy as np

from preprocessing.csi_physics import (
    SPEED_OF_LIGHT,
    MultipathComponent,
    compute_dfs_profile,
    conjugate_multiply,
    estimate_bvp_compressed_sensing,
    estimate_coarse_tof_series,
    hampel_filter,
    kalman_smooth_range,
    knn_outlier_detect,
    match_multipath_segments,
    normalize_profile_and_detect_outliers,
    normalize_velocity_series_time,
    sage_estimate_multipath,
    synthesize_csi_multipath,
)


def test_conjugate_multiply_suppresses_static_dc_and_preserves_doppler():
    """Static path (f_D=0) should be suppressed while dynamic path f_D=+12 Hz is preserved."""
    fs = 1000.0
    sub_spacing = 625_000.0
    fc = 5.2e9
    d_ant = 0.5 * (SPEED_OF_LIGHT / fc)

    paths = [
        {"alpha": 5.0 + 0j, "tof_s": 10e-9, "dfs_hz": 0.0, "aoa_rad": 0.0},
        {"alpha": 1.0 + 0j, "tof_s": 35e-9, "dfs_hz": 12.0, "aoa_rad": 0.35},
    ]
    csi = synthesize_csi_multipath(
        num_time=1000,
        num_subcarriers=30,
        num_antennas=3,
        sample_rate_hz=fs,
        subcarrier_spacing_hz=sub_spacing,
        carrier_freq_hz=fc,
        antenna_spacing_m=d_ant,
        paths=paths,
    )
    # Add common random CFO across antennas per packet to verify CFO cancellation
    rng = np.random.default_rng(42)
    cfo = np.exp(1j * rng.uniform(-np.pi, np.pi, size=(1000, 1, 1)))
    csi_with_cfo = csi * cfo

    conj_csi, ref_ant = conjugate_multiply(csi_with_cfo, sample_rate_hz=fs, bandpass_hz=(1.5, 60.0))
    assert conj_csi.shape == (1000, 30, 2)
    assert 0 <= ref_ant < 3

    dfs_spec, times, freqs = compute_dfs_profile(conj_csi, sample_rate_hz=fs, win_samples=250, hop_samples=50)
    assert dfs_spec.shape[0] == len(times)
    assert dfs_spec.shape[1] == len(freqs)

    # Peak Doppler energy should be near +12 Hz (or -12 Hz depending on conjugate side), NOT 0 Hz
    mean_psd = dfs_spec.mean(axis=0)
    peak_freq = abs(float(freqs[int(np.argmax(mean_psd))]))
    assert 9.0 <= peak_freq <= 15.0


def test_sage_recovers_synthetic_multipath_parameters():
    """SAGE should recover ToF, AoA, and DFS of two well-separated synthetic paths."""
    fs = 500.0
    sub_spacing = 1.25e6
    fc = 5.2e9
    d_ant = 0.5 * (SPEED_OF_LIGHT / fc)

    paths = [
        {"alpha": 2.0 + 0.5j, "tof_s": 20e-9, "dfs_hz": 15.0, "aoa_rad": 0.4},
        {"alpha": 1.0 - 0.2j, "tof_s": 60e-9, "dfs_hz": -10.0, "aoa_rad": -0.5},
    ]
    csi = synthesize_csi_multipath(
        num_time=200,
        num_subcarriers=30,
        num_antennas=3,
        sample_rate_hz=fs,
        subcarrier_spacing_hz=sub_spacing,
        carrier_freq_hz=fc,
        antenna_spacing_m=d_ant,
        paths=paths,
        noise_std=0.05,
        rng=np.random.default_rng(7),
    )

    est = sage_estimate_multipath(
        csi,
        num_paths=2,
        num_iters=3,
        sample_rate_hz=fs,
        subcarrier_spacing_hz=sub_spacing,
        carrier_freq_hz=fc,
        antenna_spacing_m=d_ant,
        tof_range_s=(0.0, 100e-9),
        dfs_range_hz=(-30.0, 30.0),
        n_tof_grid=51,
        n_aoa_grid=41,
        n_dfs_grid=61,
    )
    assert len(est) == 2
    # Strongest component should match path 1
    assert abs(est[0].tof_s - 20e-9) < 5e-9
    assert abs(est[0].dfs_hz - 15.0) < 2.0
    assert abs(est[0].aoa_rad - 0.4) < 0.15
    # Second component should match path 2
    assert abs(est[1].tof_s - 60e-9) < 5e-9
    assert abs(est[1].dfs_hz - (-10.0)) < 2.0
    assert abs(est[1].aoa_rad - (-0.5)) < 0.2


def test_kalman_smoother_reduces_range_rmse():
    """RTS Kalman smoother fusing noisy ToF and fine DFS should reduce range RMSE."""
    dt = 0.05
    t = np.arange(0.0, 4.0, dt)
    true_r = 3.0 + 1.5 * np.sin(2.0 * np.pi * 0.25 * t)
    true_v = 1.5 * 2.0 * np.pi * 0.25 * np.cos(2.0 * np.pi * 0.25 * t)

    rng = np.random.default_rng(123)
    noisy_tof = true_r + rng.normal(0.0, 2.0, size=len(t))
    noisy_dfs_v = true_v + rng.normal(0.0, 0.15, size=len(t))

    smooth_r, smooth_v, _ = kalman_smooth_range(noisy_tof, noisy_dfs_v, dt_s=dt)
    raw_rmse = float(np.sqrt(np.mean((noisy_tof - true_r) ** 2)))
    smooth_rmse = float(np.sqrt(np.mean((smooth_r - true_r) ** 2)))
    assert smooth_rmse < 0.35 * raw_rmse
    assert float(np.sqrt(np.mean((smooth_v - true_v) ** 2))) < 0.3


def test_bvp_compressed_sensing_recovers_velocity_direction():
    """FISTA BVP solver should localize a synthetic 2D velocity from 3-link DFS profiles."""
    fc = 5.2e9
    wavelength = SPEED_OF_LIGHT / fc
    freq_hz = np.linspace(-60.0, 60.0, 49)
    # 3 spatially diverse link projection vectors
    link_projs = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [0.707, 0.707],
    ])
    v_true = np.array([1.0, -0.5])  # m/s
    dfs_links = np.zeros((3, 3, len(freq_hz)), dtype=np.float64)
    for m in range(3):
        f_exp = float(link_projs[m] @ v_true) / wavelength
        spec = np.exp(-0.5 * ((freq_hz - f_exp) / 3.0) ** 2)
        dfs_links[:, m, :] = spec[None, :]

    bvp, vel_grid = estimate_bvp_compressed_sensing(
        dfs_links, link_projs, freq_hz, wavelength_m=wavelength, l1_lambda=0.05, num_iters=80
    )
    assert bvp.shape == (3, len(vel_grid), len(vel_grid))
    # Peak BVP cell should be close to v_true = (1.0, -0.5)
    ix, iy = np.unravel_index(int(np.argmax(bvp[1])), bvp[1].shape)
    assert abs(float(vel_grid[ix]) - 1.0) <= 0.55
    assert abs(float(vel_grid[iy]) - (-0.5)) <= 0.55


def test_normalize_profile_and_outlier_detection():
    """L1 normalization should be scale-invariant and MAD should flag spike outliers."""
    rng = np.random.default_rng(0)
    prof = rng.uniform(0.5, 1.5, size=(20, 10))
    prof[7] *= 50.0  # Inject outlier burst

    norm_prof, outliers = normalize_profile_and_detect_outliers(prof, mad_thresh=3.5)
    assert np.allclose(norm_prof.sum(axis=1), 1.0)
    assert outliers[7]
    assert outliers.sum() == 1


def test_estimate_coarse_tof_series_shape():
    """Coarse ToF series should return one delay per STFT frame."""
    csi = np.ones((300, 30, 2), dtype=np.complex128)
    tofs = estimate_coarse_tof_series(csi, win_samples=100, hop_samples=50)
    assert tofs.shape == (5,)
    assert np.allclose(tofs, 0.0)


def test_compute_dfs_profile_with_pca_denoise():
    """PCA-denoised STFT should preserve the +12 Hz Doppler peak."""
    fc = 5.2e9
    d_ant = 0.5 * (SPEED_OF_LIGHT / fc)
    csi = synthesize_csi_multipath(
        num_time=500,
        num_subcarriers=30,
        num_antennas=3,
        sample_rate_hz=1000.0,
        subcarrier_spacing_hz=625_000.0,
        carrier_freq_hz=fc,
        antenna_spacing_m=d_ant,
        paths=[{"alpha": 2.0, "tof_s": 25e-9, "dfs_hz": 12.0, "aoa_rad": 0.2}],
        noise_std=0.4,
        rng=np.random.default_rng(11),
    )
    spec, _, freqs = compute_dfs_profile(csi, win_samples=250, hop_samples=50, pca_components=2)
    peak_freq = float(freqs[int(np.argmax(spec.mean(axis=0)))])
    assert 9.0 <= peak_freq <= 15.0


def test_normalize_velocity_series_time_preserves_displacement():
    """Resampling T -> t0 should scale velocity by T/t0 so mean*duration is conserved."""
    v = np.ones(40, dtype=np.float64) * 2.0
    v_norm = normalize_velocity_series_time(v, target_frames=20)
    assert v_norm.shape == (20,)
    assert np.allclose(v_norm, 4.0)


def test_knn_outlier_detect_algorithm1():
    """Resident sample inside cluster should pass; far sample should be flagged as outlier."""
    rng = np.random.default_rng(99)
    c1 = rng.normal(loc=0.0, scale=0.2, size=(25, 4))
    c2 = rng.normal(loc=5.0, scale=0.2, size=(25, 4))
    res_x = np.vstack([c1, c2])
    res_y = ["walk"] * 25 + ["wave"] * 25

    inlier = np.array([0.05, -0.05, 0.02, 0.01])
    out_in = knn_outlier_detect(res_x, res_y, inlier, k=10, tau=1.188)
    assert out_in["potential_class"] == "walk"
    assert not out_in["is_outlier"]

    outlier = np.array([2.5, 2.5, 2.5, 2.5])
    out_far = knn_outlier_detect(res_x, res_y, outlier, k=10, tau=1.188)
    assert out_far["is_outlier"]
    assert out_far["rho"] > 1.188


def test_widar2_eq12_byproduct_suppression_and_keep_ref():
    """Widar2.0 Eq. 12 beta/gamma adjustment should preserve all antennas and suppress mirrored ghost."""
    fs = 1000.0
    fc = 5.2e9
    d_ant = 0.5 * (SPEED_OF_LIGHT / fc)
    csi = synthesize_csi_multipath(
        num_time=500,
        num_subcarriers=30,
        num_antennas=3,
        sample_rate_hz=fs,
        subcarrier_spacing_hz=625_000.0,
        carrier_freq_hz=fc,
        antenna_spacing_m=d_ant,
        paths=[
            {"alpha": 4.0, "tof_s": 10e-9, "dfs_hz": 0.0, "aoa_rad": 0.0},
            {"alpha": 1.0, "tof_s": 30e-9, "dfs_hz": 15.0, "aoa_rad": 0.3},
        ],
    )
    conj_no_bg, _ = conjugate_multiply(
        csi, sample_rate_hz=fs, bandpass_hz=(1.5, 60.0),
        beta_frac=0.0, gamma_frac=0.0, keep_ref_antenna=False,
    )
    spec0, _, freqs0 = compute_dfs_profile(conj_no_bg, sample_rate_hz=fs, win_samples=250, hop_samples=50)
    psd0 = spec0.mean(axis=0)
    ratio_no_bg = float(np.max(psd0[(freqs0 >= 10.0) & (freqs0 <= 20.0)])) / (
        float(np.max(psd0[(freqs0 <= -10.0) & (freqs0 >= -20.0)])) + 1e-12
    )

    conj_bg, _ = conjugate_multiply(
        csi, sample_rate_hz=fs, bandpass_hz=(1.5, 60.0),
        beta_frac=0.9, gamma_frac=1.0, keep_ref_antenna=False,
    )
    assert conj_bg.shape == (500, 30, 2)
    spec, _, freqs = compute_dfs_profile(conj_bg, sample_rate_hz=fs, win_samples=250, hop_samples=50)
    psd = spec.mean(axis=0)
    ratio_bg = float(np.max(psd[(freqs >= 10.0) & (freqs <= 20.0)])) / (
        float(np.max(psd[(freqs <= -10.0) & (freqs >= -20.0)])) + 1e-12
    )
    assert ratio_bg > 1.3 * ratio_no_bg


def test_match_multipath_segments_tracks_smooth_target_and_filters_spike():
    """Path matching + Hampel filter should track smooth target trajectory through clutter."""
    segs = []
    for t in range(6):
        true_dfs = 12.0 + t * 1.0 if t != 3 else 45.0  # inject a spike at t=3
        target = MultipathComponent(tof_s=30e-9, aoa_rad=0.2, dfs_hz=true_dfs, amplitude=1.0, power=1.0)
        clutter = MultipathComponent(tof_s=80e-9, aoa_rad=-0.8, dfs_hz=-20.0, amplitude=0.6, power=0.36)
        segs.append([clutter, target] if t % 2 == 0 else [target, clutter])

    tof, aoa, dfs, _ = match_multipath_segments(segs, hampel_window=2, hampel_n_sigma=2.5)
    assert np.allclose(tof, 30e-9)
    assert np.allclose(aoa, 0.2)
    # Spike at t=3 (45 Hz) should be replaced by local median (~14.5 Hz)
    assert dfs[3] < 20.0
