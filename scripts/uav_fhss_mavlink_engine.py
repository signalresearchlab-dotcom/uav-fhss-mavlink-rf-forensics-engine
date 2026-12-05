#!/usr/bin/env python3
"""
Signal Research Lab — Counter-UAS / UAV FHSS Control-Link & MAVLink v2 Telemetry RF Forensics Engine
Implements:
  1. Wideband 20 MSPS FHSS (400 hops/s, 16 channels) + GFSK MAVLink v2 (0xFD) Downlink Synthesizer.
  2. Blind STFT Waterfall Hop-Sequence & Dwell-Time Tracker + Digital Baseband De-Hopper.
  3. Quadrature GFSK Demodulator & MAVLink v2 (0xFD) CRC-16/MCRF4XX Telemetry Flight-Path Decoder.
"""
from __future__ import annotations
import json, math, struct
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def crc16_mcrf4xx(data: bytes, crc_extra: int = 50) -> int:
    """MAVLink v2 X.25 / MCRF4XX CRC-16 with CRC_EXTRA seed."""
    crc = 0xFFFF
    for b in data + bytes([crc_extra]):
        tmp = b ^ (crc & 0xFF)
        tmp ^= (tmp << 4) & 0xFF
        crc = ((crc >> 8) ^ (tmp << 8) ^ (tmp << 3) ^ (tmp >> 4)) & 0xFFFF
    return crc

def build_mavlink_v2_packet(seq: int, lat_e7: int, lon_e7: int, alt_mm: int, vx_cms: int, hdg_cdeg: int) -> bytes:
    """Construct authentic 26-byte MAVLink v2 (0xFD) GLOBAL_POSITION_INT-style telemetry frame."""
    header = bytes([0xFD, 14, 0, 0, seq & 0xFF, 1, 1, 33, 0, 0])  # magic=0xFD, len=14, sys=1, comp=1, msg=33
    payload = struct.pack("<iiihH", lat_e7, lon_e7, alt_mm, vx_cms, hdg_cdeg)
    crc = crc16_mcrf4xx(header[1:] + payload, crc_extra=104)
    return header + payload + struct.pack("<H", crc)

def run_uav_fhss_forensics() -> dict:
    fs = 20.0e6             # 20.0 MSPS wideband ISM capture
    bit_rate = 250e3        # 250 kbps GFSK telemetry link (80 samples/bit)
    spb = int(fs // bit_rate)
    n_hops = 20             # 20 FHSS hops (1 MAVLink v2 packet per 2.5 ms hop = 50 ms capture)
    hop_dur_s = 0.0025      # 2.5 ms dwell time (400 hops/sec)
    smp_per_hop = int(fs * hop_dur_s)  # 50,000 samples/hop
    n_smp = n_hops * smp_per_hop       # 1,000,000 samples
    rng = np.random.default_rng(2026)

    # 16 Orthogonal Hop Channels across [-7.5 MHz .. +7.5 MHz]
    hop_grid_mhz = np.linspace(-7.5, 7.5, 16)
    hop_seq_idx = [2, 11, 5, 14, 0, 9, 13, 3, 7, 15, 1, 10, 6, 12, 4, 8, 14, 2, 11, 5]
    true_hop_freqs_hz = hop_grid_mhz[hop_seq_idx] * 1e6

    # Synthesize 20 MAVLink v2 frames along a realistic Karachi coastal UAV flight trajectory
    tx_iq = np.zeros(n_smp, dtype=np.complex128)
    all_tx_bits = []
    gt_trajectory = []

    for h_i in range(n_hops):
        lat = int(round((24.8150 + h_i * 0.00045) * 1e7))
        lon = int(round((67.0820 + h_i * 0.00052) * 1e7))
        alt = int(round(120000 + h_i * 3500))  # 120 m -> 186.5 m AGL
        vx = 1850                              # 18.50 m/s groundspeed
        hdg = 4850                             # 48.50 deg NE heading
        gt_trajectory.append({"seq": h_i, "lat": lat / 1e7, "lon": lon / 1e7, "alt_m": alt / 1e3})

        pkt = build_mavlink_v2_packet(h_i, lat, lon, alt, vx, hdg)
        pkt_bits = np.array([int(b) for byte in pkt for b in f"{byte:08b}"], dtype=int)  # 208 bits
        all_tx_bits.append(pkt_bits)

        # Pad hop slot with preamble/idle bits (625 bits total per 2.5 ms hop at 250 kbps)
        guard_pre = np.tile([1, 0], 40)  # 80-bit clock sync preamble
        guard_post = np.zeros(625 - len(guard_pre) - len(pkt_bits), dtype=int)
        hop_bits = np.concatenate([guard_pre, pkt_bits, guard_post])

        # Gaussian-shaped GFSK modulation (h = 0.5, deviation = +/- 62.5 kHz)
        nrz = np.repeat(2.0 * hop_bits - 1.0, spb)
        g_win = np.exp(-0.5 * ((np.arange(41) - 20) / 8.0) ** 2)
        g_win /= np.sum(g_win)
        f_inst = 62.5e3 * np.convolve(nrz, g_win, mode="same")
        ph_bb = 2.0 * np.pi * np.cumsum(f_inst) / fs

        t_hop = np.arange(smp_per_hop) / fs
        fc = true_hop_freqs_hz[h_i]
        tx_iq[h_i * smp_per_hop : (h_i + 1) * smp_per_hop] = np.exp(1j * (ph_bb + 2.0 * np.pi * fc * t_hop))

    all_tx_bits = np.concatenate(all_tx_bits)

    # Add AWGN (+15 dB wideband SNR)
    noise_sigma = math.sqrt(1.0 / (10.0 ** (15.0 / 10.0)) / 2.0)
    rx_iq = tx_iq + noise_sigma * (rng.standard_normal(n_smp) + 1j * rng.standard_normal(n_smp))

    # 2. Blind STFT Hop-Ridge Tracker & Dwell-Time Estimator
    nfft = 512
    step = 500  # 25 us time resolution (100 frames per 2.5 ms hop)
    n_frames = (n_smp - nfft) // step
    stft_db = np.zeros((nfft, n_frames), dtype=float)
    f_axis_mhz = np.fft.fftshift(np.fft.fftfreq(nfft, d=1.0 / fs)) / 1e6
    win = np.hanning(nfft)

    peak_freqs_mhz = np.zeros(n_frames, dtype=float)
    for m in range(n_frames):
        seg = rx_iq[m * step : m * step + nfft] * win
        spec = np.abs(np.fft.fftshift(np.fft.fft(seg))) ** 2
        stft_db[:, m] = 10.0 * np.log10(spec + 1e-12)
        peak_freqs_mhz[m] = f_axis_mhz[int(np.argmax(spec))]

    # Detect hop transitions from instantaneous spectral ridge jumps (> 0.5 MHz)
    hop_edges = [0]
    for m in range(1, n_frames):
        if abs(peak_freqs_mhz[m] - peak_freqs_mhz[m - 1]) > 0.5:
            if (m - hop_edges[-1]) >= 50:
                hop_edges.append(m)
    hop_edges.append(n_frames)

    detected_hops_mhz = []
    dwell_times_ms = []
    dehopped_bb = np.zeros(n_smp, dtype=np.complex128)

    # Low-pass filter (cutoff = 250 kHz) after digital de-hopping
    lpf_len = 61
    idx_lpf = np.arange(lpf_len) - (lpf_len - 1) / 2.0
    lpf = np.sinc(2.0 * 250e3 / fs * idx_lpf) * np.hanning(lpf_len)
    lpf /= np.sum(lpf)

    for k in range(len(hop_edges) - 1):
        f0, f1 = hop_edges[k], hop_edges[k + 1]
        est_fc_mhz = float(np.median(peak_freqs_mhz[f0:f1]))
        detected_hops_mhz.append(round(est_fc_mhz, 3))
        dwell_times_ms.append(round((f1 - f0) * step / fs * 1e3, 3))

        s0 = f0 * step
        s1 = min(n_smp, f1 * step)
        t_seg = np.arange(s1 - s0) / fs
        bb_seg = rx_iq[s0:s1] * np.exp(-1j * 2.0 * np.pi * (est_fc_mhz * 1e6) * t_seg)
        dehopped_bb[s0:s1] = np.convolve(bb_seg, lpf, mode="same")

    # 3. Quadrature GFSK FM Discriminator & MAVLink v2 (0xFD) Packet Parser
    inst_freq = np.diff(np.unwrap(np.angle(dehopped_bb))) * fs / (2.0 * np.pi)
    inst_freq = np.append(inst_freq, inst_freq[-1])

    decoded_packets = []
    recovered_bits_list = []
    for h_i in range(n_hops):
        hop_fm = inst_freq[h_i * smp_per_hop : (h_i + 1) * smp_per_hop]
        # Optimal symbol sampling phase via eye-opening maximization
        best_off, best_eye = 0, -1.0
        for off in range(spb):
            eye = float(np.mean(np.abs(hop_fm[off::spb][:300])))
            if eye > best_eye:
                best_eye, best_off = eye, off
        bits = (hop_fm[best_off::spb] > 0.5 * (float(np.percentile(hop_fm, 15)) + float(np.percentile(hop_fm, 85)))).astype(int)

        # Search for 8-bit MAVLink v2 Magic Header 0xFD (11111101) after preamble
        magic = np.array([1, 1, 1, 1, 1, 1, 0, 1], dtype=int)
        for b_idx in range(70, 95):
            if np.array_equal(bits[b_idx : b_idx + 8], magic) and b_idx + 224 <= len(bits):
                pkt_bits = bits[b_idx : b_idx + 224]
                recovered_bits_list.append(pkt_bits)
                raw_bytes = bytes(int("".join(str(x) for x in pkt_bits[j * 8 : (j + 1) * 8]), 2) for j in range(28))
                calc_crc = crc16_mcrf4xx(raw_bytes[1:26], crc_extra=104)
                rx_crc = struct.unpack("<H", raw_bytes[26:28])[0]
                if calc_crc == rx_crc:
                    lat_e7, lon_e7, alt_mm, vx_cms, hdg_cdeg = struct.unpack("<iiihH", raw_bytes[10:26])
                    decoded_packets.append({
                        "seq": raw_bytes[4],
                        "lat": round(lat_e7 / 1e7, 6),
                        "lon": round(lon_e7 / 1e7, 6),
                        "alt_m": round(alt_mm / 1e3, 2),
                        "speed_ms": round(vx_cms / 100.0, 2),
                        "heading_deg": round(hdg_cdeg / 100.0, 2),
                        "crc_valid": True,
                    })
                break

    bit_errors = int(np.sum(np.concatenate(recovered_bits_list) != all_tx_bits)) if len(recovered_bits_list) == n_hops else -1
    hop_freq_err_khz = float(np.max(np.abs(np.array(detected_hops_mhz[:n_hops]) - hop_grid_mhz[hop_seq_idx])) * 1e3)

    # 4. Generate 4-Panel Counter-UAS / UAV RF Forensics Dashboard
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(2, 2, figsize=(14.5, 9.5), facecolor="#0b1320")
    for ax in axs.flat:
        ax.set_facecolor("#111c2e")
        ax.tick_params(colors="#94a3b8")
        ax.grid(True, linestyle="--", alpha=0.25, color="#64748b")

    # Panel 1: Wideband 20 MSPS FHSS Waterfall Spectrogram
    im = axs[0, 0].imshow(stft_db, aspect="auto", origin="lower",
                          extent=[0, n_smp / fs * 1e3, f_axis_mhz[0], f_axis_mhz[-1]],
                          cmap="inferno", vmin=15, vmax=58)
    axs[0, 0].set_title("1. Wideband 20 MSPS UAV FHSS Waterfall (400 Hops/s, 16 Channels)", color="white", fontsize=10.5)
    axs[0, 0].set_xlabel("Capture Time (ms)", color="#94a3b8")
    axs[0, 0].set_ylabel("Baseband RF Offset (MHz)", color="#94a3b8")
    fig.colorbar(im, ax=axs[0, 0], pad=0.01).ax.tick_params(colors="#94a3b8")

    # Panel 2: Blindly Reconstructed Hop Sequence vs Ground Truth
    axs[0, 1].step(np.arange(1, len(detected_hops_mhz) + 1), detected_hops_mhz, where="mid", color="#38bdf8", lw=1.6, label="Blindly Tracked Hop RF (MHz)")
    axs[0, 1].scatter(np.arange(1, n_hops + 1), hop_grid_mhz[hop_seq_idx], color="#f43f5e", s=26, zorder=5, label="True FHSS Synthesizer Channels")
    axs[0, 1].set_title(f"2. Blind FHSS Hop-Sequence Recovery (Dwell: {np.median(dwell_times_ms):.2f} ms | Max Err: {hop_freq_err_khz:.1f} kHz)", color="white", fontsize=10.2)
    axs[0, 1].set_xlabel("Hop Slot Index (1 – 20)", color="#94a3b8")
    axs[0, 1].set_ylabel("Channel Center Frequency (MHz)", color="#94a3b8")
    axs[0, 1].legend(facecolor="#0b1320", labelcolor="white", fontsize=8.5)
    # Panel 3: De-Hopped GFSK Eye Diagram (250 kbps)
    eye_s = inst_freq[best_off : best_off + 160 * spb].reshape(-1, 2 * spb)
    t_eye_us = np.arange(2 * spb) * (1e6 / fs)
    for row in eye_s[:80]:
        axs[1, 0].plot(t_eye_us, row / 1e3, color="#10b981", alpha=0.2, lw=1.0)
    axs[1, 0].set_title(f"3. Post-De-Hopping 250 kbps GFSK Eye Diagram ({bit_errors} / {len(all_tx_bits)} Bit Errors)", color="white", fontsize=10.5)
    axs[1, 0].set_xlabel("Symbol Window Time (us)", color="#94a3b8")
    axs[1, 0].set_ylabel("FM Discriminator Deviation (kHz)", color="#94a3b8")

    # Panel 4: Decoded MAVLink v2 (0xFD) UAV GPS Flight Trajectory & Climb Profile
    lats = [pkt["lat"] for pkt in decoded_packets]
    lons = [pkt["lon"] for pkt in decoded_packets]
    alts = [pkt["alt_m"] for pkt in decoded_packets]
    sc = axs[1, 1].scatter(lons, lats, c=alts, cmap="viridis", s=48, zorder=4)
    axs[1, 1].plot(lons, lats, color="#38bdf8", lw=1.2, alpha=0.7)
    axs[1, 1].set_title(f"4. Decoded MAVLink v2 (0xFD) UAV GPS Trajectory ({len(decoded_packets)}/{n_hops} CRC-Valid Frames)", color="white", fontsize=10.2)
    axs[1, 1].set_xlabel("Longitude (deg E)", color="#94a3b8")
    axs[1, 1].set_ylabel("Latitude (deg N)", color="#94a3b8")
    cb = fig.colorbar(sc, ax=axs[1, 1], pad=0.01)
    cb.set_label("Altitude AGL (m)", color="#94a3b8")
    cb.ax.tick_params(colors="#94a3b8")

    fig.suptitle("Signal Research Lab — Counter-UAS / UAV FHSS Control-Link & MAVLink v2 RF Forensics", color="white", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    out_png = out_dir / "uav_fhss_mavlink_dashboard.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)

    report = {
        "system": "Counter-UAS / UAV FHSS & MAVLink v2 (0xFD) RF Forensics Engine",
        "sample_rate_hz": fs,
        "hops_detected": len(detected_hops_mhz),
        "median_dwell_time_ms": round(float(np.median(dwell_times_ms)), 3),
        "max_hop_freq_error_khz": round(hop_freq_err_khz, 2),
        "total_mavlink_bits": int(len(all_tx_bits)),
        "bit_errors": bit_errors,
        "mavlink_v2_crc_valid_packets": len(decoded_packets),
        "first_packet": decoded_packets[0] if decoded_packets else None,
        "last_packet": decoded_packets[-1] if decoded_packets else None,
    }
    (out_dir / "uav_fhss_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

if __name__ == "__main__":
    print(json.dumps(run_uav_fhss_forensics(), indent=2))
