---
theme: tokyo-night
---

# WiMANS: Wi-Fi Sensing with LLMs

**Detecting People and Activities Using Wi-Fi Signals**

- **Dataset:** WiMANS (`11,286` Wi-Fi recordings)
- **Method:** RF Signal Physics + LLM Reasoning
- **Testing:** Unseen Rooms & Users (No Data Leakage)
- **Date:** December 4, 2026

---

# 1. Goal

- Sense **if a person is in the room**, **how many people**, and **what they do**
- Uses only standard **Wi-Fi signals** — no cameras, no wearables
- Combines **physics-based signal cleaning** with **LLM classification**

---

# 2. Dataset (WiMANS)

- **11,286 recordings** across 3 rooms (`2.4 GHz` & `5 GHz`)
- **Person present (`1–5` users):** `10,692` (`94.7%`)
- **Empty room (`0` users):** `594` (`5.3%`)
- **Split:** `9,009` train / `2,277` unseen test

---

# 3. How We Clean the Wi-Fi Signal

Raw Wi-Fi signals are noisy. We extract clean motion features in 4 steps:

1. **Phase Velocity:** Measures how fast signal phase changes across antennas
2. **Noise Removal:** Removes static wall/furniture reflections (Widar2.0)
3. **Speed Spectrum (DFS):** Tracks movement speed over time (Widar3.0)
4. **Smoothing:** Combines delay and speed for a smooth motion track

---

# 4. Results on Unseen Test Data

| Task | Method | Samples | Accuracy |
|---|---|---:|---:|
| **Is someone in the room?** | **V0** (Phase Velocity) | 60 | **98.33%** |
| **Is someone in the room?** | **V0** (All Empty + Occupied) | 198 | **96.97%** |
| **How many people?** (`0`, `1`, `2+`) | **User Count V1** | 90 | **80.00%** |
| **Broad activity** (3 groups) | **Coarse V1** | 45 | 51.11% |
| **Exact activity** (9 classes) | **V9 – V12** | 45 | 13.3% – 17.8% |

---

# 5. Why Presence Detection Works (97%–98%)

- **Empty room:** Signal phase stays almost flat (`phase_vel_rms` $\approx 0.25$)
- **Person present:** Body motion & breathing change phase (`phase_vel_rms` $\approx 0.61$)
- Removing noisy room-specific features raised accuracy from **51.7%** to **98.3%**
- On 198 unseen samples: **95/99** detected, only **2** false alarms

---

# 6. Why 9-Class Activity Is Hard (13%–18%)

- **Too few examples:** Only `5` training samples per activity
- **Lost detail:** Turning 3-second signals into single summary numbers loses motion shape
- **New rooms & people:** Signals change across different rooms and users

---

# 7. Limitations

- **Single Wi-Fi link:** Cannot track full 2D movement direction (needs 3+ receivers)
- **Empty-room test band:** All `99` unseen empty samples are `2.4 GHz` only
- **Summary inputs:** LLMs saw summary numbers, not full time-frequency images
- **Hardware gain jumps:** Receiver auto-gain still adds noise

---

# 8. Conclusion & References

- **Presence (`96.97%`–`98.33%`)** and **User Count (`80.00%`)** work reliably on unseen rooms
- **Fine activity (`13%`–`18%`)** needs sequence models (like CNN-GRU) trained on full data

**References:**
- **Widar2.0:** Qian et al., *ACM MobiSys*, 2018
- **Widar3.0:** Zhang et al., *IEEE TPAMI*, 2022
- **WiMANS:** *arXiv:2402.09430*, 2024
- **Wi-Chat:** Zhang et al., *ALOHA Lab (UH Manoa & USF)*
- **CARM:** Wang et al., *ACM MobiCom*, 2015
