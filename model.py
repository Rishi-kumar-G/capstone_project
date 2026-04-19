import warnings
warnings.filterwarnings("ignore")

import serial
from serial.serialutil import SerialException
import numpy as np
import joblib
import tensorflow as tf
import time
import csv
import os
import math

tflite = tf.lite

# Crop probability display controls
# - AGRI_CROP_PROB_MODE: 'auto' | 'softmax' | 'raw' (default: softmax)
# - AGRI_CROP_TEMPERATURE: float > 0 (default: 1.0)
CROP_PROB_MODE = os.getenv("AGRI_CROP_PROB_MODE", "softmax").lower()
try:
    CROP_TEMPERATURE = float(os.getenv("AGRI_CROP_TEMPERATURE", "1.0"))
except ValueError:
    CROP_TEMPERATURE = 1.0

# Top-k crops to show/log (default: 3)
try:
    CROP_TOPK = int(os.getenv("AGRI_CROP_TOPK", "3"))
except ValueError:
    CROP_TOPK = 3
if CROP_TOPK < 1:
    CROP_TOPK = 1

# Heuristic probability (stable top-3) controls
# - AGRI_HEURISTIC_SPREAD: float > 0 (default: 1.0). Smaller => more peaked.
try:
    HEURISTIC_SPREAD = float(os.getenv("AGRI_HEURISTIC_SPREAD", "1.0"))
except ValueError:
    HEURISTIC_SPREAD = 1.0

# Optional smoothing to avoid apparent "hard cutoffs" in printed percentages.
# This does NOT change the ranking; it only makes the displayed distribution less brittle.
# - AGRI_TOPK_SMOOTH_EPS: epsilon in [0, 0.2] (default: 0.02)
try:
    TOPK_SMOOTH_EPS = float(os.getenv("AGRI_TOPK_SMOOTH_EPS", "0.02"))
except ValueError:
    TOPK_SMOOTH_EPS = 0.02

# Optional display-only smoothing over the FULL probability vector.
# This helps ensure you don't see 'all zeros' outside top-k due to rounding,
# while keeping the ranking essentially unchanged.
# p' = (1-eps)*p + eps*(1/C)
# - AGRI_CROP_DISPLAY_EPS: epsilon in [0, 0.1] (default: 0.0)
try:
    CROP_DISPLAY_EPS = float(os.getenv("AGRI_CROP_DISPLAY_EPS", "0.0"))
except ValueError:
    CROP_DISPLAY_EPS = 0.0


def _softmax(x: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if temperature <= 0:
        temperature = 1.0
    x = x / float(temperature)
    x = x - np.max(x)
    e = np.exp(x)
    return e / np.sum(e)


def _apply_display_smoothing(p: np.ndarray, eps: float) -> np.ndarray:
    v = np.asarray(p, dtype=np.float64).reshape(-1)
    if v.size == 0:
        return v
    eps_f = float(eps)
    if not (0.0 < eps_f <= 0.1):
        return v
    c = float(v.size)
    v2 = (1.0 - eps_f) * v + eps_f * (1.0 / c)
    s = float(np.sum(v2))
    if s <= 0:
        return v
    return v2 / s


def _normalize_crop_scores(scores: np.ndarray) -> np.ndarray:
    s = np.asarray(scores).reshape(-1)
    if CROP_PROB_MODE not in {"auto", "softmax", "raw"}:
        return s
    if CROP_PROB_MODE == "raw":
        return s
    if CROP_PROB_MODE == "softmax":
        return _softmax(s, temperature=CROP_TEMPERATURE)

    # auto
    looks_like_prob = (
        np.all(s >= 0.0)
        and np.all(s <= 1.0)
        and abs(float(np.sum(s)) - 1.0) < 1e-3
    )
    if looks_like_prob and CROP_TEMPERATURE == 1.0:
        return s
    return _softmax(s, temperature=CROP_TEMPERATURE)


def _format_topk_raw_with_margin(raw_scores: np.ndarray, topk_idx: np.ndarray, label_encoder) -> str:
    raw = np.asarray(raw_scores).reshape(-1)
    if raw.size == 0:
        return ""
    best = float(raw[int(topk_idx[0])]) if len(topk_idx) else 0.0
    parts = []
    for i in topk_idx:
        i = int(i)
        label = label_encoder.inverse_transform([i])[0]
        score = float(raw[i])
        parts.append(f"{label} (raw={score:.6f}, Δ={best - score:.6f})")
    return ", ".join(parts)


def _heuristic_topk_prob_str(raw_scores: np.ndarray, topk_idx: np.ndarray, label_encoder, spread: float) -> str:
    """Heuristic probability string for top-k using margin-based weights.

    w = exp(-(best - score) / spread); p = w / sum(w)

    This is intended for a stable UI-friendly distribution even when model outputs
    are saturated (near one-hot).
    """
    raw = np.asarray(raw_scores, dtype=np.float64).reshape(-1)
    if raw.size == 0 or len(topk_idx) == 0:
        return ""
    if spread <= 0:
        spread = 1.0

    best = float(raw[int(topk_idx[0])])
    margins = np.array([best - float(raw[int(i)]) for i in topk_idx], dtype=np.float64)
    w = np.exp(-margins / float(spread))
    w = np.maximum(w, 1e-12)
    p = w / np.sum(w)

    # Smooth the displayed top-k distribution a bit to avoid 100/0/0 readouts.
    # p' = (1-eps)*p + eps*(1/k)
    eps = float(TOPK_SMOOTH_EPS)
    if not (0.0 <= eps <= 0.2):
        eps = 0.0
    if eps > 0.0:
        k = float(len(topk_idx))
        p = (1.0 - eps) * p + eps * (1.0 / k)

    parts = []
    for j, i in enumerate(topk_idx):
        i = int(i)
        label = label_encoder.inverse_transform([i])[0]
        pct = float(p[j]) * 100.0
        # Avoid rounding tiny non-zero values to 0.0%
        if 0.0 < pct < 0.1:
            parts.append(f"{label} ({pct:.3f}%)")
        else:
            parts.append(f"{label} ({pct:.1f}%)")
    return ", ".join(parts)

CSV_FILE = "soil_ml_log.csv"

# ================= CREATE CSV HEADER =================
if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Timestamp",
            "Temperature_C",
            "Moisture_Percent",
            "pH",
            "EC",
            "Nitrogen",
            "Phosphorus",
            "Potassium",
            "Soil_Quality",
            "Recommended_Crop",
            "Top3_Crops",
            "Top3_Crops_Raw",
            "Top3_Crops_Heuristic"
        ])


# ================= LOAD ML FILES =================
crop_scaler = joblib.load("crop_scaler.pkl")
crop_le = joblib.load("crop_label_encoder.pkl")

soil_scaler = joblib.load("soil_scaler.pkl")
soil_le = joblib.load("soil_label_encoder.pkl")

crop_int = tflite.Interpreter("crop_model.tflite")
crop_int.allocate_tensors()

soil_int = tflite.Interpreter("soil_model.tflite")
soil_int.allocate_tensors()


def run_tflite(interpreter, data):
    input_index = interpreter.get_input_details()[0]["index"]
    output_index = interpreter.get_output_details()[0]["index"]

    interpreter.set_tensor(input_index, data.astype(np.float32))
    interpreter.invoke()

    return interpreter.get_tensor(output_index)


# ================= SERIAL =================
try:
    ser = serial.Serial("/dev/ttyS0", 4800, timeout=1)
except (PermissionError, SerialException) as e:
    print("\nERROR: Couldn't open serial port /dev/ttyS0.")
    print(f"Details: {e}")
    print("\nFix options:")
    print("  1) Ensure the device exists and is correct (often /dev/ttyUSB0 or /dev/ttyAMA0)")
    print("  2) Add your user to the 'dialout' group and re-login")
    print("  3) Or run with elevated permissions (not recommended for daily use)")
    raise SystemExit(1)

request = bytes([1, 0x03, 0x00, 0x00, 0x00, 0x07, 0x04, 0x08])

print("\n========== SMART SOIL ANALYSIS SYSTEM ==========\n")

# ===== TABLE HEADER =====
header = (
    "| {0:<19} | {1:^6} | {2:^8} | {3:^4} | {4:^5} | {5:^12} | {6:^12} | {7:^26} |"
    .format("Timestamp", "Temp", "Moisture", "pH", "EC", "Soil Quality", "Best Crop", "Top 3 Crops")
)

line = "-" * len(header)

print(line)
print(header)
print(line)


while True:
    try:
        ser.reset_input_buffer()
        ser.write(request)
        ser.flush()
        time.sleep(0.1)

        response = ser.read(19)

        if len(response) != 19:
            print("Sensor read failed")
            continue

        # ===== PARSE SENSOR =====
        moisture = ((response[3] << 8) | response[4]) / 10
        temperature = ((response[5] << 8) | response[6]) / 10
        ec = (response[7] << 8) | response[8]
        ph = ((response[9] << 8) | response[10]) / 10
        nitrogen = (response[11] << 8) | response[12]
        phosphorus = (response[13] << 8) | response[14]
        potassium = (response[15] << 8) | response[16]

        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")

        # ===== SOIL ML =====
        soil_features = np.array([[temperature, moisture, ec, ph, nitrogen, phosphorus, potassium]])
        soil_scaled = soil_scaler.transform(soil_features)
        soil_pred = run_tflite(soil_int, soil_scaled)
        soil_label = soil_le.inverse_transform([np.argmax(soil_pred)])[0]

        # ===== CROP ML =====
        humidity = 60
        crop_features = np.array([[nitrogen, phosphorus, potassium, temperature, humidity, ph]])
        crop_scaled = crop_scaler.transform(crop_features)
        crop_pred = run_tflite(crop_int, crop_scaled)

        # Top-k crop recommendations (with probability-like scores)
        crop_scores_raw = np.asarray(crop_pred).reshape(-1)
        crop_scores = _normalize_crop_scores(crop_scores_raw)
        # Display-only smoothing over FULL distribution (optional)
        crop_scores = _apply_display_smoothing(crop_scores, CROP_DISPLAY_EPS)

        # Indices for display:
        # - raw top-k shows separations/margins (often more stable/meaningful)
        # - prob top-k shows probability-like scores
        k = min(int(CROP_TOPK), int(crop_scores_raw.size))
        top3_idx_raw = np.argsort(crop_scores_raw)[-k:][::-1]
        top3_idx = np.argsort(crop_scores)[-k:][::-1]
        top3_labels = crop_le.inverse_transform(top3_idx)
        crop_label = top3_labels[0]

        # Human-readable representation for printing/logging.
        # If normalized scores are in [0, 1], treat as probabilities.
        top3_parts = []
        for i in top3_idx:
            label = crop_le.inverse_transform([int(i)])[0]
            score = float(crop_scores[int(i)])
            if 0.0 <= score <= 1.0:
                top3_parts.append(f"{label} ({score*100:.1f}%)")
            else:
                top3_parts.append(f"{label} ({score:.3f})")
        top3_str = ", ".join(top3_parts)

        top3_raw_str = _format_topk_raw_with_margin(crop_scores_raw, top3_idx_raw, crop_le)
        top3_heur_str = _heuristic_topk_prob_str(crop_scores_raw, top3_idx_raw, crop_le, HEURISTIC_SPREAD)

        # ===== TERMINAL TABLE OUTPUT =====
        print(
            "| {0:<19} | {1:^6.1f} | {2:^8.1f} | {3:^4.1f} | {4:^5} | {5:^12} | {6:^12} | {7:<26} |"
            .format(timestamp, temperature, moisture, ph, ec, soil_label, crop_label, top3_str[:26])
        )

        # Extra detail line (keeps the table compact, but still gives you interpretable top-k)
        print(f"  Top{k}_prob(mode={CROP_PROB_MODE},T={CROP_TEMPERATURE:g}): {top3_str}")
        print(f"  Top{k}_raw: {top3_raw_str}")
        print(f"  Top{k}_heuristic(spread={HEURISTIC_SPREAD:g}): {top3_heur_str}")

        # ===== CSV LOGGING =====
        with open(CSV_FILE, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                timestamp,
                temperature,
                moisture,
                ph,
                ec,
                nitrogen,
                phosphorus,
                potassium,
                soil_label,
                crop_label,
                top3_str,
                top3_raw_str,
                top3_heur_str
            ])

    except Exception as e:
        print("Error:", e)

    time.sleep(2)
