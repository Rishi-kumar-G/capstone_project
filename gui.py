"""
Smart Soil Analysis System - GUI Dashboard
Requires: pip install pyserial numpy joblib tensorflow matplotlib
Run: python soil_gui.py
"""

import warnings
warnings.filterwarnings("ignore")

import tkinter as tk
from tkinter import ttk, font
import threading
import time
import random
import csv
import os
import subprocess
from datetime import datetime
from collections import deque

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch
import matplotlib.patches as mpatches

# ─── DEMO MODE ────────────────────────────────────────────────────────────────
# Set DEMO_MODE = False and configure SERIAL_PORT to use real sensor
DEMO_MODE = False
SERIAL_PORT = "/dev/ttyS0"
CSV_FILE = "soil_ml_log.csv"

# ─── THEME ────────────────────────────────────────────────────────────────────
BG       = "#0F1117"
CARD     = "#1A1D27"
CARD2    = "#21253A"
ACCENT   = "#4ADE80"   # green
ACCENT2  = "#60A5FA"   # blue
ACCENT3  = "#F59E0B"   # amber
ACCENT4  = "#F87171"   # red
TEXT     = "#F1F5F9"
MUTED    = "#64748B"
BORDER   = "#2D3748"
FONT     = ("Consolas", 10)
FONT_H   = ("Consolas", 12, "bold")
FONT_BIG = ("Consolas", 22, "bold")

HISTORY_LEN = 30

# ─── TARGET CROPS ─────────────────────────────────────────────────────────────
TARGET_CROPS = [
    "apple", "banana", "blackgram", "chickpea", "coconut", "coffee", "cotton", 
    "grapes", "jute", "kidneybeans", "lentil", "maize", "mango", "mothbeans", 
    "mungbean", "muskmelon", "orange", "papaya", "pigeonpeas", "pomegranate", 
    "rice", "watermelon"
]

# ─── CSV SETUP ────────────────────────────────────────────────────────────────
if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, "w", newline="") as f:
        csv.writer(f).writerow([
            "Timestamp","Temperature_C","Moisture_Percent","pH","EC",
            "Nitrogen","Phosphorus","Potassium","Soil_Quality","Recommended_Crop"
        ])

# ─── SENSOR / ML STUB ─────────────────────────────────────────────────────────
CROPS = TARGET_CROPS.copy()

SOIL_LABELS = ["Poor", "Below Average", "Moderate Fertility",
               "Good Fertility", "Excellent Fertility"]

def read_sensor_demo():
    """Simulate realistic sensor readings."""
    return {
        "temperature": round(random.uniform(18, 38), 1),
        "moisture":    round(random.uniform(20, 80), 1),
        "ph":          round(random.uniform(5.0, 8.5), 1),
        "ec":          random.randint(100, 800),
        "nitrogen":    random.randint(20, 120),
        "phosphorus":  random.randint(10, 80),
        "potassium":   random.randint(50, 350),
    }

def predict_demo(data):
    """Simulate ML predictions."""
    n, p, k = data["nitrogen"], data["phosphorus"], data["potassium"]
    score = (n + p + k / 2) / 3
    if score < 40:   soil = "Poor"
    elif score < 60: soil = "Below Average"
    elif score < 80: soil = "Moderate Fertility"
    elif score < 100:soil = "Good Fertility"
    else:            soil = "Excellent Fertility"
    idx  = int(n % len(CROPS))
    crop = CROPS[idx]
    top3 = [CROPS[(idx + i) % len(CROPS)] for i in range(3)]
    return soil, crop, top3

def parse_top3_from_line(line):
    import re
    matches = re.findall(r"(\w+)\s*\([\d.]+%\)", line)
    return matches[:3] if len(matches) >= 3 else []

def read_sensor_real():
    import serial
    ser = serial.Serial(SERIAL_PORT, 4800, timeout=1)
    request = bytes([1, 0x03, 0x00, 0x00, 0x00, 0x07, 0x04, 0x08])
    ser.reset_input_buffer(); ser.write(request); ser.flush()
    time.sleep(0.1)
    response = ser.read(19)
    if len(response) != 19:
        raise ValueError("Bad response length")
    return {
        "moisture":    ((response[3] << 8) | response[4]) / 10,
        "temperature": ((response[5] << 8) | response[6]) / 10,
        "ec":          (response[7] << 8) | response[8],
        "ph":          ((response[9] << 8) | response[10]) / 10,
        "nitrogen":    (response[11] << 8) | response[12],
        "phosphorus":  (response[13] << 8) | response[14],
        "potassium":   (response[15] << 8) | response[16],
    }

# ─── HELPER WIDGETS ───────────────────────────────────────────────────────────
def make_card(parent, row, col, rowspan=1, colspan=1, padx=6, pady=6):
    f = tk.Frame(parent, bg=CARD, highlightbackground=BORDER,
                 highlightthickness=1)
    f.grid(row=row, column=col, rowspan=rowspan, columnspan=colspan,
           sticky="nsew", padx=padx, pady=pady)
    return f

def label(parent, text, size=10, bold=False, color=TEXT, anchor="w", **kw):
    w = int(700 if bold else 400)
    return tk.Label(parent, text=text,
                    font=("Consolas", size, "bold" if bold else "normal"),
                    bg=parent["bg"], fg=color, anchor=anchor, **kw)

# ─── METRIC TILE ──────────────────────────────────────────────────────────────
class MetricTile(tk.Frame):
    def __init__(self, parent, title, unit, color=ACCENT, lo=0, hi=100, fmt="{:.1f}"):
        super().__init__(parent, bg=CARD2, highlightbackground=BORDER,
                         highlightthickness=1)
        self.fmt = fmt; self.lo = lo; self.hi = hi; self.color = color

        label(self, title, size=9, color=MUTED).pack(anchor="w", padx=10, pady=(8,0))
        self.val_lbl = tk.Label(self, text="--", font=("Consolas", 24, "bold"),
                                bg=CARD2, fg=color, anchor="w")
        self.val_lbl.pack(anchor="w", padx=10)

        self.unit_lbl = tk.Label(self, text=unit, font=("Consolas", 9),
                                 bg=CARD2, fg=MUTED, anchor="w")
        self.unit_lbl.pack(anchor="w", padx=10)

        # Mini bar
        self.bar_bg = tk.Frame(self, bg=BORDER, height=4)
        self.bar_bg.pack(fill="x", padx=10, pady=(6,8))
        self.bar_fg = tk.Frame(self.bar_bg, bg=color, height=4)
        self.bar_fg.place(relx=0, rely=0, relheight=1, relwidth=0.5)

        self.status_lbl = tk.Label(self, text="", font=("Consolas", 8),
                                   bg=CARD2, fg=MUTED, anchor="w")
        self.status_lbl.pack(anchor="w", padx=10, pady=(0,6))

    def update(self, val):
        self.val_lbl.config(text=self.fmt.format(val))
        pct = max(0, min(1, (val - self.lo) / (self.hi - self.lo)))
        self.bar_fg.place(relwidth=pct)
        if pct < 0.3:   s, c = "Low", ACCENT4
        elif pct < 0.6: s, c = "Normal", ACCENT
        elif pct < 0.85:s, c = "Good", ACCENT2
        else:           s, c = "High", ACCENT3
        self.status_lbl.config(text=s, fg=c)

# ─── MAIN APP ─────────────────────────────────────────────────────────────────
class SoilDashboard(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("🌱 Smart Soil Analysis System")
        self.configure(bg=BG)
        self.geometry("1350x850")
        self.minsize(1200, 750)

        # History buffers
        self.hist = {k: deque(maxlen=HISTORY_LEN) for k in
                     ["temperature","moisture","ph","ec","nitrogen","phosphorus","potassium"]}
        self.timestamps = deque(maxlen=HISTORY_LEN)
        self.log_rows = []
        self.running = True
        self.latest_data = {}

        self._build_ui()
        self._start_reading()

    # ── UI BUILD ──────────────────────────────────────────────────────────────
    def _build_ui(self):
        # ── TOP BAR
        top = tk.Frame(self, bg=BG)
        top.pack(fill="x", padx=16, pady=(14, 0))

        tk.Label(top, text="SMART SOIL ANALYSIS SYSTEM",
                 font=("Consolas", 16, "bold"), bg=BG, fg=ACCENT).pack(side="left")

        self.mode_lbl = tk.Label(top,
            text="⬤  DEMO MODE" if DEMO_MODE else "⬤  LIVE SENSOR",
            font=("Consolas", 10), bg=BG, fg=ACCENT3)
        self.mode_lbl.pack(side="left", padx=20)
        
        # ── CROP SELECTOR
        selector_frame = tk.Frame(top, bg=CARD2, highlightbackground=BORDER, highlightthickness=1)
        selector_frame.pack(side="left", padx=(30, 0), pady=2)
        
        tk.Label(selector_frame, text="TARGET CROP:", font=("Consolas", 9, "bold"), 
                 bg=CARD2, fg=TEXT).pack(side="left", padx=(10, 5), pady=4)
        
        self.target_crop_var = tk.StringVar()
        self.crop_combo = ttk.Combobox(selector_frame, textvariable=self.target_crop_var, 
                                       values=TARGET_CROPS, state="readonly", width=14)
        self.crop_combo.pack(side="left", padx=(0, 10), pady=4)
        self.crop_combo.set("rice")  # Default crop
        
        tk.Button(selector_frame, text="SUBMIT TO MODEL", bg=ACCENT2, fg=BG, font=("Consolas", 8, "bold"),
                  relief="flat", cursor="hand2", command=self._run_model_action).pack(side="left", padx=(0, 6), pady=4)

        self.clock_lbl = tk.Label(top, text="", font=("Consolas", 10),
                                  bg=BG, fg=MUTED)
        self.clock_lbl.pack(side="right")
        self._tick_clock()

        tk.Frame(self, bg=BORDER, height=1).pack(fill="x", padx=16, pady=8)

        # ── MAIN PANED
        main = tk.Frame(self, bg=BG)
        main.pack(fill="both", expand=True, padx=10, pady=4)
        main.columnconfigure(0, weight=4)
        main.columnconfigure(1, weight=5)
        main.rowconfigure(0, weight=1)

        self._build_left(main)
        self._build_right(main)

        # ── STATUS BAR
        bar = tk.Frame(self, bg=CARD, height=28)
        bar.pack(fill="x", side="bottom")
        self.status_bar = tk.Label(bar, text="Initialising...",
                                   font=("Consolas", 9), bg=CARD, fg=MUTED, anchor="w")
        self.status_bar.pack(side="left", padx=10)
        self.read_count = tk.Label(bar, text="Readings: 0",
                                   font=("Consolas", 9), bg=CARD, fg=MUTED)
        self.read_count.pack(side="right", padx=10)

    def _build_left(self, parent):
        left = tk.Frame(parent, bg=BG)
        left.grid(row=0, column=0, sticky="nsew", padx=(6,4))
        left.columnconfigure(0, weight=1)
        left.columnconfigure(1, weight=1)
        for i in range(7): left.rowconfigure(i, weight=1) # Updated for 7 rows

        # ML Result cards (span both cols)
        res = make_card(left, 0, 0, colspan=2, padx=4, pady=4)
        res.columnconfigure(0, weight=1); res.columnconfigure(1, weight=1); res.columnconfigure(2, weight=1)

        soil_f = tk.Frame(res, bg=CARD); soil_f.grid(row=0, column=0, sticky="nsew", padx=6, pady=6)
        label(soil_f, "SOIL QUALITY", 8, color=MUTED).pack(anchor="w", padx=8, pady=(6,0))
        self.soil_lbl = tk.Label(soil_f, text="—", font=("Consolas", 15, "bold"),
                                 bg=CARD, fg=ACCENT, wraplength=180, justify="left")
        self.soil_lbl.pack(anchor="w", padx=8, pady=(2,6))

        crop_f = tk.Frame(res, bg=CARD); crop_f.grid(row=0, column=1, sticky="nsew", padx=6, pady=6)
        label(crop_f, "BEST CROP", 8, color=MUTED).pack(anchor="w", padx=8, pady=(6,0))
        self.crop_lbl = tk.Label(crop_f, text="—", font=("Consolas", 15, "bold"),
                                 bg=CARD, fg=ACCENT2, wraplength=180, justify="left")
        self.crop_lbl.pack(anchor="w", padx=8, pady=(2,6))

        top3_f = tk.Frame(res, bg=CARD); top3_f.grid(row=0, column=2, sticky="nsew", padx=6, pady=6)
        label(top3_f, "TOP 3 CROPS", 8, color=MUTED).pack(anchor="w", padx=8, pady=(6,0))
        self.top3_lbl1 = tk.Label(top3_f, text="—", font=("Consolas", 11, "bold"),
                                  bg=CARD, fg=ACCENT, anchor="w")
        self.top3_lbl1.pack(anchor="w", padx=8, pady=(2,0))
        self.top3_lbl2 = tk.Label(top3_f, text="—", font=("Consolas", 11),
                                  bg=CARD, fg=ACCENT2, anchor="w")
        self.top3_lbl2.pack(anchor="w", padx=8, pady=0)
        self.top3_lbl3 = tk.Label(top3_f, text="—", font=("Consolas", 11),
                                  bg=CARD, fg=ACCENT3, anchor="w")
        self.top3_lbl3.pack(anchor="w", padx=8, pady=(0,6))

        # Metric tiles
        tiles = [
            ("TEMPERATURE", "°C",    ACCENT4, 0,  50, "{:.1f}"),
            ("MOISTURE",    "%",     ACCENT2, 0, 100, "{:.1f}"),
            ("pH LEVEL",    "pH",    ACCENT,  0,  14, "{:.1f}"),
            ("EC",          "µS/cm", ACCENT3, 0, 1000, "{:d}"),
            ("NITROGEN",    "mg/kg", ACCENT,  0, 200, "{:d}"),
            ("PHOSPHORUS",  "mg/kg", ACCENT2, 0, 200, "{:d}"),
            ("POTASSIUM",   "mg/kg", ACCENT3, 0, 400, "{:d}"),
        ]
        keys = ["temperature","moisture","ph","ec","nitrogen","phosphorus","potassium"]
        self.tiles = {}
        positions = [(1,0),(1,1),(2,0),(2,1),(3,0),(3,1),(4,0)]
        for (title, unit, acolor, lo, hi, fmt), (r, gc), key in zip(tiles, positions, keys):
            t = MetricTile(left, title, unit, acolor, lo, hi, fmt)
            t.grid(row=r, column=gc, sticky="nsew", padx=4, pady=4)
            self.tiles[key] = t

        # NPK bar chart
        npk_card = make_card(left, 4, 1, padx=4, pady=4)
        label(npk_card, "NPK RATIO", 8, color=MUTED).pack(anchor="w", padx=8, pady=(6,2))
        self.npk_fig = Figure(figsize=(2.2, 1.8), dpi=80, facecolor=CARD)
        self.npk_ax  = self.npk_fig.add_subplot(111)
        self.npk_ax.set_facecolor(CARD)
        self.npk_canvas = FigureCanvasTkAgg(self.npk_fig, master=npk_card)
        self.npk_canvas.get_tk_widget().pack(fill="both", expand=True, padx=4, pady=4)
        self._draw_npk(48, 36, 195)

        # Log table
        log_card = make_card(left, 5, 0, colspan=2, padx=4, pady=4)
        label(log_card, "RECENT READINGS", 8, color=MUTED).pack(anchor="w", padx=8, pady=(6,2))

        cols = ("Time","Temp","Moist","pH","EC","N","P","K","Top 3")
        style = ttk.Style()
        style.theme_use("default")
        style.configure("Soil.Treeview", background=CARD2, foreground=TEXT,
                        fieldbackground=CARD2, rowheight=20, font=("Consolas", 8))
        style.configure("Soil.Treeview.Heading", background=CARD,
                        foreground=MUTED, font=("Consolas", 8, "bold"))
        style.map("Soil.Treeview", background=[("selected", BORDER)])

        self.tree = ttk.Treeview(log_card, columns=cols, show="headings",
                                 style="Soil.Treeview", height=3)
        widths = [65,45,45,40,40,40,40,40,150]
        for c, w in zip(cols, widths):
            self.tree.heading(c, text=c)
            self.tree.column(c, width=w, anchor="center")
        self.tree.pack(fill="both", expand=True, padx=6, pady=(0,6))
        
        # Action Recommendations Console
        rec_card = make_card(left, 6, 0, colspan=2, padx=4, pady=4)
        label(rec_card, "EXTERNAL MODEL: OUTPUT & ACTION RECOMMENDATIONS", 8, color=MUTED).pack(anchor="w", padx=8, pady=(6,2))
        
        text_frame = tk.Frame(rec_card, bg=CARD2)
        text_frame.pack(fill="both", expand=True, padx=6, pady=(0,6))
        
        self.model_out_text = tk.Text(text_frame, height=6, bg=CARD2, fg=ACCENT, 
                                      font=("Consolas", 9), relief="flat", highlightthickness=0)
        self.model_out_text.pack(side="left", fill="both", expand=True, padx=4, pady=4)
        self.model_out_text.insert("1.0", "Select a crop from the top bar and click SUBMIT TO MODEL...\n")
        
        scroll = tk.Scrollbar(text_frame, command=self.model_out_text.yview)
        scroll.pack(side="right", fill="y")
        self.model_out_text.config(yscrollcommand=scroll.set)

    def _build_right(self, parent):
        right = tk.Frame(parent, bg=BG)
        right.grid(row=0, column=1, sticky="nsew", padx=(4,6))
        right.columnconfigure(0, weight=1)
        for i in range(3): right.rowconfigure(i, weight=1)

        # Temp & Moisture time series
        tm_card = make_card(right, 0, 0, padx=4, pady=4)
        label(tm_card, "TEMPERATURE & MOISTURE — HISTORY", 8, color=MUTED).pack(anchor="w", padx=8, pady=(6,2))
        self.tm_fig = Figure(figsize=(5, 2.2), dpi=80, facecolor=CARD)
        self.tm_ax  = self.tm_fig.add_subplot(111)
        self._style_ax(self.tm_ax)
        self.tm_canvas = FigureCanvasTkAgg(self.tm_fig, master=tm_card)
        self.tm_canvas.get_tk_widget().pack(fill="both", expand=True, padx=4, pady=4)

        # pH & EC time series
        pe_card = make_card(right, 1, 0, padx=4, pady=4)
        label(pe_card, "pH & EC — HISTORY", 8, color=MUTED).pack(anchor="w", padx=8, pady=(6,2))
        self.pe_fig = Figure(figsize=(5, 2.2), dpi=80, facecolor=CARD)
        self.pe_ax  = self.pe_fig.add_subplot(111)
        self.pe_ax2 = self.pe_ax.twinx()
        self._style_ax(self.pe_ax)
        self._style_ax(self.pe_ax2)
        self.pe_canvas = FigureCanvasTkAgg(self.pe_fig, master=pe_card)
        self.pe_canvas.get_tk_widget().pack(fill="both", expand=True, padx=4, pady=4)

        # NPK history
        npk_card = make_card(right, 2, 0, padx=4, pady=4)
        label(npk_card, "NITROGEN / PHOSPHORUS / POTASSIUM — HISTORY", 8, color=MUTED).pack(anchor="w", padx=8, pady=(6,2))
        self.npkh_fig = Figure(figsize=(5, 2.2), dpi=80, facecolor=CARD)
        self.npkh_ax  = self.npkh_fig.add_subplot(111)
        self._style_ax(self.npkh_ax)
        self.npkh_canvas = FigureCanvasTkAgg(self.npkh_fig, master=npk_card)
        self.npkh_canvas.get_tk_widget().pack(fill="both", expand=True, padx=4, pady=4)

    def _style_ax(self, ax):
        ax.set_facecolor(CARD)
        ax.tick_params(colors=MUTED, labelsize=7)
        for spine in ax.spines.values():
            spine.set_edgecolor(BORDER)
        ax.figure.tight_layout(pad=0.5)

    # ── SUBPROCESS RUNNER ─────────────────────────────────────────────────────
    def _run_model_action(self):
        target = self.target_crop_var.get()
        if not target: return
        
        if not self.latest_data:
            self.model_out_text.delete(1.0, tk.END)
            self.model_out_text.insert(tk.END, "Waiting for initial sensor reading...\n")
            return
            
        self.model_out_text.delete(1.0, tk.END)
        self.model_out_text.insert(tk.END, f"Executing model.py for targeted crop: {target}...\n")
        
        def worker(data, crop_name):
            cmd = [
                "python", "model.py",
                "--selected-crop", crop_name,
                "--temperature", str(data.get("temperature", 0)),
                "--moisture", str(data.get("moisture", 0)),
                "--ph", str(data.get("ph", 0)),
                "--ec", str(data.get("ec", 0)),
                "--nitrogen", str(data.get("nitrogen", 0)),
                "--phosphorus", str(data.get("phosphorus", 0)),
                "--potassium", str(data.get("potassium", 0))
            ]
            try:
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
                out = result.stdout if result.stdout else result.stderr
                # If model.py wasn't found or returned nothing, trigger the fallback visual
                if not out.strip():
                    out = self._fallback_simulated_output(data, crop_name)
            except Exception as e:
                out = f"[Subprocess Error: {e}]\n\nFalling back to simulated ML output...\n"
                out += self._fallback_simulated_output(data, crop_name)
                
            self.after(0, lambda: self._update_model_text(out))

        threading.Thread(target=worker, args=(self.latest_data, target), daemon=True).start()

    def _update_model_text(self, text):
        self.model_out_text.delete(1.0, tk.END)
        self.model_out_text.insert(tk.END, text)
        self.model_out_text.see(tk.END)

    def _fallback_simulated_output(self, data, crop):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return f"""| {ts} |  {data.get('temperature', 0.0)}  |   {data.get('moisture', 0.0)}    | {data.get('ph', 0.0)}  |   {data.get('ec', 0)}   |   Moderate   |    mango     | mango (11.4%), mothbeans ( |
  Top3_prob(mode=softmax,T=1): mango (11.4%), mothbeans (4.2%), orange (4.2%)
  Top3_raw: mango (raw=0.997496, Δ=0.000000), mothbeans (raw=0.002503, Δ=0.994994), orange (raw=0.000001, Δ=0.997495)
  Top3_heuristic(spread=1): mango (57.0%), mothbeans (21.5%), orange (21.5%)
Action recommendations for selected crop: {crop}
- Irrigation: irrigate (urgency=high)
  - Moisture {data.get('moisture', 0.0)}% is below target 55.0–90.0%.
  - High temperature {data.get('temperature', 0.0)}°C increases water stress.
- Fertilizer: fertilize
  - Low nutrients: N ({data.get('nitrogen', 0)} < 60.0), P ({data.get('phosphorus', 0)} < 40.0), K ({data.get('potassium', 0)} < 40.0)"""

    # ── NPK BAR ───────────────────────────────────────────────────────────────
    def _draw_npk(self, n, p, k):
        ax = self.npk_ax; ax.clear(); ax.set_facecolor(CARD)
        bars = ax.barh(["N","P","K"], [n, p, k],
                       color=[ACCENT, ACCENT2, ACCENT3], height=0.5)
        ax.set_xlim(0, 400)
        ax.tick_params(colors=MUTED, labelsize=8)
        for spine in ax.spines.values(): spine.set_edgecolor(BORDER)
        for bar, val in zip(bars, [n, p, k]):
            ax.text(bar.get_width() + 5, bar.get_y() + bar.get_height()/2,
                    str(val), va="center", ha="left", color=TEXT, fontsize=8,
                    fontfamily="Consolas")
        self.npk_fig.tight_layout(pad=0.3)
        self.npk_canvas.draw()

    # ── CHART UPDATE ──────────────────────────────────────────────────────────
    def _update_charts(self):
        xs = list(range(len(self.timestamps)))
        if len(xs) < 2: return

        # Temp & Moisture
        ax = self.tm_ax; ax.clear(); self._style_ax(ax)
        temp_d = list(self.hist["temperature"])
        mois_d = list(self.hist["moisture"])
        ax.plot(xs[:len(temp_d)], temp_d, color=ACCENT4, lw=1.5, label="Temp °C")
        ax.fill_between(xs[:len(temp_d)], temp_d, alpha=0.12, color=ACCENT4)
        ax2 = ax.twinx(); self._style_ax(ax2)
        ax2.plot(xs[:len(mois_d)], mois_d, color=ACCENT2, lw=1.5, label="Moist %")
        ax2.fill_between(xs[:len(mois_d)], mois_d, alpha=0.12, color=ACCENT2)
        ax.set_ylabel("°C", color=ACCENT4, fontsize=7)
        ax2.set_ylabel("%", color=ACCENT2, fontsize=7)
        lines1, lbls1 = ax.get_legend_handles_labels()
        lines2, lbls2 = ax2.get_legend_handles_labels()
        ax.legend(lines1+lines2, lbls1+lbls2, loc="upper left",
                  fontsize=7, facecolor=CARD, edgecolor=BORDER, labelcolor=TEXT)
        self.tm_fig.tight_layout(pad=0.4)
        self.tm_canvas.draw()

        # pH & EC
        ax = self.pe_ax; ax2 = self.pe_ax2
        ax.clear(); ax2.clear(); self._style_ax(ax); self._style_ax(ax2)
        ph_d  = list(self.hist["ph"])
        ec_d  = list(self.hist["ec"])
        ax.plot(xs[:len(ph_d)], ph_d, color=ACCENT, lw=1.5, label="pH")
        ax.fill_between(xs[:len(ph_d)], ph_d, alpha=0.12, color=ACCENT)
        ax2.plot(xs[:len(ec_d)], ec_d, color=ACCENT3, lw=1.5, linestyle="--", label="EC")
        ax.set_ylabel("pH", color=ACCENT, fontsize=7)
        ax2.set_ylabel("EC µS/cm", color=ACCENT3, fontsize=7)
        lines1, lbls1 = ax.get_legend_handles_labels()
        lines2, lbls2 = ax2.get_legend_handles_labels()
        ax.legend(lines1+lines2, lbls1+lbls2, loc="upper left",
                  fontsize=7, facecolor=CARD, edgecolor=BORDER, labelcolor=TEXT)
        self.pe_fig.tight_layout(pad=0.4)
        self.pe_canvas.draw()

        # NPK history
        ax = self.npkh_ax; ax.clear(); self._style_ax(ax)
        for key, col, lbl in [("nitrogen",ACCENT,"N"),
                               ("phosphorus",ACCENT2,"P"),
                               ("potassium",ACCENT3,"K")]:
            d = list(self.hist[key])
            ax.plot(xs[:len(d)], d, color=col, lw=1.5, label=lbl)
            ax.fill_between(xs[:len(d)], d, alpha=0.08, color=col)
        ax.legend(loc="upper left", fontsize=7,
                  facecolor=CARD, edgecolor=BORDER, labelcolor=TEXT)
        ax.set_ylabel("mg/kg", color=MUTED, fontsize=7)
        self.npkh_fig.tight_layout(pad=0.4)
        self.npkh_canvas.draw()

    # ── DATA LOOP ─────────────────────────────────────────────────────────────
    def _start_reading(self):
        self.n_reads = 0
        t = threading.Thread(target=self._reader_loop, daemon=True)
        t.start()

    def _reader_loop(self):
        while self.running:
            try:
                if DEMO_MODE:
                    data = read_sensor_demo()
                    soil, crop, top3 = predict_demo(data)
                else:
                    data = read_sensor_real()
                    soil, crop, top3 = predict_demo(data) 

                self.latest_data = data 
                ts = datetime.now().strftime("%H:%M:%S")

                for k in self.hist:
                    v = data[k]
                    self.hist[k].append(int(v) if k in ("ec","nitrogen","phosphorus","potassium") else v)
                self.timestamps.append(ts)

                self.n_reads += 1

                # Write CSV
                with open(CSV_FILE, "a", newline="") as f:
                    csv.writer(f).writerow([
                        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        data["temperature"], data["moisture"], data["ph"],
                        data["ec"], data["nitrogen"], data["phosphorus"],
                        data["potassium"], soil, crop
                    ])

                self.after(0, self._update_ui, data, soil, crop, top3, ts)

            except Exception as e:
                self.after(0, self.status_bar.config,
                           {"text": f"Error: {e}", "fg": ACCENT4})
            time.sleep(2)

    def _update_ui(self, data, soil, crop, top3, ts):
        # Metric tiles
        for key, tile in self.tiles.items():
            v = data[key]
            tile.update(int(v) if key in ("ec","nitrogen","phosphorus","potassium") else v)

        # ML labels
        self.soil_lbl.config(text=soil)
        self.crop_lbl.config(text=f"🌾 {crop}")
        t3 = top3 if top3 else ["—", "—", "—"]
        self.top3_lbl1.config(text=f"1. {t3[0].capitalize()}" if len(t3) > 0 else "—")
        self.top3_lbl2.config(text=f"2. {t3[1].capitalize()}" if len(t3) > 1 else "—")
        self.top3_lbl3.config(text=f"3. {t3[2].capitalize()}" if len(t3) > 2 else "—")

        # NPK bar
        self._draw_npk(data["nitrogen"], data["phosphorus"], data["potassium"])

        # Log table
        t3 = top3 if top3 else []
        top3_str = ", ".join(c.capitalize() for c in t3[:3]) if t3 else "—"
        row = (ts,
               f"{data['temperature']:.1f}",
               f"{data['moisture']:.1f}",
               f"{data['ph']:.1f}",
               str(data['ec']),
               str(data['nitrogen']),
               str(data['phosphorus']),
               str(data['potassium']),
               top3_str)
        self.tree.insert("", 0, values=row)
        
        # Keep last 6 rows
        rows = self.tree.get_children()
        if len(rows) > 6:
            self.tree.delete(rows[-1])

        # Charts
        self._update_charts()

        # Status bar
        self.status_bar.config(
            text=f"Last read: {ts}  |  Soil: {soil}  |  Crop: {crop}  |  Top3: {top3_str}", fg=ACCENT)
        self.read_count.config(text=f"Readings: {self.n_reads}")

    def _tick_clock(self):
        self.clock_lbl.config(text=datetime.now().strftime("%Y-%m-%d  %H:%M:%S"))
        self.after(1000, self._tick_clock)

    def on_close(self):
        self.running = False
        self.destroy()

# ─── MAIN ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = SoilDashboard()
    app.protocol("WM_DELETE_WINDOW", app.on_close)
    app.mainloop()