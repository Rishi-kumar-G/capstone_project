"""Actionable agronomy guidance (irrigation + fertilizer) based on a selected crop and sensor readings.

This is intentionally rule-based (no extra dataset required), explainable,
and safe-by-default: it only makes *suggestions*.

Inputs (from the repo sensor + models):
- Temperature (C)
- Moisture (%)
- EC (uS/cm or raw sensor unit)
- pH
- N, P, K

Outputs:
- irrigation recommendation (yes/no + urgency + reasons)
- fertilizer recommendation (which nutrient(s) are low/high + reasons)

NOTE: Thresholds here are generic starting points. For best results, tune per
region/soil type and calibrate the moisture sensor.
"""

from __future__ import annotations

from dataclasses import dataclass
import csv
import os
from pathlib import Path


@dataclass(frozen=True)
class SoilReading:
    temperature_c: float
    moisture_pct: float
    ec: float
    ph: float
    n: float
    p: float
    k: float


@dataclass(frozen=True)
class Range:
    lo: float
    hi: float

    def contains(self, x: float) -> bool:
        return self.lo <= x <= self.hi


@dataclass(frozen=True)
class CropTargets:
    # Generic targets: treat as "good bands".
    moisture_pct: Range
    ph: Range
    # NPK targets are tricky since the dataset uses numeric levels that are not
    # directly "kg/ha" guaranteed. We still provide banded guidance.
    n: Range
    p: Range
    k: Range


DEFAULT_TARGETS = CropTargets(
    moisture_pct=Range(35.0, 70.0),
    ph=Range(5.5, 7.5),
    n=Range(40.0, 120.0),
    p=Range(30.0, 120.0),
    k=Range(30.0, 120.0),
)

def _parse_float(x: str) -> float:
    return float(str(x).strip())


def _targets_from_row(row: dict[str, str]) -> CropTargets:
    return CropTargets(
        moisture_pct=Range(_parse_float(row["moisture_lo"]), _parse_float(row["moisture_hi"])),
        ph=Range(_parse_float(row["ph_lo"]), _parse_float(row["ph_hi"])),
        n=Range(_parse_float(row["n_lo"]), _parse_float(row["n_hi"])),
        p=Range(_parse_float(row["p_lo"]), _parse_float(row["p_hi"])),
        k=Range(_parse_float(row["k_lo"]), _parse_float(row["k_hi"])),
    )


def load_crop_target_bands_csv(path: str | os.PathLike = "crop_target_bands.csv") -> tuple[CropTargets, dict[str, CropTargets]]:
    """Load target bands from a CSV file.

    Expected header:
      crop,moisture_lo,moisture_hi,ph_lo,ph_hi,n_lo,n_hi,p_lo,p_hi,k_lo,k_hi

    Special crop key:
      __default__ => baseline targets used when crop name isn't found.
    """
    p = Path(path)
    with p.open("r", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    by_crop: dict[str, CropTargets] = {}
    default = DEFAULT_TARGETS
    for r in rows:
        crop = (r.get("crop") or "").strip().lower()
        if not crop:
            continue
        t = _targets_from_row(r)
        if crop == "__default__":
            default = t
        else:
            by_crop[crop] = t
    return default, by_crop


def _load_default_targets_from_repo() -> tuple[CropTargets, dict[str, CropTargets]]:
    # Try to load from repo-local CSV by default. If anything goes wrong,
    # fall back to the code defaults (safe behavior).
    try:
        here = Path(__file__).resolve().parent
        csv_path = Path(os.getenv("AGRI_CROP_BANDS_CSV", str(here / "crop_target_bands.csv")))
        if csv_path.exists():
            return load_crop_target_bands_csv(csv_path)
    except Exception:
        pass
    return DEFAULT_TARGETS, {}


# Targets are now driven by `crop_target_bands.csv`.
DEFAULT_TARGETS, CROP_TARGETS = _load_default_targets_from_repo()


def _severity_for_low(value: float, target: Range) -> str:
    if value >= target.lo:
        return "ok"
    # relative distance below target
    span = max(target.hi - target.lo, 1.0)
    frac = (target.lo - value) / span
    if frac > 0.6:
        return "high"
    if frac > 0.25:
        return "medium"
    return "low"


def _severity_for_high(value: float, target: Range) -> str:
    if value <= target.hi:
        return "ok"
    span = max(target.hi - target.lo, 1.0)
    frac = (value - target.hi) / span
    if frac > 0.6:
        return "high"
    if frac > 0.25:
        return "medium"
    return "low"


def recommend_actions(crop: str, reading: SoilReading) -> dict:
    """Return actionable recommendations for irrigation and fertilizer.

    Contract:
    - crop: label name (ideally from crop model label encoder)
    - reading: SoilReading with the 7 sensor fields

    Returns a dict with keys:
    - irrigation: {action, urgency, reasons[]}
    - fertilizer: {action, reasons[], nutrients{N,P,K}{status,severity,target_lo,target_hi,value}}
    - warnings: []
    """
    crop_key = (crop or "").strip().lower()
    targets = CROP_TARGETS.get(crop_key, DEFAULT_TARGETS)

    warnings: list[str] = []

    # --- Irrigation ---
    irr_reasons: list[str] = []

    if reading.moisture_pct < targets.moisture_pct.lo:
        sev = _severity_for_low(reading.moisture_pct, targets.moisture_pct)
        irr_reasons.append(
            f"Moisture {reading.moisture_pct:.1f}% is below target {targets.moisture_pct.lo:.1f}–{targets.moisture_pct.hi:.1f}%."
        )
        # heat makes water stress worse
        if reading.temperature_c >= 32.0:
            irr_reasons.append(f"High temperature {reading.temperature_c:.1f}°C increases water stress.")
            if sev == "low":
                sev = "medium"
        irrigation = {
            "action": "irrigate",
            "urgency": sev,
            "reasons": irr_reasons,
        }
    elif reading.moisture_pct > targets.moisture_pct.hi:
        sev = _severity_for_high(reading.moisture_pct, targets.moisture_pct)
        irr_reasons.append(
            f"Moisture {reading.moisture_pct:.1f}% is above target {targets.moisture_pct.lo:.1f}–{targets.moisture_pct.hi:.1f}% (risk of waterlogging)."
        )
        irrigation = {
            "action": "do_not_irrigate",
            "urgency": sev,
            "reasons": irr_reasons,
        }
    else:
        irrigation = {
            "action": "monitor",
            "urgency": "ok",
            "reasons": [
                f"Moisture {reading.moisture_pct:.1f}% is within target {targets.moisture_pct.lo:.1f}–{targets.moisture_pct.hi:.1f}%."
            ],
        }

    # --- Fertilizer (NPK) ---
    nutrients: dict[str, dict] = {}
    fert_reasons: list[str] = []

    def add_nutrient(name: str, value: float, target: Range) -> None:
        low_sev = _severity_for_low(value, target)
        high_sev = _severity_for_high(value, target)
        if low_sev != "ok":
            status = "low"
            severity = low_sev
        elif high_sev != "ok":
            status = "high"
            severity = high_sev
        else:
            status = "ok"
            severity = "ok"
        nutrients[name] = {
            "value": float(value),
            "target_lo": float(target.lo),
            "target_hi": float(target.hi),
            "status": status,
            "severity": severity,
        }

    add_nutrient("N", reading.n, targets.n)
    add_nutrient("P", reading.p, targets.p)
    add_nutrient("K", reading.k, targets.k)

    lows = [k for k, v in nutrients.items() if v["status"] == "low"]
    highs = [k for k, v in nutrients.items() if v["status"] == "high"]

    if lows:
        fert_reasons.append(
            "Low nutrients: "
            + ", ".join(
                f"{x} ({nutrients[x]['value']:.1f} < {nutrients[x]['target_lo']:.1f})" for x in lows
            )
        )
    if highs:
        fert_reasons.append(
            "High nutrients: "
            + ", ".join(
                f"{x} ({nutrients[x]['value']:.1f} > {nutrients[x]['target_hi']:.1f})" for x in highs
            )
        )

    # pH warning (affects nutrient availability)
    if reading.ph < targets.ph.lo or reading.ph > targets.ph.hi:
        fert_reasons.append(
            f"pH {reading.ph:.1f} is outside target {targets.ph.lo:.1f}–{targets.ph.hi:.1f}; nutrient uptake may be affected."
        )

    if lows and not highs:
        fertilizer = {"action": "fertilize", "reasons": fert_reasons, "nutrients": nutrients}
    elif highs and not lows:
        fertilizer = {
            "action": "avoid_fertilizer",
            "reasons": fert_reasons + ["At least one nutrient is high; avoid extra fertilizer for now."],
            "nutrients": nutrients,
        }
    elif lows and highs:
        fertilizer = {
            "action": "targeted_fertilizer",
            "reasons": fert_reasons + ["Some nutrients are low and some are high; use targeted fertilizer, not balanced NPK."],
            "nutrients": nutrients,
        }
    else:
        fertilizer = {
            "action": "monitor",
            "reasons": ["N, P, K are within target bands."],
            "nutrients": nutrients,
        }

    # EC warning (salinity). The scale depends on the sensor, so keep it generic.
    if reading.ec >= 2000:
        warnings.append(f"EC is high ({reading.ec:.0f}); salinity may reduce nutrient uptake.")

    return {
        "crop": crop,
        "targets": targets,
        "irrigation": irrigation,
        "fertilizer": fertilizer,
        "warnings": warnings,
    }
