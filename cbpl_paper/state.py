"""State-only text for retrieval and prompting (paper §4)."""

from __future__ import annotations
import json
import math
import re
from statistics import fmean, pstdev

CHANNELS = ("inlet", "load", "ph", "flow")


def summarize_window(window: dict[str, list[float]], pumps: int) -> str:
    """Encode a synchronized raw window. Slope is OLS per sample."""
    outlet = window["outlet"]
    if not outlet or any(len(window[k]) != len(outlet) for k in CHANNELS):
        raise ValueError("Need aligned, nonempty channels")
    state = {"pumps": pumps, "outlet": outlet}
    for channel in (*CHANNELS, "outlet"):
        values = window[channel]
        if any(
            x is None or not math.isfinite(x) or x < 0 or (channel == "ph" and x > 14) for x in values
        ):
            state[channel] = {"quality": "missing or invalid"}
        elif channel != "outlet":
            mid = (len(values) - 1) / 2
            denom = sum((i - mid) ** 2 for i in range(len(values)))
            slope = sum((i - mid) * x for i, x in enumerate(values)) / (denom or 1)
            stats = (values[-1], min(values), max(values), fmean(values), pstdev(values), slope)
            state[channel] = dict(
                zip(("now", "min", "max", "mean", "std", "slope"), (round(x, 5) for x in stats))
            )
    return json.dumps(state, sort_keys=True, separators=(",", ":"), allow_nan=False)


def parse_state(text: str, pumps: int, current: dict) -> str:
    """Use only available measured summaries, omitting time, advice and rules."""
    clean = text.replace("**", "").replace("₂", "2").replace("：", ":")
    state = {"pumps": pumps, **current}
    seq = re.search(r"全量时间序列[^\n]*\n\s*\[([^\]]+)\]", clean)
    if seq:
        trajectory = [float(x.strip()) for x in seq[1].split(",")]
        state["outlet"] = [x if math.isfinite(x) and x >= 0 else None for x in trajectory]
    for zh, label in [("入口SO2", "inlet"), ("负荷", "load"), ("石膏PH", "ph"), ("浆液流量", "flow")]:
        for field, key in (
            ("最小值", "min"),
            ("最大值", "max"),
            ("平均值", "mean"),
            ("波动(Std)", "std"),
            ("趋势", "trend"),
        ):
            found = re.search(re.escape(zh + field) + r":\s*([-+]?\d+(?:\.\d+)?)", clean, re.I)
            if found:
                state[label + "_" + key] = float(found[1])
    invalid = []
    for field, value in state.items():
        if field == "outlet":
            if None in value:
                invalid.append(field)
        elif (
            value is None
            or not math.isfinite(value)
            or (not field.endswith("trend") and (value < 0 or (field.startswith("ph") and value > 14)))
        ):
            invalid.append(field)
    if "outlet" not in state:
        invalid.append("outlet")
    if invalid:
        state["missing_or_invalid"] = sorted(invalid)
    return json.dumps(state, sort_keys=True, separators=(",", ":"), allow_nan=False)
