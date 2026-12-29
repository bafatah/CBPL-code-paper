"""Small fictional sequences to exercise retrieval, projections and rendering."""

from datetime import datetime, timedelta
from random import Random
from .data import DecisionEpisode
from .state import summarize_window


def demo_rows(seed=3407):
    rng = Random(seed)
    for i in range(100):
        phase = i % 5
        start = datetime(2025, 1, 1) + timedelta(minutes=4 * i)
        pumps = [3, 4, 3, 5, 3][phase]
        ph = 4.8 if (phase == 0 and i >= 80) else 5.45
        level = [5, 22, 39, 18, 26][phase]
        slope = [-0.12, 0.04, 0.37, -0.20, 0.10][phase]
        series = [round(level + (j - 17) * slope + rng.uniform(-0.03, 0.03), 3) for j in range(18)]
        load = 276 + rng.uniform(-2, 2) + phase * 45
        inlet = 780 + phase * 180
        signals = {
            "outlet": series,
            "load": [load] * 18,
            "inlet": [inlet] * 18,
            "flow": [42] * 18,
            "ph": [ph] * 18,
        }
        summary = summarize_window(signals, pumps)
        expert = [-1, 0, 1, 0, 0][phase]
        if i >= 80 and phase == 0:
            expert = 0
        if i == 91:
            expert = 1
        yield DecisionEpisode(
            episode_id=f"demo-{i:03d}",
            source_input=summary,
            source_output="",
            state_summary=summary,
            current_pumps=pumps,
            total_power_kw=None,
            load_mw=load,
            inlet_so2_mg_m3=inlet,
            outlet_so2_mg_m3=series[-1],
            outlet_trend=slope,
            slurry_flow_m3_h=42,
            ph=ph,
            expert_action=expert,
            target_pumps=pumps + expert,
            rationale="Illustrative historical label.",
            start=start,
            end=start + timedelta(minutes=3),
        )
