"""Self-contained decision inspector, restricted to the fictional demo."""

import json
from pathlib import Path


from .retention import ACTION, context


def render(path, split, predictions, preferred):
    if split.digest != "synthetic":
        raise ValueError("Public preview only supports the synthetic fixture")
    by_id = {e.episode_id: e for e in split.train + split.test}
    items = []
    for p in predictions:
        e = by_id[p.episode_id]
        items.append(
            dict(
                id=e.episode_id,
                n=e.current_pumps,
                ph=e.ph,
                x=json.loads(e.state_summary)["outlet"],
                lesson=(
                    "Guidebook vote: " + ACTION[preferred[context(e)]] + "."
                    if context(e) in preferred
                    else "No matching lesson."
                ),
                proposed=p.proposed,
                final=p.final,
                expert=p.reference,
                cases=[[k, by_id[k].expert_action, score] for k, score in zip(p.cases, p.similarities)],
            )
        )
    template = Path(__file__).with_name("replay.html.in").read_text(encoding="utf-8")
    payload = json.dumps(items, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    path.write_text(template.replace("__DEMO_ROWS__", payload), encoding="utf-8")
