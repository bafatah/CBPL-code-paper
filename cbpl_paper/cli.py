"""Offline by default. Model mode talks only to explicitly configured local servers."""

from __future__ import annotations
import argparse
from dataclasses import asdict
import http.client
import json
from pathlib import Path
from urllib.parse import urlsplit
from .evaluation import metrics
from .experiment import evaluate, Models
from .protocol import from_file, partition
from .qwen import QwenCBPLClient, QwenCBPLConfig
from .retention import Outcome
from .retrieval import NumericEncoder, SentenceEncoder
from .synthetic import demo_rows


def local_transport(request, timeout):
    """Avoid environment proxy settings and redirects for local replay."""
    u = urlsplit(request.full_url)
    if (
        u.scheme != "http"
        or u.hostname not in ("127.0.0.1", "::1")
        or u.username
        or u.query
        or u.fragment
    ):
        raise ValueError("Model replay requires a local loopback URL")
    conn = http.client.HTTPConnection(u.hostname, u.port, timeout=timeout)
    try:
        conn.request("POST", u.path, request.data, dict(request.header_items()))
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Local inference failed with HTTP {response.status}")
        return json.loads(response.read())
    finally:
        conn.close()


def connect(path):
    config = json.loads(path.read_text(encoding="utf-8"))
    if set(config) != {"qwen", "sft", "deepseek"}:
        raise ValueError("Configure exactly three models: qwen, sft, deepseek")
    clients = {}
    for key, cfg in config.items():
        model = cfg["model"]
        if not model or set(cfg) != {"model", "base_url"}:
            raise ValueError("Each model needs only model and base_url")
        clients[key] = QwenCBPLClient(
            config=QwenCBPLConfig(
                api_key="local",
                model=model,
                base_url=cfg["base_url"],
                timeout_seconds=180,
                temperature=0.2,
                seed=3407,
            ),
            transport=local_transport,
        )
    return Models(**clients), {k: v["model"] for k, v in config.items()}


def dump(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def parser():
    p = argparse.ArgumentParser(description="CBPL research replay, no control interface")
    cmds = p.add_subparsers(dest="task", required=True)
    for task in ("audit", "demo", "replay"):
        c = cmds.add_parser(task)
        if task != "demo":
            c.add_argument("--data", type=Path, default=Path("data/data_c2.json"))
        if task != "audit":
            c.add_argument("--out", type=Path, default=Path("outputs") / task)
        if task == "replay":
            c.add_argument("--models", type=Path, help="Local inference config. Requires --encoder.")
            c.add_argument("--encoder", type=Path, help="Local 1024-dimensional SentenceTransformer")
            c.add_argument("--power", type=Path, help="JSON map: pump count to measured kW")
            c.add_argument("--feedback", type=Path, help="Optional train-only observations and bounds")
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    demo = args.task == "demo"
    split = partition(list(demo_rows())) if demo else from_file(args.data)
    audit = split.manifest()
    print(
        f"Source: {split.total} | train: {len(split.train)} | holdout: {len(split.test)} | excluded: {len(split.excluded)}"
    )
    if args.task == "audit":
        print(
            json.dumps(
                {k: v for k, v in audit.items() if k not in {"train", "test", "excluded"}}, indent=2
            )
        )
        return
    dest = args.out
    if dest.exists() and any(dest.iterdir()):
        p.error("Select a fresh --out folder. No files were replaced.")
    models = power = bounds = feedback = None
    encoder = NumericEncoder()
    names = {}
    dense = False
    if not demo:
        if args.models and not args.encoder:
            p.error("Use --models together with --encoder")
        if args.encoder:
            if not args.encoder.is_dir():
                p.error("Provide a local embedding model directory")
            encoder = SentenceEncoder(args.encoder)
            dense = True
        if args.models:
            models, names = connect(args.models)
        if args.power:
            power = {int(k): float(v) for k, v in json.loads(args.power.read_text()).items()}
        if args.feedback:
            info = json.loads(args.feedback.read_text())
            bounds = info["bounds"]
            feedback = {k: Outcome(**v) for k, v in info["observations"].items()}
    variant = "local model replay" if models else "offline vote (no LLM)"
    print("New run | " + ("synthetic" if demo else "local dataset") + " | " + variant)
    dest.mkdir(parents=True, exist_ok=True)
    audit.update(
        {
            "evaluation": variant,
            "models": names,
            "top_k": 5,
            "temperature": 0.2 if models else None,
            "seed": 3407,
            "retrieval": ("FAISS / " + args.encoder.name if dense else "numeric cosine"),
            "feedback": len(feedback or {}),
            "bounds": bounds,
            "measured_power_curve": power,
        }
    )
    dump(dest / "manifest.json", audit)
    with (dest / "predictions.jsonl").open("x", encoding="utf-8") as out:

        def save(row):
            out.write(json.dumps(row.as_dict(), ensure_ascii=False, allow_nan=False) + "\n")
            out.flush()

        batches, memory = evaluate(
            split,
            encoder,
            models=models,
            feedback=feedback,
            bounds=bounds,
            use_faiss=dense,
            on_prediction=save,
        )
    audit["retained_training_cases"] = len(memory.cases)
    dump(dest / "manifest.json", audit)
    dump(dest / "guidebook.json", [asdict(lesson) for lesson in memory.book.lessons])
    summary = [metrics(preds, power) for preds in batches.values()]
    dump(dest / "metrics.json", summary)
    if demo:
        from .report import render

        render(dest / "replay.html", split, batches["Offline vote"], memory.preferred)
    print(f"Wrote {len(batches)} method traces to {dest}")


if __name__ == "__main__":
    main()
