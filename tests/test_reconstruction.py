"""End-to-end contract tests with real FAISS and in-process model doubles."""

import csv
from dataclasses import replace
import json
from pathlib import Path
from urllib.request import Request

import numpy as np
import pytest

from cbpl_paper.cli import main, local_transport
from cbpl_paper.data import DatasetEpisodeParser
from cbpl_paper.evaluation import record, metrics
from cbpl_paper.experiment import (
    evaluate,
    train_memory,
    Models,
    PAPER_METHODS,
    ABLATIONS,
    SFT_INSTRUCTION,
)
from cbpl_paper.guidebook import Guidebook, LessonUpdate
from cbpl_paper.protocol import from_file, partition
from cbpl_paper.qwen import QwenCBPLClient, QwenCBPLConfig
from cbpl_paper.report import render
from cbpl_paper.retention import Outcome, Retention
from cbpl_paper.retrieval import CosineIndex, NumericEncoder
from cbpl_paper.state import summarize_window
from cbpl_paper.synthetic import demo_rows
from sft_qwen3_8b import SFTScriptConfig, load_records

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "data_c2.json"


@pytest.fixture
def split():
    return partition(list(demo_rows()))


def test_current_values_are_not_window_minima():
    text = """石膏PH最小值: 1.0
出口SO₂最小值: 0.0 mg/m³
当前运行参数
石膏PH: 5.2
出口SO₂: 7.5 mg/m³
当前配置: 3 台泵
"""
    e = DatasetEpisodeParser().parse_record(
        dict(input=text, output="最终决策\n维持当前泵数（3 台）"), index=1
    )
    assert e.ph == 5.2 and e.outlet_so2_mg_m3 == 7.5
    assert json.loads(e.state_summary)["ph_min"] == 1
    assert "决策" not in e.state_summary


@pytest.mark.parametrize(
    "label",
    [
        "",
        "garbage",
        "增加（当前 3 台 → 5 台）",
        "减少（当前 3 台 → 4 台）",
        "维持当前泵数（4 台）",
        "减少或增加",
    ],
)
def test_unknown_and_inconsistent_labels_do_not_become_holds(label):
    with pytest.raises(ValueError):
        DatasetEpisodeParser()._parse_action(label, 3)


def test_summary_preserves_trajectory_and_flags_quality():
    w = {k: [2, 5, 8] for k in ["outlet", "inlet", "load", "ph", "flow"]}
    w["ph"] = [2, None, 8]
    summary = json.loads(summarize_window(w, 3))
    assert summary["outlet"] == [2, 5, 8]
    assert summary["load"] == dict(now=8, min=2, max=8, mean=5, std=2.44949, slope=3)
    assert "quality" in summary["ph"]
    with pytest.raises(ValueError):
        summarize_window(dict(w, load=[1]), 3)


def test_corpus_accounting_and_training_isolation():
    s = from_file(DATA)
    assert (s.total, len(s.train), len(s.test), len(s.excluded)) == (1714, 1285, 322, 107)
    assert len({e.episode_id for e in s.train + s.test} | set(s.excluded)) == s.total
    assert max(e.end for e in s.train) < min(e.start for e in s.test)
    assert not {e.state_summary for e in s.train}.intersection(e.state_summary for e in s.test)
    rows = load_records(DATA)
    assert [r["input"] for r in rows] == [e.state_summary for e in s.train]
    assert [json.loads(r["output"])["proposed_action"] for r in rows] == [
        e.expert_action for e in s.train
    ]
    cfg = SFTScriptConfig()
    assert (cfg.lora_rank, cfg.lora_alpha, cfg.learning_rate, cfg.num_train_epochs) == (
        128,
        256,
        1e-4,
        10,
    )
    with pytest.raises(ValueError, match="synthetic"):
        render(None, s, [], {})


def test_guidebook_weights_and_redundant_cases(split):
    book = Guidebook(exact=True)
    assert book.apply(LessonUpdate("old", "ADD")).weight == 2
    assert book.apply(LessonUpdate("new", "EDIT", "old")).weight == 3
    assert book.apply(LessonUpdate("new", "UPGRADE")).weight == 4
    for i in range(4):
        book.apply(LessonUpdate("new", "DOWNGRADE"))
    assert not book.lessons
    m = Retention()
    row = split.train[0]
    m.retain(row)
    m.retain(replace(row, episode_id="copy"))
    assert len(m.cases) == 1 and m.book.lessons[0].weight == 2
    m.retain(replace(row, episode_id="correction", expert_action=1))
    assert len(m.cases) == 2
    assert m.book.lessons[0].weight == 1


def test_observed_success_failure_and_missing_feedback(split):
    first, second = split.train[:2]
    obs = {first.episode_id: Outcome(-1, 10, 5), second.episode_id: Outcome(1, 35, 5)}
    bounds = dict(max_outlet=30, ph_min=4, ph_max=6)
    m, idx = train_memory(split.train, NumericEncoder(), dense=False, feedback=obs, bounds=bounds)
    ok, bad, unknown = m.cases[:3]
    assert ok.outcome_success and bad.outcome_success is False
    assert bad.expert_correction == second.expert_action and bad.attempted_action == 1
    assert first.episode_id in bad.outcome_note
    assert unknown.outcome_success is None
    assert idx.cases == m.cases
    with pytest.raises(ValueError, match="outside training"):
        train_memory(
            split.train,
            NumericEncoder(),
            dense=False,
            feedback={split.test[0].episode_id: obs[first.episode_id]},
        )


def test_offline_decisions_invariant_to_test_answers(split):
    def actions(data):
        batches, _ = evaluate(data, NumericEncoder())
        return [(p.proposed, p.final, p.cases) for group in batches.values() for p in group]

    blind = replace(
        split,
        test=[
            replace(e, expert_action=1, target_pumps=999, source_output="secret", rationale="secret")
            for e in split.test
        ],
    )
    assert actions(split) == actions(blind)


def test_replay_with_faiss_and_mocked_model_servers(split):
    pytest.importorskip("faiss")
    requests = []

    def transport(request, timeout):
        msg = json.loads(request.data)
        requests.append(msg)
        assert msg["temperature"] == 0.2 and msg["seed"] == 3407
        return {
            "choices": [
                {"message": {"content": json.dumps({"proposed_action": -1, "reasoning": "test"})}}
            ]
        }

    def client(name):
        return QwenCBPLClient(config=QwenCBPLConfig(api_key="example", model=name), transport=transport)

    def encoder(texts):
        rows = NumericEncoder()(texts)
        return np.pad(rows, ((0, 0), (0, 1024 - rows.shape[1])))

    models = Models(qwen=client("base"), sft=client("sft"), deepseek=client("deepseek"))
    s = replace(
        split, test=[replace(e, source_output="HELDOUT", rationale="HELDOUT") for e in split.test]
    )
    batches, mem = evaluate(s, encoder, models=models, use_faiss=True)
    assert set(batches) == set(PAPER_METHODS + ABLATIONS)
    assert len(requests) == 6 * len(s.test)
    assert all(len(group) == len(s.test) for group in batches.values())
    assert "HELDOUT" not in json.dumps(requests)
    assert requests[1]["messages"] == [
        {"role": "system", "content": SFT_INSTRUCTION},
        {"role": "user", "content": s.test[0].state_summary},
    ]
    ds, sft, rag, full, nobook, nocases = [m["messages"][1]["content"] for m in requests[:6]]
    assert "No retrieved cases" in ds and "No retrieved cases" in nocases
    assert "outcome unknown" in full and "outcome unknown" not in rag
    assert mem.book.render() in full and mem.book.render() in nocases
    assert "No lessons" in nobook and "No lessons" in rag
    p = batches["CBPL"][0]
    assert len(p.cases) == 5 and set(p.cases) <= {e.episode_id for e in s.train}
    assert p.proposed == -1 and p.final == 0
    assert [r.final for r in batches["Rule-Based"]] == [r.final for r in batches["No Revision"]]


def test_bad_vectors_and_external_calls_rejected():
    with pytest.raises(ValueError, match="dimension"):
        CosineIndex(NumericEncoder(), dimension=1024).encode(["{}"])
    with pytest.raises(ValueError, match="loopback"):
        local_transport(Request("http://example.invalid/v1"), 1)
    c = QwenCBPLClient(config=QwenCBPLConfig(api_key="example"))
    for value in [None, True, 2, "unknown"]:
        with pytest.raises(ValueError):
            c._coerce_action(value)


def test_metrics_distinguish_proposals_power_and_reversals(split):
    rows = [record(e, "a", action, "", apply_gate=True) for e, action in zip(split.test, [-1, -1, 1])]
    m = metrics(rows)
    assert m["avg_power_kw"] is None and m["overrides"] == 1
    assert m["proposal_compliance_pct"] == pytest.approx(200 / 3)
    assert m["rule_compliance_pct"] == 100 and m["chatter_pct"] == 50
    assert metrics(rows, {3: 100, 4: 200})["avg_power_kw"] == pytest.approx(400 / 3)
    assert metrics(rows, {3: 100})["avg_power_kw"] is None


def test_demo_writes_standalone_preview_only_to_new_directory(tmp_path):
    args = ["demo", "--out", str(tmp_path)]
    main(args)
    html = (tmp_path / "replay.html").read_text()
    assert "demo-080" in html and "episode-0" not in html and "__DEMO_ROWS__" not in html
    assert len((tmp_path / "predictions.jsonl").read_text().splitlines()) == 60
    with pytest.raises(SystemExit):
        main(args)


def test_readme_preserves_printed_precision():
    readme = (ROOT / "README.md").read_text()
    for filename in ("comparison.csv", "ablation.csv"):
        with (ROOT / "results" / "published" / filename).open() as file:
            for row in list(csv.reader(file))[1:]:
                assert "| " + " | ".join(row) + " |" in readme
