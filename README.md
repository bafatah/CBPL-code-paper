# Case-Based Prompt Learning for SO₂ Pump Scheduling

**ICCBR 2026** · **[Live demo](https://bafatah.github.io/CBPL-code-paper/)** · [Paper and DOI](https://doi.org/10.1007/978-3-032-33865-5_16) · [Experiment guide](docs/reconstruction.md)

Should a wet flue gas desulfurization unit add a circulation pump, keep the current count or remove one? **CBPL** retrieves five similar operating windows, gives Qwen3-8B the actions and lessons from those cases, then checks its proposal against pump limits and a pH guard. The model weights stay fixed.

In the published offline study of **1,714 episodes**, CBPL reached **98.6% agreement** with expert actions and **98.7% rule compliance**. It improved agreement by **17.8 percentage points** over fixed rules and reduced switching by **54.4%** relative to PID. Fixed rules used less average power and switched less often.

> This repository reconstructs the method from the paper and surviving code. The results below come directly from the paper. The original split and trained models were unavailable. This software supports offline research only.

## Inspect one decision

[Open the interactive replay](https://bafatah.github.io/CBPL-code-paper/) to explore 20 simulated episodes in your browser. In the first episode, five similar cases support reducing the pump count from three to two. A pH check blocks the change. Select **Next** to compare an allowed proposal or **Next override** to inspect another intervention.

The demo uses fictional data and a deterministic vote in place of the language model. For offline use, download [replay.html](docs/replay.html) and open it in your browser.

## Run locally

From the repository root with Python 3.10 or newer, run the following commands. Python 3.12 is used in the test workflow.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m cbpl_paper demo
python -m cbpl_paper audit
python -m cbpl_paper replay
```

- `demo` creates `outputs/demo/replay.html` and a trace of 20 fictional decisions.
- `audit` checks the recovered records, split boundaries and exclusions.
- `replay` runs fixed rules, PID and an offline vote over the held-out records. Use a fresh `--out` directory for each run.

For the six model comparisons, three ablations and Qwen3-8B LoRA training, follow the [experiment guide](docs/reconstruction.md). The model path uses a local 1,024-dimensional encoder, FAISS and local inference servers.

## How the method works

```mermaid
flowchart LR
    W[Sensor window] --> S[State summary]
    S --> R[FAISS top 5]
    C[(Training cases)] --> R
    R --> P[Prompt]
    G[Lesson Guidebook] --> P
    S --> P
    D[Seed rules] --> P
    P --> L[Qwen3-8B]
    L --> A[Rule gate]
    A --> T[Decision trace]
```

Training builds the case base and guidebook. Test episodes query the frozen memory. The trace records which cases were retrieved, what the model proposed, whether a rule changed the action and how the final choice compares with the recorded decision.

## Published results

### Comparison · Figure 3

The six methods use the same offline evaluation protocol in the paper. Higher agreement means more decisions matched the operators. Lower switching and chatter indicate fewer changes and reversals.

| Method | Agreement (%) | Compliance (%) | Switch (%) | Chatter (%) | Mean power (kW) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rule-Based | 80.8 | 100.0 | 19.4 | 0.9 | 3018.2 |
| PID | 92.4 | 63.6 | 72.6 | 18.8 | 2925.1 |
| DeepSeek-R1 | 75.6 | 89.5 | 46.7 | 7.8 | 3306.2 |
| Qwen3-8B SFT | 97.2 | 85.7 | 38.5 | 5.6 | 3241.9 |
| RAG-Case | 96.8 | 93.4 | 36.3 | 4.4 | 3264.3 |
| CBPL | 98.6 | 98.7 | 33.1 | 3.9 | 3198.5 |

### Component study · Table 3

Removing retrieval reduced agreement from **98.64% to 82.74%**. Removing the Lesson Guidebook increased average power from **3,198.47 to 3,264.33 kW**. The tables preserve the different precision printed in the paper.

| Method | Agreement (%) | Compliance (%) | Mean power (kW) | Switch (%) | Chatter (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| CBPL (Full) | 98.64 | 98.70 | 3198.47 | 33.12 | 3.94 |
| No Revision | 80.82 | 100.00 | 3018.20 | 19.40 | 0.92 |
| No Lesson Guidebook | 96.78 | 93.40 | 3264.33 | 36.28 | 4.41 |
| No Retrieval | 82.74 | 100.00 | 3160.57 | 35.60 | 4.36 |

[Download the two CSV tables](results/published/)

## Citation

Hongyu Cui, Jiarui Wang, Guanghua Tang and Abdoul Fatakhou Ba. [Case-Based Prompt Learning for SO₂ Pump Scheduling](https://doi.org/10.1007/978-3-032-33865-5_16). ICCBR 2026, pp. 255–269. [Citation metadata](CITATION.cff)
