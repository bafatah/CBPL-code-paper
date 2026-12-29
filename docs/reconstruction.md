# Reconstructing the ICCBR experiment

[Paper](https://doi.org/10.1007/978-3-032-33865-5_16) · [Reported results](../results/published/) · [Experiment runner](../cbpl_paper/experiment.py) · [Tests](../tests/test_reconstruction.py)

The goal is to let a reader inspect the algorithm, run an offline replay and see which assumptions affect the comparison. The public [March 2026 code](https://github.com/bafatah/CBPL-code-paper/tree/8afe339d0f6c1b018af1ac645c0c144bec416896) supplied the parser, memory, rule gate, prompt components, baseline scripts and LoRA configuration. This revision connects them in one evaluation pipeline. No plant interface is included.

## Evidence and limits

| Component | Evidence from the paper or surviving code | Choice in this reconstruction |
| --- | --- | --- |
| Data | 1,714 decision episodes from three units, fixed 80/20 split | Chronological cut on eligible rows with overlap checks. Original IDs unavailable. |
| State | Full outlet SO₂ sequence and statistics for four other channels | Raw-window helper computes a population standard deviation and least-squares slope per sample. For preformatted records only supplied statistics are read. |
| Retrieval | 1,024-dimensional semantic embeddings, cosine top five, FAISS | Local SentenceTransformer and exact inner products on normalized vectors. The encoder name and revision were unavailable. |
| Decision | Qwen3-8B, temperature 0.2, fixed seed | Seed 3407 from the surviving training code. The article does not identify the inference seed. Model names are configurable. |
| Revision | Post-action outlet and pH checks, failed attempts corrected by operators | Supply matched measurements and bounds explicitly. Without them the action is an operator reference and the observed outcome remains unknown. |
| Consolidation | ADD, EDIT, UPGRADE and DOWNGRADE with initial weight two | Match pump count, outlet band and trend sign. Keep the ten strongest lessons in the prompt. Selection and tie handling are reconstructed. |
| Evaluation | Agreement, compliance, power, switching and chatter | Trace proposals and final actions separately. Exact scoring code and power curves were unavailable. |

The tracked file matches the recovered local copy byte for byte. Its **label distribution differs from Table 2**. For instance, Table 2 lists 830 holds, while the reconstruction parses 963 holds among the 1,607 eligible decisions after all exclusions. The original preprocessing that produced the paper's labels is unknown. Matching source row counts cannot establish equivalence. No labels were changed to force agreement with the table.

## Audit the split

Run `python -m cbpl_paper audit` at the repository root. The [parser](../cbpl_paper/data.py) retains source indices and reads the final decision separately from the operating state. The [partitioner](../cbpl_paper/protocol.py) sorts eligible rows by window start, keeps tied starts together, then removes training windows that overlap the holdout or duplicate a held-out state.

| Current file | Rows |
| --- | ---: |
| Total | 1,714 |
| Multi-step transitions outside the action set | 84 |
| Ambiguous decisions | 5 |
| Current pump counts outside the configured range | 16 |
| Training window crossing the split | 1 |
| Training state duplicated in the holdout | 1 |
| Training | 1,285 |
| Holdout | 322 |

Source SHA-256 is `2a41795d1111339f93b04ca862e9c786c9a1ef1b5677eb52e803e56cf833fd5e`. The split manifest records every ID and reason. Repeated states inside each subset are counted. Case memory removes identical state/action/feedback records, retaining distinct observations or corrections. The test metrics count one vote per held-out row, including repeated states. The dataset lacks reliable per-unit sequence keys for the original experiment, so cooldown, integral state and reversals are evaluated on one ordered stream.

## Run the experiments

The [quick start](../README.md#run-locally) needs only NumPy. It compares the fixed policy, PID and a numeric similarity vote. The latter interpolates the outlet trajectory to 18 points and adds one vote for a matching lesson. Ties favour hold, then decrease. Its name in the trace is `Offline vote`.

### Train the SFT baseline

Use a separate GPU environment with PyTorch, Unsloth, Transformers, PEFT, bitsandbytes, datasets and TRL with `SFTConfig(max_length=...)` and `SFTTrainer(processing_class=...)`. No historical package lock or model weights were recovered. Use a local Qwen3-8B model directory to avoid an implicit model download.

```sh
python -m pip install -e .
python sft_qwen3_8b.py --model-name /models/Qwen3-8B-4bit \
  --data-path data/data_c2.json --output-dir outputs/lora \
  --lora-rank 128 --lora-alpha 256 --learning-rate 0.0001 \
  --num-train-epochs 10 --seed 3407 --skip-merged-save
```

The [training script](../sft_qwen3_8b.py) uses the same partition as evaluation. It saves the training IDs in `outputs/lora/split.json`. Its examples contain the state as input and the expert adjustment plus a short rationale as the target. The base model for CBPL remains frozen. Load the resulting adapter with its matching base model for the SFT endpoint only. A smaller `--per-device-train-batch-size` can reduce GPU memory use.

### Compare all methods

Install the dense retrieval dependencies in the evaluation environment. Provide the encoder and three local OpenAI-compatible chat endpoints. Copy [models.example.json](../configs/models.example.json) into `outputs/` and match the served model names. The client expects HTTP on 127.0.0.1 or ::1, JSON object responses and a `proposed_action` of −1, 0 or +1. It bypasses proxies and does not follow redirects. Use local servers that keep prompt contents local.

```sh
python -m pip install -e '.[dense]'
mkdir -p outputs
cp configs/models.example.json outputs/models.json
# Set the three served names in outputs/models.json before running.
python -m cbpl_paper replay --data data/data_c2.json \
  --encoder /models/local-1024d-encoder --models outputs/models.json \
  --out outputs/model-run
```

With models enabled, each test episode requires six chat requests. Errors and invalid responses stop the run. The client never substitutes a heuristic for a missing model. Partial traces remain available in the output folder. Start another run in a new directory.

| Method | Inputs and policy |
| --- | --- |
| Rule-Based | Recovered threshold rules, hard constraints, five-minute cooldown |
| PID | Discrete gains 1.2, 0.05 and 0.2, target 20 mg/m³, deadband ±2, unprojected |
| DeepSeek-R1 | Zero-shot seed rules and current state, no memory |
| Qwen3-8B SFT | State only, LoRA adapter trained on the training partition |
| RAG-Case | Five raw state/action examples and rationales, no feedback notes or guidebook |
| CBPL | Seed rules, guidebook, five annotated cases, current state and rule gate |
| No Revision | The fixed rule policy, as specified in the paper's ablation study |
| No Lesson Guidebook | Annotated cases retained, lessons omitted |
| No Retrieval | Lessons retained, no retrieved cases |

The four retrieval or guidebook variants share the same base Qwen endpoint. The standalone legacy scripts are separate utilities. In particular, the legacy provider clients can use external services. The unified replay does not use those clients.

### Feedback and power inputs

Both files are optional. Store sensitive inputs and traces under the ignored `outputs/` directory. Add `--feedback outputs/feedback.json` or `--power outputs/power.json` to the replay command when measured values are available.

- Feedback JSON has a `bounds` object with numeric `max_outlet`, `ph_min` and `ph_max`, plus an `observations` object keyed by training episode ID. Each observation contains an integer `attempted` action and numeric `outlet_after` and `ph_after` from the specified feedback window. IDs from outside training are rejected.
- The [retention code](../cbpl_paper/retention.py) tests both bounds inclusively. A failed case retains the attempted action, operator correction and a comparison with the closest earlier measured success when available. It learns the corrected action. Without matching observations it can record a disagreement with the fixed policy, but cannot infer a measured failure.
- Power JSON maps each pump count as a string to measured mean kW. If the curve is absent or lacks a predicted target, the method's mean power is `null`. No current power reading is reused as a counterfactual outcome.

## Scoring

Every run writes `manifest.json`, `predictions.jsonl`, `guidebook.json` and `metrics.json`. Only the fictional demo also writes `replay.html`. The experiment code does not read the [published CSVs](../results/published/).

- **Agreement** is the percentage of final actions matching the recorded operator action.
- **Compliance** is measured before and after projection against the reconstructed action set. For the fixed baseline the policy already includes its checks. Projected methods necessarily satisfy this implemented gate. The historical paper reports 98.70% for full CBPL. The original independent compliance calculation is unavailable, so these quantities cannot be assumed equivalent.
- **Switch** is the percentage of nonzero adjustments. **Chatter** counts adjacent opposite nonzero adjustments divided by the number of adjacent pairs. Holds break a reversal. Both are replay conventions.
- **Power** averages the supplied curve at the current count plus the final adjustment. The paper reports offline average power. These data cannot establish live energy savings.

## Verify the software

```sh
python -m pip install -e '.[test]' 'numpy<2' 'faiss-cpu==1.9.0.post1'
python -m pytest -q
python -m ruff check .
```

The tests exercise split isolation, training examples, rule projections, lesson updates, failure corrections, result-table transcription and all model interfaces. The model tests use real FAISS with deterministic test vectors and scripted responses. They do not measure language model performance. A numerical replication would require the original labelled split, encoder, checkpoints, inference and scoring configuration, matched post-action outcomes and power curves.
