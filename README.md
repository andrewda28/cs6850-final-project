# CS 6850: AD/ADRD identification

This Cornell research project compares four ways to identify Alzheimer's disease
and related dementias from electronic health records: ICD codes, a single LLM,
four specialist LLM roles, and adaptive escalation.

The repository includes the experiment code and synthetic fixtures. It does not
include MIMIC records, clinical code definitions, model weights, or research results.
The roughly 200 human-labeled HW1 patients are development data. An independent
final test cohort must exclude every patient used during development.

## Start here

Use Python 3.11 or newer. Run these commands from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python run_experiment.py --size 12 --seed 6850
```

The last command runs all four methods on the same 12 invented patients using a
mock LLM. It tests the pipeline; its metrics are not clinical results. Mock scores
are deterministic values derived from patient IDs and roles. Mock calls use zero
tokens because no inference occurs.

For the actual experiment, follow [docs/RUNBOOK.md](docs/RUNBOOK.md). It lists the
required files, source mappings, and commands for baseline-only and full runs.
The code runs from a terminal on a machine approved for the data. No notebook,
frontend, database, or agent framework is required.

## Where the code lives

| File or directory | Purpose |
| --- | --- |
| `src/schemas.py` | Patient, evidence, reference label, prediction, and usage records |
| `src/data_loader.py` | Read the confirmed HW1 export format |
| `src/patient_evidence.py` | Attach medication, radiology, procedure, and note exports by patient and admission |
| `src/sampling.py` | Seeded patient-level sampling after development exclusions |
| `src/validation.py` | Reject duplicate patients, missing predictions, and cohort leakage |
| `src/llm_client.py` | Mock and approved local model clients |
| `src/models/` | The four classifiers and their shared interface |
| `src/evaluation.py` | Classification metrics, latency, token counts, calls, and review effort |
| `src/experiment.py` | Run each classifier on one shared cohort |
| `run_experiment.py` | Synthetic experiment entry point |
| `run_real_experiment.py` | Independent test or retrospective HW1 evaluation |
| `tests/` | Tests using invented records and model responses |

The core library uses the Python standard library. Data scripts use pandas and
openpyxl; plotting uses matplotlib; tests use pytest.

## How the four methods work

Every classifier implements `predict(patient) -> Prediction` and `describe()`.

1. **ICD baseline:** exact `(system, code)` matches against a supplied, reviewed
   code set. The score is binary. `build_icd_code_set.py` expands the team's reviewed
   prefixes using the supplied diagnosis dictionary before classification.
2. **Single LLM:** one call with the diagnoses and all available evidence.
3. **Multi-agent:** four calls, each with the diagnoses and one evidence type:
   medications, radiology, procedures, or clinical notes. The final score is their
   arithmetic mean, with weight `0.25` each. Calls run sequentially by default;
   `--parallel-agents` runs them concurrently if the backend supports it.
4. **Adaptive:** one integrated call first. A score in `[0.35, 0.65]` triggers the
   four specialists, whose mean replaces the first score. This costs one or five
   LLM calls. A separate approved model can be supplied through `expensive_client`.

These methods use pretrained models for inference. There is no fine-tuning,
learned weighting, or additional adjudicator. The default classification threshold
is `0.5`. Tune prompts, thresholds, and the ambiguity band on development data,
then freeze them before final evaluation. Scores are not calibrated probabilities,
and the ambiguity band is a heuristic rather than a validated uncertainty measure.

All LLM methods receive the same available evidence. The loader selects rows by
both patient and admission and excludes reviewer annotations from model fields.
The current scope is retrospective admission-level classification; it does not
apply a prospective timestamp cutoff. Missing evidence is explicitly marked.

## Patient and prediction records

These are internal Python records, not MIMIC table definitions:

- `Patient` contains a patient ID, versioned diagnoses, clinical text, an optional
  admission ID, and optional `PatientEvidence` for the four evidence types.
- `ReferenceLabel` contains the patient ID, reviewed binary label, and review time.
  Class `1` means AD/ADRD under the team's agreed rubric. Labels stay separate from
  model inputs.
- `Prediction` contains the patient ID, model name, score, binary decision,
  elapsed time, usage, and workflow route.
- `Usage` counts input tokens, output tokens, LLM calls, and human review seconds.
  Missing measurements are `None`; an unknown component makes its total unknown.

Use exactly one `Patient` per person. Resolve encounter selection upstream.
Duplicate identities and missing or extra predictions stop evaluation. Patient IDs
are omitted from local model prompts, but clinical text may still contain sensitive
information and must remain in the approved environment.

## Local LLM setup

The local adapter expects `POST /v1/chat/completions` with `model`, `messages`,
`temperature`, `seed`, and `max_tokens`. The response must contain JSON such as
`{"score": 0.7}` in `choices[0].message.content`. Token counts come from
`usage.prompt_tokens` and `usage.completion_tokens`; missing counts remain unknown.
Malformed or incomplete responses stop the run without logging their contents.

After the model and environment have institutional approval:

```bash
python run_experiment.py --backend local \
  --local-model YOUR_APPROVED_MODEL_ID --approved-local \
  --local-url http://127.0.0.1:8000
```

This command still uses synthetic fixtures. `--approved-local` acknowledges
existing approval; it does not grant it. The adapter accepts only explicit loopback
HTTP origins, disables proxies and redirects, and does not retry requests. Verify
that the server itself runs locally and has an appropriate logging policy.

Generation defaults are temperature `0`, seed `0`, and 128 output tokens. A seed
alone does not guarantee identical results across backends. Check the model's
context budget and note-selection policy before using long records. Failed-run
costs are not persisted, and no partial comparative report is produced.

## HW1 and test data

```python
from src.data_loader import load_hw1

# Illustrative paths; use the team's exports in approved storage.
development = load_hw1(["data/hw1/member_a.csv", "data/hw1/member_b.csv"])
development_ids = development.development_ids
references = development.references
```

The loader reads the confirmed manual annotation header, `HUMAN_LABEL_COLUMN`,
not ICD-derived labels. All supplied patients enter the development exclusion set,
including uncertain (`-1`) and unlabeled cases. Only binary labels enter
`references`. HW1 review time is unknown. Include every teammate's exports and any
patients used for later tuning before selecting the final test cohort.

HW1's `all_icd_codes` omits ICD versions. Supply a source-verified mapping from
`(subject_id, hadm_id)` to tuples of `DiagnosisCode` before calling
`development.to_patients(diagnoses_by_encounter)`. Codes must match the exported
list; missing mappings cannot become negative baseline cases. The original
notebook's prefix matching must be reconciled with the reviewed code dictionary.

The loader rejects duplicate identities. The separate `merge_hw1.py` utility
combines matching records, writes a duplicate audit, and marks annotation conflicts
uncertain. Review that audit and resolve overlaps before treating its output as
final development data. To review a prepared assignment file, run:

```bash
python review_patients.py data/processed/review_assignments/YOUR_NAME_review.csv
```

Before a research run, confirm source-column mappings, encounter selection,
observation windows, the clinical target definition, the complete exclusion list,
and the human-review rubric. Sample first, then obtain test labels; never tune on
the test labels. The independent cohort tool samples from positive/negative enriched
source groups, so report that design. A retrospective HW1 split is not an
independent final test set if those patients were already used in development.

The real-data runner excludes uncertain test labels from binary metrics and reports
how many were excluded. Shared annotation effort includes those reviews. Keep the
cohort manifest, source commit, dependency versions, model revision, prompts, and
configuration with the run in ignored storage.

## Evaluation

Reports include AUROC, sensitivity, PPV, specificity, accuracy, F1, and confusion
matrices with true labels as rows: `[[TN, FP], [FN, TP]]`. AUROC handles tied scores
using average ranks. Undefined ratios and single-class AUROC are `null`, not zero.

Costs include total and mean prediction latency, token counts, call counts, and
route counts. Adaptive costs include both stages. Prediction latency excludes
loading and evaluation; declare a warm-up and model-order policy before timing
research runs. Shared reference-label review effort appears in each model report
for context and must not be added across models. Current classifiers perform no
human adjudication, so model-specific review effort is zero. Confidence intervals
and statistical comparisons are not implemented.

## Team responsibilities

| Owner | Responsibility |
| --- | --- |
| Data integration | Source mappings, encounter policy, development exclusions, and cohort files |
| Annotation | Clinical definition, ICD code set, reviewed labels, disagreements, and review time |
| Models | Prompts, thresholds, specialist aggregation, escalation, and backend configuration |
| Evaluation | Shared cohort checks, metric conventions, cost accounting, and reproducible runs |
| Everyone | Code review, synthetic tests, and documenting assumptions and limitations |

Agree on the person responsible for each handoff before the final run.

## Keeping data out of Git

Use ignored `data/`, `private/`, or `restricted/` directories for inputs and
`outputs/`, `results/`, or `artifacts/` for outputs. Data formats, notebooks, logs,
credentials, and environment files are ignored. Do not force-add them. Synthetic
fixtures live in Python source; tests require no MIMIC files or model server.

Ignore rules do not remove already tracked files or inspect their contents. Review
staged changes before committing, and keep patient text and identifiers out of
code, issues, and PRs. Aggregate research outputs also need review before release.
