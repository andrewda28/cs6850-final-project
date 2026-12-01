# Running the repaired four-model workflow

The code supports an ICD baseline, one LLM call, four specialist LLM calls, and
adaptive escalation. These are inference workflows using an existing model.
There is no LLM training, learned weighting, or Doctor adjudicator. Specialist
scores use equal weights of 0.25. A validated clinical model and real results are
not supplied by the repository.

## 1. Check the software using synthetic data

From the repository root:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python run_experiment.py --size 12 --seed 6850
python run_experiment.py --size 12 --seed 6850 --parallel-agents
```

The fixture includes invented evidence for all four specialists. All four methods
use the same sampled patients. Mock scores are arbitrary and must not appear as
clinical findings in the presentation. Tests also exercise the real-file runner
with invented CSVs, a synthetic code workbook, and a fake LLM client.

## 2. Prepare and review the actual cohort in the approved environment

Use the team's merge, exclusion, cohort preparation, and annotation tools to
prepare the files below. Keep all real files under ignored storage.

The independent path expects these files in `--data-dir` (default `data/processed`):

- `test_cohort.csv`: one selected admission per patient, including `subject_id`,
  `hadm_id`, `all_icd_codes`, and the selected discharge `text`.
- `test_reference_labels.csv`: matching patient/admission keys, `human_label`
  (`0`, `1`, or `-1`), and `review_seconds`. Blank effort stays unknown.
- `development_exclusions.csv`: every development `subject_id`, including uncertain
  cases and anyone used for tuning. A label is never passed to an LLM.

The current independent runner explicitly excludes reviewed `-1` cases from binary
evaluation and reports the excluded count. Document this policy and its possible
selection bias. It counts annotation effort for the entire reviewed cohort,
including those cases, separately from effort for the evaluated subset.

The `--stratified` path instead reads `stratified_development.csv` and
`stratified_test.csv`, both with the confirmed HW1 human-label column. This is a
retrospective HW1 analysis. It does not establish an independent final test cohort
when those patients were previously exposed during development. The runner derives
cohort sizes from files rather than assuming a historical size or exclusion count.

The team's independent sampler selects from positive/negative enriched source
groups. Report that sampling design when presenting metrics. Do not describe the
sample as an unstratified population-random cohort.

## 3. Run the ICD baseline alone

```bash
python run_real_experiment.py \
  --baseline-only \
  --data-dir data/processed \
  --diagnoses data/source/diagnoses_icd.csv.gz \
  --dictionary data/source/d_icd_diagnoses.csv.gz \
  --excel data/source/adrd_dx.xlsx
```

These are illustrative paths to team-provided files, not bundled datasets.
The ICD definition workbook and dictionary supply the code definitions. The
diagnosis source restores code versions for the selected patient/admission.
No medication, radiology, procedure, note exports, or LLM server are needed for
baseline-only mode. Add `--stratified` only for the retrospective analysis.

## 4. Map specialist evidence and run all four methods

The following are explicit export contracts based on the team's integration code,
not permission to assume any arbitrary MIMIC source has these exact fields.
Verify each source mapping before using restricted data. Inputs may be CSV or
CSV.gz. All evidence rows need `subject_id` and `hadm_id`.

| Export | Evidence columns consumed |
| --- | --- |
| Medications | `medication`, or `drug` with `--medication-column drug` |
| Radiology | `text` |
| Procedures | `icd_code`, `icd_version` |
| Procedure dictionary | `icd_code`, `icd_version`, `long_title` |
| Notes | `text` |

Rows stream into buckets for the selected `(subject_id, hadm_id)` pairs. Other
patients/admissions never enter the prompt. Only the listed evidence fields are
serialized, never identifier columns, human labels, or reviewer reasoning. This
does not sanitize identifying information embedded inside source clinical text.
Procedure dictionary keys must be unique and selected procedures must resolve.
Missing modality rows remain explicitly missing evidence, not negative findings.
The selected discharge note remains available even if the additional note export
has no matching rows. Header-only modality exports are accepted for genuinely
unavailable modalities, which should be reported with the experiment.

```bash
python run_real_experiment.py \
  --data-dir data/processed \
  --diagnoses data/source/diagnoses_icd.csv.gz \
  --dictionary data/source/d_icd_diagnoses.csv.gz \
  --excel data/source/adrd_dx.xlsx \
  --medications data/source/medications.csv.gz \
  --radiology data/source/radiology.csv.gz \
  --procedures data/source/procedures.csv.gz \
  --procedure-dictionary data/source/d_icd_procedures.csv.gz \
  --notes data/source/notes.csv.gz \
  --local-model YOUR_APPROVED_MODEL_ID \
  --approved-local
```

The old `--excel_medications`, `--excel_radiology`, `--excel_procedures`,
`--excel_procedures_dict`, and `--excel_notes` flags remain aliases, but these
specialist sources are CSV exports, not Excel workbooks.

Run the approved model server at the configured loopback address first. The server
must implement the JSON response contract described in the root README. The code
does not select or start an actual model server. Keep `--parallel-agents` off unless
that backend supports simultaneous inference; sequential execution is the default.
Parallel execution changes scheduling, not call counts or aggregation.

## Method and reporting conventions

- **ICD:** uses the supplied versioned diagnosis definition.
- **Single LLM:** receives diagnoses plus all selected evidence in one prompt.
- **Multi-agent:** four prompts receive the same diagnoses plus their assigned
  medication, radiology, procedure, or note evidence. Arithmetic mean combines scores.
- **Adaptive:** the single prompt runs first. Scores in the inclusive ambiguity
  band (default 0.35–0.65) trigger four specialists. Their mean replaces the initial
  score. The workflow counts one call for easy cases and five for escalated cases.

All workflows use the same cohort and source evidence. There is no automatic
clinical validation of the prompts, scores, or default thresholds. Tune them on
development patients, then freeze them before final evaluation.

Evidence is scoped to the selected admission for retrospective classification.
There is no prospective timestamp cutoff. Do not claim early prediction or causal
effects. A prospective design needs an explicit index time and source timestamps.

Reports include discrimination/classification metrics, confusion matrices, latency,
token usage, LLM calls, review effort, routes, and model configuration. Model errors
abort the run rather than producing a report with silently missing predictions.
Baseline reports use `test_icd_baseline_results.json`; full independent reports use
`final_experiment_results.json`. Retrospective filenames start with `stratified_`.
All reports remain under the ignored data directory.

## Statements for the presentation

You can describe the four implemented inference workflows, the admission-scoped
inputs, explicit development exclusions, cost accounting, and synthetic regression
testing. Explain that equal weighting is a current method choice rather than a
trained model. Label retrospective HW1 analysis separately from independent testing.

Synthetic test success establishes that the software behaves as tested. It does
not establish sensitivity, specificity, or an advantage over the ICD baseline on
actual patients. Insert clinical performance and timing results only after an
approved model run on the reviewed cohort. No actual comparative LLM results were
available when this repair was implemented.
