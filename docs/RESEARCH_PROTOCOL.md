# Research audit and rerun protocol

The research tools are optional additions to the four-model pipeline. They do not
change human labels, weaken the ICD baseline, or establish improved clinical
performance. All tests and example runs use invented data. The real study requires
the team's private files and an approved local model/environment.

## What is verified

- The current parser reads the numeric `score` field, validates `[0,1]`, and fails
  on malformed output. There is no fallback score of 0.5 for parsing failures.
- Source evidence is matched on both patient and admission. Labels are loaded
  separately and are not included in model request fields. Tests cover wrong
  patients/admissions and injected annotation columns.
- The original multi-agent implementation averages available specialist scores;
  empty modalities are skipped. It performs a diagnosis-only call if all are absent.
- Original adaptive routing uses the inclusive band `[0.35, 0.65]`. A concentrated
  integrated score distribution can therefore route nearly everyone. Its costs
  include the initial call and every specialist invoked.
- The bounded evidence policy uses deterministic excerpts. It can omit clinical
  context, including qualifiers; it is not evidence that important facts survived.
  The full policy rejects oversized prompts instead of silently truncating them.
- Merge `3444365` was missing three imported source modules and failed test
  collection. Merge `153716f` restored them; that checkout passed 182 tests before
  the additional audit changes.

The HW1 notebook was also reviewed without executing it or reading cell outputs.
It constructs ICD-positive and ICD-negative sampling groups, initializes an
ICD-derived flag from group membership, and leaves a separate manual annotation
column for human review. That makes ICD enrichment and label visibility important
limitations. Agreement between human and ICD-derived labels does not establish
blinding, independence, or automated copying. The notebook's filtering function
also reassigns successive filters from the original frame, undoing earlier filters.
Do not silently regenerate the historical cohort with a corrected filter.

The full 203/51 files, original response logs, model digest, and predictions are not
bundled in Git. Reported original metrics cannot be independently reproduced from
aggregate metrics alone. In particular, hard decisions are insufficient to verify
AUROC. The existing 51-patient test set has already been inspected and must be
reported as an exposed retrospective evaluation set.

## Install and validate

```bash
source .venv/bin/activate
python -m pip install -r requirements-research.txt
python -m pytest -q
python run_experiment.py --size 12 --seed 6850
```

The research extra adds scikit-learn and its numerical dependencies for regularized
regression, calibration, and cross-validation. The original pipeline remains usable
with `requirements.txt`. Research tests explicitly skip if this extra is absent;
submission verification should install the research requirements and run all tests.

## Audit existing files first

Run only in the approved data environment. Paths below are illustrative:

```bash
python run_research.py audit \
  --hw1 data/hw1/member_a.csv data/hw1/member_b.csv \
  --output private/runs/hw1-audit
```

The report contains aggregate label agreement, missing annotations, duplicates,
cross-file overlap, note sizes, and input hashes. It does not print patient records.
It cannot establish whether a reviewer was blinded. Do not create an allegedly
independent subset by selecting only human/ICD disagreements or model errors.
Independent evaluation needs documented review provenance or new blinded review.

## Capture development inference

```bash
python run_research_inference.py \
  --cohort data/processed/stratified_development.csv --split development \
  --diagnoses data/source/diagnoses_icd.csv.gz \
  --dictionary data/source/d_icd_diagnoses.csv.gz --excel data/source/adrd_dx.xlsx \
  --notes data/source/discharge.csv.gz --radiology data/source/radiology.csv.gz \
  --medications data/source/prescriptions.csv.gz \
  --local-model YOUR_APPROVED_MODEL --model-revision VERIFIED_MODEL_DIGEST \
  --local-url http://127.0.0.1:11434 --context-tokens 32768 --approved-local \
  --evidence-policy full --output private/runs/development
```

Model revision is operator-supplied and must be checked against the server. This
command does not approve a model or environment. Optional source contracts are the
same as `run_real_experiment.py`. Omit unavailable sources; never invent procedures
or medication records to fill gaps. Review mappings against the actual exports.

The run captures:

- Original ICD, single-LLM, multi-agent, and adaptive predictions.
- Original specialist scores without additional inference calls.
- A structured candidate single-LLM assessment, evidence-only, notes-only, and
  diagnosis-only LLM ablations.
- Structured medication, radiology, procedure, and note assessments, and a
  synthesizer that combines those findings. Missing modalities incur no call.
- Full local requests/responses, parsing status, elapsed call time, usage, selected
  routes, human labels, input hashes, model configuration, and source hashes.

The candidate prompt distinguishes established dementia from suspicion, MCI,
delirium, family history, negation, and conflicting evidence. It requires exact
source quotes; fabricated quote strings fail validation. This does not prove that
the interpretation of a quote is correct. The target definition still requires
team review. The clinical distinctions follow the
[Alzheimer's Association diagnostic evaluation guideline](https://pmc.ncbi.nlm.nih.gov/articles/PMC12173843/).

All methods receive the same prepared evidence, with extra prompt space reserved
for the candidate instructions. `full` is the default. Opting into `bounded` changes
the observation policy and must be declared before final evaluation. A new shared
policy run is a controlled comparison, not an exact reproduction of an older run
with different prompts, source files, excerpt selection, or model weights.

Outputs are written into a new directory with private permissions. Existing runs
are never overwritten. Failed runs retain raw responses and partial records with
`status=failed`; selection and evaluation reject them. Do not publish these logs.
No automatic retries or resumptions are performed. Call logs distinguish attempts
from context failures before transmission; missing usage stays unknown.

## Select using development patients only

```bash
python run_research.py configure --family all --output private/runs/plan
python run_research.py select \
  --scores private/runs/development/scores.csv \
  --candidates private/runs/plan/candidates.json \
  --cost-penalty 0.02 --outer-folds 5 --inner-folds 3 --seed 6850 \
  --output private/runs/selection
```

Choose and freeze the candidate family and objective before looking at outcomes.
Separate `single`, `multi`, and `adaptive` families can be used for method-specific
comparisons. The default objective is balanced accuracy minus `0.02` times mean LLM
calls: two percentage points of balanced accuracy per additional call. This is a
research tradeoff, not a clinical utility function. Changing it after inspecting
results requires a new, explicitly exploratory analysis.

The candidate grid compares original/fitted thresholds, sigmoid calibration,
unweighted mean, maximum, nonnegative regularized weights, L2 logistic regression,
synthesis, modality ablations, and narrower/asymmetric adaptive bands. Selective
adaptive variants call notes only, notes plus radiology, or all available specialists.
No ICD code set or human label is learned or changed.

Nested stratified patient-level CV selects candidates and thresholds inside each
outer training fold. The outer predictions estimate the selection procedure. The
final model is refit on all development patients and saved as plain JSON. Inner-CV
selection tables and the cost plot are diagnostics, not unbiased final estimates.
Pooled out-of-fold AUROC compares scores from different fitted folds and should be
interpreted cautiously. This CV does not undo prior prompt development on these
patients. It is not an estimate of the entire historical research process.

Means/maxima exclude unavailable modalities; fitted weighted means renormalize
available weights. If no weighted evidence remains, these fitted aggregators use
the training-fold prevalence and record that policy. Logistic models use explicit
missingness indicators plus neutral numerical imputation. Neither mechanism turns
missing records into confirmed negative evidence. Training prevalence in an
enriched cohort is not population risk. The synthesizer falls back to an integrated
assessment if no specialist evidence exists.

## Freeze, then evaluate

Repeat the inference command with the same model, source policy, and code, changing:

```text
--cohort data/processed/stratified_test.csv --split test_exposed
--development data/processed/stratified_development.csv
--frozen private/runs/selection/frozen_selection.json
--output private/runs/test
```

The test runner rejects development overlap and a changed inference protocol. It
also executes the selected policy with fresh calls as `selected_live`. Adaptive
routing makes its initial call first and invokes specialists only when selected.
This supplies measured latency, tokens, calls, and routes. Component-cost replay
remains available for comparison but is explicitly labeled as replay.

```bash
python run_research.py evaluate \
  --scores private/runs/test/scores.csv \
  --frozen private/runs/selection/frozen_selection.json \
  --bootstrap 2000 --reference icd_baseline --seed 6850 \
  --output private/runs/evaluation
```

Use `test_untouched` only when its lack of prior exposure is documented. The software
cannot establish that historical fact. Evaluation checks protocol fingerprints,
uses saved binary decisions, and never fits against test labels.

Reports include accuracy, AUROC, average precision (step-weighted PR area),
sensitivity, specificity, PPV, NPV, F1, balanced accuracy, confusion matrices,
Brier scores, calibration bins, score distributions, and measured costs. Undefined
metrics are null. Raw scores are not assumed calibrated. The PR convention follows
[scikit-learn's average precision definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html).

The paired patient bootstrap resamples the same patients for every method and
reports undefined-replicate counts. Intervals condition on fitted models; they do
not include model-selection uncertainty, correct ICD enrichment, establish
population prevalence, or adjust for multiple comparisons. Small-sample intervals
and available-case specialist results must be presented with their limitations.
The implementation follows the principle that preprocessing and selection stay
inside training folds described in the
[scikit-learn leakage guidance](https://scikit-learn.org/stable/common_pitfalls.html).

Figures are exported as PDF and 300-dpi PNG, alongside tables, per-case predictions,
and all plot coordinates. Clinical-text-only ablations remove structured ICD inputs;
notes can still contain clinician-recorded diagnoses. Original and candidate
workflows run sequentially in fixed order and include cold starts. Do not attribute
small latency differences to methodology without counterbalanced repeat runs.
Compare live adaptive costs against full multi-agent costs; savings are not assumed.

## Remaining research handoff

Provide the approved cohort/source paths, original run configuration and model
digest, original continuous scores/responses, and annotation provenance. Preserve
all original artifacts. A stronger-model comparison needs a separately approved,
computationally feasible model and a separately frozen development run. No such
clinical experiment has been completed by the synthetic tests.
