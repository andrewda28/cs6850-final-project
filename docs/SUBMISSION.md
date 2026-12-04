# Submission guide

The code implements all four reference approaches, shared schemas, patient-level
sampling and leakage checks, metrics, cost accounting, a local/mock LLM adapter,
and a common experiment runner. Optional research tools add development-only
selection, frozen evaluation, private response capture, confidence intervals, and
figures. The test fixtures and model responses used for verification are synthetic.

This makes the software available for review. It does not establish that the
clinical experiment or the course's final report is complete.

## Verify the code submission

Use Python 3.13 with Git installed (the ignore-rule test uses it), and run from the
repository root:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-research.txt
python -m pytest -q
python run_experiment.py --size 12 --seed 6850
```

All tests must pass without skipped research tests. The demo must identify its
output as synthetic and report all four models on the same 12 patients. Neither
command needs a model server, credentials, or MIMIC data.

Submit the reviewed Git commit or an archive made from that commit. Include source,
tests, requirements, README, AGENTS.md, and docs. Exclude the virtual environment,
private files, patient data, local model weights, and generated results. An archive
without Git history records its commit and working-tree status as unknown; retain
the archive's source commit and checksum with the handoff. Research inference also
records source-code hashes.

## Complete the research deliverables

Keep the following inputs and their provenance in the approved environment.
An individual HW1 export cannot replace the complete team cohort. Reconstructing
a split from exports does not establish that it matches the original patient
manifest, even when cohort counts and aggregate results agree:

- Full development and evaluation cohorts, including the complete exclusion list
  and annotation provenance. Keep unresolved labels explicit.
- Source diagnosis records, the diagnosis dictionary and reviewed ICD workbook,
  plus the evidence exports used by the protocol.
- Original continuous predictions, decisions, response logs if retained, and
  the run configuration. Record unavailable historical artifacts as unavailable.
- The approved local model identifier and immutable revision, server settings,
  and the machine where restricted-data inference is permitted.

Follow [RESEARCH_PROTOCOL.md](RESEARCH_PROTOCOL.md) to audit inputs, capture
development inference, select/freeze a policy, and evaluate it with fresh calls.
Retain the manifests, raw responses, aligned predictions, environment records,
aggregate metrics, costs, intervals, and figures in approved private storage.
Recompute reported metrics from the saved predictions before finalizing the report.

The previously examined 51-patient cohort is a retrospective evaluation set.
Do not describe it as an untouched independent test set. A new independent claim
requires an independently sampled cohort and documented human review. Thresholds,
weights, calibration, and routing must be chosen using development data only.

## What the report and presentation can claim

Describe the implemented methods, synthetic verification, and verified data-audit
findings. Use actual, reproducible clinical results only when their artifacts are
available. Synthetic scores cannot stand in for missing results. Do not claim
improved accuracy, clinical validity, independence of labels, or runtime savings
from passing software tests.

Separate results from limitations: ICD-based sampling, reviewer visibility of
ICD-derived labels, prior test exposure, small cohort size, missing modalities,
evidence truncation, and unknown review effort can affect interpretation. Review
the final report, presentation, required grading files, and submission channel
against the course template/rubric; those are separate from the source-code review.
