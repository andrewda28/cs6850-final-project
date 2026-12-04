"""Capture original and candidate inference in a new private run directory."""

import argparse
import csv
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

from build_icd_code_set import build_icd_code_set
from recover_icd_versions import resolve_diagnoses
from run_research import metadata
from src.data_loader import load_hw1
from src.evidence import EvidenceSources, enrich_patients
from src.evidence_policy import prepare_evidence
from src.llm_client import LocalConfig, LocalClient
from src.models import ICDBaseline, SingleLLM, MultiAgent, AdaptiveAgent
from src.research.artifacts import RunDirectory
from src.research.audit import file_hash
from src.research.inference import (CRITERIA, PROMPT_VERSION, LoggedLocalClient,
                                    LiveSelected, candidate_predictions, prediction_row)
from src.research.selection import FittedCandidate
from src.schemas import Patient, Prediction, Usage


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("cohort", "diagnoses", "dictionary", "excel", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    for name in EvidenceSources.__dataclass_fields__:
        parser.add_argument(f"--{name.replace('_', '-')}", type=Path)
    parser.add_argument("--split", choices=("development", "test_exposed", "test_untouched"), required=True)
    parser.add_argument("--development", type=Path)
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--local-model", required=True)
    parser.add_argument("--model-revision", required=True, help="Immutable model digest/revision verified at the server")
    parser.add_argument("--approved-local", action="store_true")
    parser.add_argument("--local-url", default="http://127.0.0.1:11434")
    parser.add_argument("--context-tokens", type=int, required=True)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--evidence-policy", choices=("full", "bounded"), default="full")
    args = parser.parse_args(argv)
    config = LocalConfig(args.local_model, args.approved_local, args.local_url,
                         timeout_seconds=args.timeout, context_tokens=args.context_tokens)
    candidate_config = replace(config, max_tokens=768)
    cohort = load_hw1([args.cohort])
    frozen = None
    if args.split != "development":
        if args.development is None or args.frozen is None:
            parser.error("Test inference requires --development and --frozen")
        development = load_hw1([args.development])
        frozen = json.loads(args.frozen.read_text())
        if (cohort.development_ids & development.development_ids or
                cohort.development_ids & set(frozen.get("development_exclusion_ids", frozen["development_patient_ids"]))):
            raise ValueError("Development/test patient leakage")
    inputs = {name: str(getattr(args, name)) for name in ("cohort", "diagnoses", "dictionary", "excel")}
    sources = EvidenceSources(**{name: getattr(args, name) for name in EvidenceSources.__dataclass_fields__})
    source_paths = {**inputs, **{name: str(path) for name, path in asdict(sources).items() if path is not None}}
    source_hashes = {name: file_hash(path) for name, path in source_paths.items()}
    protocol = {"model": args.local_model, "model_revision": args.model_revision,
                "original_client": asdict(config), "candidate_client": asdict(candidate_config),
                "candidate_prompt_version": PROMPT_VERSION, "candidate_prompt": CRITERIA,
                "evidence_policy": args.evidence_policy,
                "icd_definition_sha256": {key: source_hashes[key] for key in ("dictionary", "excel")},
                "code_hashes": {str(p): file_hash(p) for p in sorted([
                    *Path('src').rglob('*.py'), Path('build_icd_code_set.py'), Path('recover_icd_versions.py')])},
                "runner_sha256": file_hash(__file__)}
    fingerprint = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    if frozen is not None and frozen.get("inference_protocol_sha256") != fingerprint:
        raise ValueError("Inference protocol differs from the frozen development run")
    patients, references = resolve_diagnoses(cohort, args.diagnoses)
    admissions = {p.patient_id: cohort.encounters[p.patient_id] for p in patients}
    patients, coverage = enrich_patients(patients, admissions, sources)
    # Reserve candidate prompt space before choosing shared evidence for all methods.
    reserved = len(CRITERIA.encode()) + 1024
    budget_config = replace(candidate_config, context_tokens=args.context_tokens - reserved)
    budget_client = LocalClient(budget_config)
    patients, evidence = prepare_evidence(patients, budget_client, SingleLLM(budget_client),
                                         MultiAgent(budget_client), policy=args.evidence_policy)
    if evidence["after"]["distinct_patients_over_budget"]:
        raise ValueError("Shared evidence exceeds the conservative context budget")
    verifier = LocalClient(candidate_config)
    for p in patients:
        integrated = SingleLLM(verifier).evidence_input(p)
        verifier.validate_context(integrated, CRITERIA + "\nAssessment scope: integrated evidence")
        for field, _ in MultiAgent.specialist_prompts:
            if getattr(p, field).strip():
                verifier.validate_context(Patient(p.patient_id, p.diagnoses, getattr(p, field)), CRITERIA + "\nAssessment scope: " + field)
    positive_codes = build_icd_code_set(args.excel, args.dictionary)
    store = RunDirectory(args.output)
    store.json("manifest.json", {"environment": metadata(), "protocol": protocol,
                                 "inference_protocol_sha256": fingerprint, "split": args.split,
                                 "input_paths": source_paths, "input_sha256": source_hashes,
                                 "selected_patients": len(cohort.encounters), "evaluated_patients": len(patients),
                                 "patient_ids": [p.patient_id for p in patients],
                                 "cohort_patient_ids": sorted(cohort.development_ids),
                                 "prediction_models": ["icd_baseline", "single_llm", "multi_agent", "adaptive_agent",
                                     "original_medication", "original_radiology", "original_procedure", "original_notes",
                                     "single_candidate", "evidence_only", "notes_only", "diagnosis_only_llm",
                                     "medication", "radiology", "procedure", "notes", "synthesizer_candidate"]
                                     + (["selected_live"] if frozen else []),
                                 "uncertain_exclusions": len(cohort.uncertain_ids),
                                 "unlabeled_exclusions": len(cohort.unlabeled_ids),
                                 "modality_coverage": coverage, "evidence": evidence,
                                 "candidate_prompt_reserve_bytes": reserved,
                                 "selection_sha256": file_hash(args.frozen) if args.frozen else None,
                                 "runtime_policy": "sequential per patient; fixed workflow order; no hidden retries; cold starts retained"})
    original = LoggedLocalClient(config, store.path / "original_calls.jsonl")
    candidate = LoggedLocalClient(candidate_config, store.path / "candidate_calls.jsonl")
    truth = {r.patient_id: r.label for r in references}
    models = [ICDBaseline(positive_codes, code_set_version="hw1-adrd-sd-ccw-provisional-v1"),
              SingleLLM(original), MultiAgent(original), AdaptiveAgent(original)]
    live = LiveSelected(FittedCandidate.restore(frozen["frozen_model"]), original, candidate, positive_codes) if frozen else None
    fields = ["patient_id", "split", "human_label", "model", "score", "predicted_label",
              "latency_seconds", "input_tokens", "output_tokens", "llm_calls", "human_review_seconds", "route", "status"]
    started = perf_counter()
    completed = 0
    try:
        with store.text_file("scores.csv", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for p in patients:
                original.history.clear()
                candidate.history.clear()
                for model in models:
                    first_call = len(original.history)
                    prediction = model.predict(p)
                    writer.writerow(prediction_row(prediction, truth[p.patient_id], args.split))
                    if model.name == "multi_agent":
                        events = iter(original.history[first_call:])
                        for field, _ in MultiAgent.specialist_prompts:
                            name = "original_" + {"clinical_text": "notes"}.get(field, field.removesuffix("_text"))
                            if getattr(p, field).strip():
                                event = next(events)
                                detail = Prediction(p.patient_id, name, event["score"], int(event["score"] >= .5),
                                                    event["latency_seconds"], Usage(**event["usage"]), "original_specialist")
                                writer.writerow(prediction_row(detail, truth[p.patient_id], args.split))
                            else:
                                writer.writerow({"patient_id": p.patient_id, "split": args.split,
                                                 "human_label": truth[p.patient_id], "model": name,
                                                 "status": "missing_evidence", "score": "", "llm_calls": 0,
                                                 "input_tokens": 0, "output_tokens": 0, "latency_seconds": 0,
                                                 "human_review_seconds": 0})
                    handle.flush()
                integrated = SingleLLM(candidate).evidence_input(p)
                for prediction in candidate_predictions(p, candidate, integrated):
                    if isinstance(prediction, dict):
                        writer.writerow({"patient_id": p.patient_id, "split": args.split,
                                         "human_label": truth[p.patient_id], "input_tokens": 0,
                                         "output_tokens": 0, "latency_seconds": 0,
                                         "human_review_seconds": 0, **prediction})
                    else:
                        writer.writerow(prediction_row(prediction, truth[p.patient_id], args.split))
                    handle.flush()
                if live is not None:
                    writer.writerow(prediction_row(live.predict(p), truth[p.patient_id], args.split))
                    handle.flush()
                completed += 1
                print(f"Completed {completed}/{len(patients)} patients", flush=True)
    except Exception:
        store.json("status.json", {"status": "failed", "completed_patients": completed,
                                   "wall_seconds": perf_counter() - started,
                                   "note": "Partial artifacts retained; do not treat as a complete comparison"})
        raise RuntimeError("Research inference failed; inspect restricted run artifacts") from None
    else:
        store.json("status.json", {"status": "complete", "completed_patients": completed,
                                   "wall_seconds": perf_counter() - started})
    finally:
        original.close()
        candidate.close()


if __name__ == "__main__":
    main()
