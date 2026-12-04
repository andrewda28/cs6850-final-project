"""Opt-in local response capture and evidence-grounded candidate prompts.

Logs contain restricted evidence and responses. Use only a private run directory
inside the approved data environment. Original classifier prompts stay unchanged.
"""

import io
import json
import os
from dataclasses import asdict, replace
from time import perf_counter

from src.llm_client import LocalClient
from src.schemas import Patient, Prediction, Usage

PROMPT_VERSION = "documented-dementia-evidence-v1"
CRITERIA = """Research classification target: documented current or established pre-existing
Alzheimer's disease or a related dementia in this patient at the selected admission.
First extract explicit evidence, then assign support for that target. Distinguish:
(1) an established patient diagnosis or documented chronic cognitive decline with
loss of independence; (2) suspected dementia without confirmation; (3) mild cognitive
impairment without established dementia; (4) acute delirium; (5) unrelated cognitive
symptoms. Delirium may coexist with dementia; do not let either erase the other.
Apply negation and attribution: family history is not the patient's diagnosis.
A historical established dementia diagnosis may remain relevant; a ruled-out or
negated diagnosis is not positive evidence. Distinguish conflicting statements from
missing information. Medication, imaging, age, a procedure, or a nonspecific symptom
alone does not establish dementia. Missing modalities are not evidence against it.
Use only the supplied evidence. Do not infer undocumented decline or interpret an
unrecognized diagnosis code by guessing. Your score is support for the stated target,
not confidence that your own response is correct. Do not automatically use 0.5 on
uncertain cases; explain the evidence limitations in the structured fields.
Return a JSON object with score in [0,1], status (established, suspected, mci,
delirium, no_support, insufficient, or conflicting), supporting_quotes and
opposing_quotes (arrays of exact substrings copied from the supplied clinical text),
and limitations (a short string). Quotes must preserve negation and who the finding
refers to. When clinical text is absent, use empty quote arrays.
"""
STATUSES = {"established", "suspected", "mci", "delirium", "no_support", "insufficient", "conflicting"}
SYNTHESIS_ROLE = (
    "Synthesize the supplied structured specialist findings. Resolve conflicting evidence and distinguish "
    "missing information from negative evidence. Do not count repeated diagnosis codes as independent "
    "corroboration. Assess documented current or pre-existing dementia; distinguish MCI and delirium. "
    'Return only JSON with score in [0,1].'
)


class CaptureOpener:
    def __init__(self, original):
        self.original, self.body = original, None
        self.attempted = False

    def open(self, request, timeout):
        self.attempted = True
        with self.original.open(request, timeout=timeout) as response:
            self.body = response.read()
        return io.BytesIO(self.body)


class LoggedLocalClient(LocalClient):
    def __init__(self, config, log_path):
        super().__init__(config)
        fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        self.log = os.fdopen(fd, "w")
        self.history = []
        self.last_content = None

    def score(self, patient, role):
        original = self._opener
        capture = CaptureOpener(original)
        self._opener = capture
        started = perf_counter()
        event = {"patient_id": patient.patient_id, "role": role, "client": self.describe(),
                 "request": self._payload(patient, role), "status": "failed", "usage": None}
        try:
            response = super().score(patient, role)
            event.update(status="numeric_score_valid", score=response.score, usage=asdict(response.usage))
            body = json.loads(capture.body)
            self.last_content = json.loads(body["choices"][0]["message"]["content"])
            return response
        finally:
            self._opener = original
            event["latency_seconds"] = perf_counter() - started
            event["request_attempted"] = capture.attempted
            event["raw_response"] = capture.body.decode("utf-8", errors="replace") if capture.body else None
            # Flush even failed parsing so incurred calls and raw responses remain auditable.
            self.log.write(json.dumps(event, allow_nan=False) + "\n")
            self.log.flush()
            self.history.append(event)

    def close(self):
        self.log.close()


def structured_assessment(client, patient, perspective="integrated evidence"):
    response = client.score(patient, CRITERIA + "\nAssessment scope: " + perspective)
    content = client.last_content
    try:
        if content["status"] not in STATUSES or not isinstance(content["limitations"], str):
            raise ValueError
        for field in ("supporting_quotes", "opposing_quotes"):
            quotes = content[field]
            if not isinstance(quotes, list) or any(
                not isinstance(q, str) or not q.strip() or q not in patient.clinical_text for q in quotes
            ):
                raise ValueError
    except (KeyError, TypeError, ValueError):
        raise RuntimeError("Invalid structured evidence; raw response retained privately") from None
    return response, content


def prediction_row(prediction, label, split, *, status="complete"):
    return {"patient_id": prediction.patient_id, "split": split, "human_label": label,
            "model": prediction.model_name, "score": prediction.score,
            "predicted_label": prediction.predicted_label, "latency_seconds": prediction.latency_seconds,
            **asdict(prediction.usage), "route": prediction.route, "status": status}


def candidate_predictions(patient, client, integrated_input):
    """Yield grounded single, input ablations, specialists, and a synthesizer candidate."""
    for name, view in (
        ("single_candidate", integrated_input),
        ("evidence_only", replace(integrated_input, diagnoses=())),
        ("notes_only", Patient(patient.patient_id, clinical_text=patient.clinical_text)),
        ("diagnosis_only_llm", Patient(patient.patient_id, patient.diagnoses)),
    ):
        started = perf_counter()
        result, _ = structured_assessment(client, view)
        yield Prediction(patient.patient_id, name, result.score, int(result.score >= .5),
                         perf_counter() - started, result.usage, "structured_single")
    findings, total_usage = {}, Usage()
    ensemble_started = perf_counter()
    for name, field in (("medication", "medication_text"), ("radiology", "radiology_text"),
                        ("procedure", "procedure_text"), ("notes", "clinical_text")):
        text = getattr(patient, field)
        if not text.strip():
            # Explicit unavailable modality: no inference and no fabricated neutral prediction.
            yield {"model": name, "status": "missing_evidence", "score": "", "llm_calls": 0}
            continue
        started = perf_counter()
        view = Patient(patient.patient_id, patient.diagnoses, text)
        result, content = structured_assessment(client, view, name)
        findings[name] = content
        total_usage += result.usage
        yield Prediction(patient.patient_id, name, result.score, int(result.score >= .5),
                         perf_counter() - started, result.usage, "structured_specialist")
    if findings:
        view = Patient(patient.patient_id, patient.diagnoses, json.dumps(findings))
        result = client.score(view, SYNTHESIS_ROLE)
        yield Prediction(patient.patient_id, "synthesizer_candidate", result.score,
                         int(result.score >= .5), perf_counter() - ensemble_started,
                         total_usage + result.usage, "specialists_then_synthesis")
    else:
        result, _ = structured_assessment(client, integrated_input)
        yield Prediction(patient.patient_id, "synthesizer_candidate", result.score,
                         int(result.score >= .5), perf_counter() - ensemble_started,
                         result.usage, "integrated_fallback_no_specialist_evidence")


class LiveSelected:
    """Execute the frozen score combiner/routing policy with fresh measured calls."""

    name = "selected_live"

    def __init__(self, fitted, original_client, candidate_client, positive_codes=None):
        self.fitted, self.original, self.candidate = fitted, original_client, candidate_client
        self.positive_codes = positive_codes

    def _feature(self, patient, name):
        from src.models import SingleLLM, MultiAgent, AdaptiveAgent, ICDBaseline
        if name == "icd_baseline":
            if self.positive_codes is None:
                raise ValueError("Live ICD routing requires the frozen reviewed code set")
            result = ICDBaseline(self.positive_codes, code_set_version="hw1-adrd-sd-ccw-provisional-v1").predict(patient)
            return result.score, result.usage
        if name.startswith("original_"):
            field = {"original_medication": "medication_text", "original_radiology": "radiology_text",
                     "original_procedure": "procedure_text", "original_notes": "clinical_text"}.get(name)
            if field is None:
                raise ValueError("Unknown original specialist")
            if not getattr(patient, field).strip():
                return float("nan"), Usage()
            model = MultiAgent(self.original)
            active = [f for f, _ in model.specialist_prompts if getattr(patient, f).strip()]
            view, role = model.evidence_inputs(patient)[active.index(field)]
            result = self.original.score(view, role)
            return result.score, result.usage
        original_models = {"single_llm": SingleLLM, "multi_agent": MultiAgent, "adaptive_agent": AdaptiveAgent}
        if name in original_models:
            result = original_models[name](self.original).predict(patient)
            return result.score, result.usage
        integrated = SingleLLM(self.candidate).evidence_input(patient)
        views = {"single_candidate": integrated, "evidence_only": replace(integrated, diagnoses=()),
                 "notes_only": Patient(patient.patient_id, clinical_text=patient.clinical_text),
                 "diagnosis_only_llm": Patient(patient.patient_id, patient.diagnoses)}
        modalities = {"medication": "medication_text", "radiology": "radiology_text",
                      "procedure": "procedure_text", "notes": "clinical_text"}
        if name == "synthesizer_candidate":
            findings, usage = {}, Usage()
            for perspective, field in modalities.items():
                text = getattr(patient, field)
                if text.strip():
                    result, content = structured_assessment(self.candidate,
                        Patient(patient.patient_id, patient.diagnoses, text), perspective)
                    findings[perspective] = content
                    usage += result.usage
            if not findings:
                result, _ = structured_assessment(self.candidate, integrated)
                return result.score, result.usage
            result = self.candidate.score(Patient(patient.patient_id, patient.diagnoses, json.dumps(findings)), SYNTHESIS_ROLE)
            return result.score, usage + result.usage
        if name in modalities:
            text = getattr(patient, modalities[name])
            if not text.strip():
                return float("nan"), Usage()
            view, perspective = Patient(patient.patient_id, patient.diagnoses, text), name
        elif name in views:
            view, perspective = views[name], "integrated evidence"
        else:
            raise ValueError("Frozen live policy contains an unsupported feature")
        response, _ = structured_assessment(self.candidate, view, perspective)
        return response.score, response.usage

    def predict(self, patient):
        import numpy as np
        started = perf_counter()
        c = self.fitted.candidate
        values = np.full((1, len(c.features)), np.nan)
        usage = Usage()
        routed = False
        for i, feature in enumerate(c.features):
            if c.kind == "adaptive" and i > 0:
                routed = bool(self.fitted.routes(values)[0])
                if not routed:
                    break
            value, cost = self._feature(patient, feature)
            values[0, i] = value
            usage += cost
        score = float(self.fitted.scores(values)[0])
        route = ("single_to_multi" if routed else "single_only") if c.kind == "adaptive" else "frozen_combiner"
        if c.kind in {"mean", "max", "weighted"}:
            weights = self.fitted.weights if self.fitted.weights is not None else np.ones(values.shape[1])
            if not ((~np.isnan(values)) * weights).sum():
                route = "training_prevalence_fallback"
        return Prediction(patient.patient_id, self.name, score, int(score >= self.fitted.threshold),
                          perf_counter() - started, usage, route)
