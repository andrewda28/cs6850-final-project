"""Specialized role-based AD/ADRD ensemble."""

from time import perf_counter

from src.llm_client import LLMClient
from src.models.base import ScoredClassifier
from src.schemas import Patient, Prediction, Usage


class MultiAgent(ScoredClassifier):

    specialist_prompts = (
        ("medication_text", """
        Medication Review Agent.

        Assess medication evidence supporting or
        opposing AD/ADRD.

        Consider donepezil, memantine, rivastigmine,
        galantamine, lecanemab, and donanemab.

        Missing medication evidence does not rule
        out dementia.
        """),
        ("radiology_text", """
        Radiology Review Agent.

        Assess imaging evidence of chronic
        neurodegenerative disease.

        Consider hippocampal atrophy, temporal
        lobe atrophy, cerebral volume loss,
        and chronic microvascular disease.

        These findings alone do not establish
        a dementia diagnosis.
        """),
        ("procedure_text", """
        Procedure and Clinical Workup Agent.

        Assess procedures and diagnostic workups
        for evidence supporting AD/ADRD.

        Consider neurological evaluations,
        lumbar puncture, EEG, and cognitive testing.

        Distinguish chronic cognitive impairment
        from isolated acute delirium.
        """),
        ("clinical_text", """
        Clinical Notes Agent.

        Assess clinician documentation for
        evidence supporting or opposing AD/ADRD.

        Consider dementia diagnoses, memory
        complaints, caregiver concerns,
        impaired daily functioning, and
        progressive cognitive decline.
        """),
    )
    diagnosis_role = "Diagnosis code review. No specialist text evidence is available."

    def __init__(
        self,
        client: LLMClient,
        *,
        threshold: float = 0.5
    ):
        super().__init__("multi_agent", threshold)
        self.client = client

    def evidence_inputs(self, patient: Patient) -> list[tuple[Patient, str]]:
        inputs = [
            (Patient(patient.patient_id, patient.diagnoses, text), role)
            for field, role in self.specialist_prompts
            if (text := getattr(patient, field)).strip()
        ]
        return inputs or [(Patient(patient.patient_id, patient.diagnoses), self.diagnosis_role)]

    def predict(self, patient: Patient) -> Prediction:
        started = perf_counter()
        inputs = self.evidence_inputs(patient)
        responses = [self.client.score(evidence, role) for evidence, role in inputs]

        score = sum(
            r.score for r in responses
        ) / len(responses)

        usage = sum(
            (r.usage for r in responses),
            Usage()
        )

        return self._prediction(
            patient,
            score,
            usage,
            started,
            "diagnosis_only" if inputs[0][1] == self.diagnosis_role else "multi"
        )

    def describe(self) -> dict:
        return {
            "name": self.name,
            "threshold": self.threshold,
            "roles": [field.removesuffix("_text") for field, _ in self.specialist_prompts],
            "aggregation": "arithmetic_mean",
            "missing_evidence": "skip_empty_specialists; one diagnosis-only call if all are empty",
            "client": self.client.describe(),
        }
