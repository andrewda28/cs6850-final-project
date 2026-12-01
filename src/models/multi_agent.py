"""Minimal role-based ensemble, not a validated clinical multi-agent protocol."""

from time import perf_counter

from src.llm_client import LLMClient
from src.models.base import ScoredClassifier
from src.schemas import Patient, Prediction, Usage


class MultiAgent(ScoredClassifier):
    roles = ("diagnosis evidence review", "text evidence and alternative explanations review")

    def __init__(self, client: LLMClient, *, threshold: float = 0.5):
        super().__init__("multi_agent", threshold)
        self.client = client

    def _medication_agent(self, patient):
        role = """
        Medication Review Agent

        Review medication records.

        Assess evidence supporting or opposing
        AD/ADRD.

        Strong evidence may include:
        - donepezil
        - memantine
        - rivastigmine
        - galantamine
        - lecanemab
        - donanemab
        """
        return self.client.score(patient, role)

    def _radiology_agent(self, patient):
        role = """
        Radiology Review Agent

        Review radiology findings for evidence of
        chronic neurodegenerative disease.

        Consider:
        - hippocampal atrophy
        - temporal lobe atrophy
        - cerebral volume loss
        - chronic microvascular disease
        """

        return self.client.score(patient,role)

    def _procedure_agent(self, patient):
        role = """
        Procedure and Clinical Workup Agent

        Review procedures and diagnostic workups.

        Consider:
        - falls
        - recurrent falls
        - neurologic evaluations
        - lumbar puncture
        - EEG
        - cognitive testing
        - evidence of functional decline
        Distinguish chronic cognitive impairment from isolated acute delirium.
        """

        return self.client.score(patient, role)

    def _notes_agent(self, patient):
        role = """
        Clinical Notes Agent

        Review clinician documentation.

        Consider:
        - dementia diagnoses
        - memory complaints
        - caregiver concerns
        - impaired daily functioning
        - progressive cognitive decline
        """

        return self.client.score(patient,role)

    def predict(self, patient: Patient) -> Prediction:
        started = perf_counter()
        medication_score = self._medication_agent(patient)
        radiology_score = self._radiology_agent(patient)
        procedures_score = self._procedure_agent(patient)
        notes_score = self._notes_agent(patient)
        responses = [medication_score,radiology_score,procedures_score,notes_score]
        score = sum(r.score for r in responses) / len(responses)
        usage = sum((r.usage for r in responses), Usage())
        return self._prediction(patient, score, usage, started, "multi")

    def describe(self) -> dict:
        return {"name": self.name, "threshold": self.threshold, "roles": list(self.roles),
                "aggregation": "arithmetic_mean", "client": self.client.describe()}
