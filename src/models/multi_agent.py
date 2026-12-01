"""Minimal role-based ensemble, not a validated clinical multi-agent protocol."""

from time import perf_counter

from src.llm_client import LLMClient
from src.models.base import ScoredClassifier
from src.schemas import Patient, Prediction, Usage


class MultiAgent(ScoredClassifier):
    
    roles = (
        "Medication Review Agent",
        "Radiology Review Agent",
        "Procedure and Clinical Workup Agent",
        "Clinical Notes Agent"
    )
    
    def __init__(self, client: LLMClient, *, threshold: float = 0.5):
        super().__init__("multi_agent", threshold)
        self.client = client

    def _medication_agent(self, patient, patient_data):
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
        modified_patient = Patient(
            patient_id=patient.patient_id,
            diagnoses=patient.diagnoses,
            clinical_text=patient_data.medication_text
            )
        return self.client.score(modified_patient, role)

    def _radiology_agent(self, patient, patient_data):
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

        modified_patient = Patient(
            patient_id=patient.patient_id,
            diagnoses=patient.diagnoses,
            clinical_text=patient_data.radiology_text
            )
        return self.client.score(modified_patient,role)

    def _procedure_agent(self, patient, patient_data):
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

        modified_patient = Patient(
            patient_id=patient.patient_id,
            diagnoses=patient.diagnoses,
            clinical_text=patient_data.procedure_text
            )
        return self.client.score(modified_patient,role)

    def _notes_agent(self, patient, patient_data):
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

        modified_patient = Patient(
            patient_id=patient.patient_id,
            diagnoses=patient.diagnoses,
            clinical_text=patient_data.notes_text
            )
        return self.client.score(modified_patient,role)


    def predict(self, patient: Patient, patient_data) -> Prediction:
        started = perf_counter()
        medication_score = self._medication_agent(patient, patient_data)
        radiology_score = self._radiology_agent(patient, patient_data)
        procedures_score = self._procedure_agent(patient, patient_data)
        notes_score = self._notes_agent(patient, patient_data)
        responses = [medication_score,radiology_score,procedures_score,notes_score]
        score = sum(r.score for r in responses) / len(responses)
        usage = sum((r.usage for r in responses), Usage())
        return self._prediction(patient, score, usage, started, "multi")

    def describe(self) -> dict:
        return {"name": self.name, "threshold": self.threshold, "roles": list(self.roles),
                "aggregation": "arithmetic_mean", "client": self.client.describe()}
