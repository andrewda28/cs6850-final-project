"""Integrated AD/ADRD assessment using one LLM."""

from time import perf_counter

from src.llm_client import LLMClient
from src.models.base import ScoredClassifier
from src.schemas import Patient, Prediction


class SingleLLM(ScoredClassifier):

    role = """
        Integrated AD/ADRD assessment.

        Review all available diagnosis codes,
        clinical notes, medications, radiology,
        and procedures.

        Distinguish chronic dementia from
        temporary cognitive impairment.

        Missing evidence does not establish
        the absence of disease.
        """

    def __init__(
        self,
        client: LLMClient,
        *,
        threshold: float = 0.5
    ):
        super().__init__("single_llm", threshold)
        self.client = client

    def evidence_input(self, patient: Patient) -> Patient:
        combined_text = "\n\n".join(
            f"{heading}:\n{text}"
            for heading, text in (
                ("CLINICAL NOTES", patient.clinical_text),
                ("MEDICATIONS", patient.medication_text),
                ("RADIOLOGY", patient.radiology_text),
                ("PROCEDURES", patient.procedure_text),
            )
            if text.strip()
        )

        modified_patient = Patient(
            patient_id=patient.patient_id,
            diagnoses=patient.diagnoses,
            clinical_text=combined_text,
        )

        return modified_patient

    def predict(self, patient: Patient) -> Prediction:
        started = perf_counter()
        response = self.client.score(
            self.evidence_input(patient),
            self.role
        )

        return self._prediction(
            patient,
            response.score,
            response.usage,
            started,
            "single"
        )

    def describe(self) -> dict:
        return {
            "name": self.name,
            "threshold": self.threshold,
            "client": self.client.describe(),
        }
