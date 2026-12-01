"""Four evidence perspectives with equal averaging; no learned weights or training."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from time import perf_counter
from textwrap import dedent

from src.llm_client import LLMClient
from src.models.base import ScoredClassifier
from src.schemas import Patient, PatientEvidence, Prediction, Usage


class MultiAgent(ScoredClassifier):
    roles = (
        "Medication Review Agent", "Radiology Review Agent",
        "Procedure and Clinical Workup Agent", "Clinical Notes Agent",
    )
    # Preserve the team-authored specialist prompts; these remain research heuristics.
    prompts = (
        """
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
        """,
        """
        Radiology Review Agent

        Review radiology findings for evidence of
        chronic neurodegenerative disease.

        Consider:
        - hippocampal atrophy
        - temporal lobe atrophy
        - cerebral volume loss
        - chronic microvascular disease
        """,
        """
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
        """,
        """
        Clinical Notes Agent

        Review clinician documentation.

        Consider:
        - dementia diagnoses
        - memory complaints
        - caregiver concerns
        - impaired daily functioning
        - progressive cognitive decline
        """,
    )
    evidence_fields = ("medication_text", "radiology_text", "procedure_text", "notes_text")

    def __init__(self, client: LLMClient, *, threshold: float = 0.5, parallel: bool = False):
        super().__init__("multi_agent", threshold)
        self.client = client
        self.parallel = parallel

    def predict(self, patient: Patient) -> Prediction:
        started = perf_counter()
        evidence = patient.evidence or PatientEvidence(notes_text=patient.clinical_text)

        def assess(item):
            role, field_name = item
            text = getattr(evidence, field_name)
            model_input = replace(patient, clinical_text=text or "No records supplied for this evidence type.",
                                  evidence=None)
            perspective = (
                f"{dedent(role).strip()}. Review only the supplied diagnoses and this evidence type. "
                "Assess support for and against AD/ADRD. Missing records are not evidence of absence. "
                "Do not invent observations. Distinguish documented findings from uncertain inference."
            )
            return self.client.score(model_input, perspective)

        tasks = tuple(zip(self.prompts, self.evidence_fields))
        if self.parallel:
            with ThreadPoolExecutor(max_workers=len(tasks)) as executor:
                responses = list(executor.map(assess, tasks))
        else:
            responses = [assess(task) for task in tasks]
        score = sum(response.score for response in responses) / len(responses)
        usage = sum((response.usage for response in responses), Usage())
        return self._prediction(patient, score, usage, started, "multi")

    def describe(self) -> dict:
        return {
            "name": self.name, "threshold": self.threshold, "roles": list(self.roles),
            "aggregation": "arithmetic_mean", "weights": [0.25] * len(self.roles),
            "execution": "parallel" if self.parallel else "sequential",
            "prompt_version": "four-evidence-v1", "client": self.client.describe(),
        }
