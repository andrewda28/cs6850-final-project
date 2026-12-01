"""Fit shared evidence to the existing byte-based prompt guard without using labels."""

import json
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import replace

from src.llm_client import LocalClient
from src.models import MultiAgent, SingleLLM
from src.schemas import Patient

POLICIES = ("full", "bounded")
POLICY_VERSION = "shared-admission-excerpts-v1"
SEPARATOR = "\n\n"
GAP = "\n[... evidence omitted ...]\n"
COGNITION = re.compile(
    r"\b(?:alzheimer\w*|dement\w*|cognit\w*|memory|deliri\w*|confus\w*|"
    r"functional status|activities of daily living|baseline mental status|"
    r"mental status|caregiv\w*|hippocamp\w*|atrophy)\b", re.IGNORECASE,
)


def _cost(text: str) -> int:
    """Byte contribution inside the user message's JSON string."""
    return len(json.dumps(text, ensure_ascii=False).encode("utf-8")) - 2


def _excerpt(text: str, budget: int) -> str:
    """Keep balanced boundary excerpts of an oversized passage without splitting UTF-8."""
    text = text.strip()
    if _cost(text) <= budget:
        return text
    marker = _cost(GAP)
    if budget < marker + 16:
        return _edge(text, budget)
    head = _edge(text, (budget - marker) // 2)
    tail = _edge(text[::-1], budget - marker - _cost(head))[::-1]
    return GAP.join(part for part in (head, tail) if part)


def _edge(text: str, budget: int, *, strip: bool = True) -> str:
    low, high = 0, min(len(text), budget)
    while low < high:
        middle = (low + high + 1) // 2
        if _cost(text[:middle]) <= budget:
            low = middle
        else:
            high = middle - 1
    prefix = text[:low]
    return prefix.strip() if strip else prefix


def _select(text: str, budget: int, *, prioritize_cognition: bool) -> str:
    if _cost(text) <= budget:
        return text
    passages = [
        line.strip()
        for block in text.split(SEPARATOR)
        for line in (block.splitlines() if _cost(block) > budget and prioritize_cognition else [block])
        if line.strip()
    ]
    if not passages:
        return ""
    boundary = {0, len(passages) - 1}
    relevant = {
        index for index, passage in enumerate(passages)
        if prioritize_cognition and COGNITION.search(passage)
    }
    order = sorted(range(len(passages)), key=lambda i: (i not in relevant, i not in boundary, i))
    selected = {}
    remaining = budget
    for index in order:
        room = remaining - (_cost(SEPARATOR) if selected else 0)
        if room <= 0:
            break
        passage = passages[index]
        if _cost(passage) > room:
            if selected:
                continue
            match = COGNITION.search(passage) if prioritize_cognition else None
            if match:
                term = match.group()
                spare = room - _cost(term)
                if spare >= 0:
                    left = _edge(passage[:match.start()][::-1], spare // 2, strip=False)[::-1]
                    right = _edge(passage[match.end():], spare - _cost(left), strip=False)
                    passage = left + term + right
                else:
                    passage = _excerpt(passage, room)
            else:
                passage = _excerpt(passage, room)
        if passage:
            selected[index] = passage
            remaining = room - _cost(passage)
    return SEPARATOR.join(selected[index] for index in sorted(selected))


def _prompt_sizes(patient: Patient, client: LocalClient, single: SingleLLM, multi: MultiAgent) -> dict[str, int]:
    categories = [field for field, _ in multi.specialist_prompts if getattr(patient, field).strip()]
    return {
        "integrated": client.context_size(single.evidence_input(patient), single.role),
        **{
            field: client.context_size(evidence, role)
            for field, (evidence, role) in zip(
                categories or ["diagnosis_only"], multi.evidence_inputs(patient), strict=True,
            )
        },
    }


def _bounded(patient: Patient, limit: int, client: LocalClient, single: SingleLLM, multi: MultiAgent) -> Patient:
    active = {field: getattr(patient, field) for field, _ in multi.specialist_prompts if getattr(patient, field).strip()}
    skeleton = replace(patient, **dict.fromkeys(active, "x"))
    fixed = _prompt_sizes(skeleton, client, single, multi)
    remaining = limit - fixed["integrated"] + len(active)
    needs = {field: min(_cost(text), limit - fixed[field] + 1) for field, text in active.items()}
    selected = {}
    for count, (field, need) in enumerate(sorted(needs.items(), key=lambda item: item[1]), 1):
        budget = min(need, remaining // (len(active) - count + 1))
        if budget <= 0:
            raise ValueError("Context budget cannot preserve all present modalities and diagnoses")
        text = _select(active[field], budget, prioritize_cognition=field in {"clinical_text", "radiology_text"})
        if not text.strip():
            raise ValueError("Context budget cannot preserve all present modalities and diagnoses")
        selected[field] = text
        remaining -= budget
    return replace(patient, **selected)


def prepare_evidence(
    patients: Sequence[Patient], client: LocalClient, single: SingleLLM, multi: MultiAgent, *, policy: str,
) -> tuple[tuple[Patient, ...], dict]:
    """Prepare one shared input per patient and report counts and size ranges only."""
    limit = client.config.context_tokens
    if policy not in POLICIES or limit is None:
        raise ValueError("A known evidence policy and context budget are required")
    scans = {"before": defaultdict(list), "after": defaultdict(list)}
    affected = dict.fromkeys(scans, 0)
    removed = defaultdict(lambda: {"patients_changed": 0, "net_utf8_bytes_removed": 0})
    selected = []
    changed = 0
    for patient in patients:
        before = _prompt_sizes(patient, client, single, multi)
        needs_selection = max(before.values()) > limit
        prepared = _bounded(patient, limit, client, single, multi) if needs_selection and policy == "bounded" else patient
        after = _prompt_sizes(prepared, client, single, multi) if prepared is not patient else before
        for stage, sizes in (("before", before), ("after", after)):
            affected[stage] += max(sizes.values()) > limit
            for category, size in sizes.items():
                scans[stage][category].append(size)
        changed += prepared != patient
        for field, _ in multi.specialist_prompts:
            original, retained = getattr(patient, field), getattr(prepared, field)
            if original != retained:
                removed[field]["patients_changed"] += 1
                removed[field]["net_utf8_bytes_removed"] += len(original.encode("utf-8")) - len(retained.encode("utf-8"))
        selected.append(prepared)

    return tuple(selected), {
        "policy": policy,
        "policy_version": POLICY_VERSION if policy == "bounded" else None,
        "size_estimator": "UTF-8 message bytes + 1024 template reserve + configured output tokens",
        "context_tokens": limit,
        "patients_changed": changed,
        "modality_reductions": dict(removed),
        **{
            stage: {
                "distinct_patients_over_budget": affected[stage],
                "categories": {
                    category: {
                        "prompts": len(sizes),
                        "prompts_over_budget": sum(size > limit for size in sizes),
                        "min_estimated_size": min(sizes),
                        "max_estimated_size": max(sizes),
                        "min_over_budget_size": min((size for size in sizes if size > limit), default=None),
                    }
                    for category, sizes in category_sizes.items()
                },
            }
            for stage, category_sizes in scans.items()
        },
    }
