"""Aggregate provenance checks; never infer independent labels from agreement."""

import csv
import hashlib
from collections import Counter
from pathlib import Path

from src.data_loader import HUMAN_LABEL_COLUMN


def file_hash(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def audit_exports(paths):
    reports, seen = [], set()
    previous = csv.field_size_limit()
    try:
        csv.field_size_limit(max(previous, 16 * 1024 * 1024))
        for path in paths:
            with Path(path).open(newline="", encoding="utf-8-sig") as handle:
                reader = csv.DictReader(handle, strict=True)
                required = {"subject_id", "hadm_id", HUMAN_LABEL_COLUMN}
                headers = reader.fieldnames or []
                if not required <= set(headers) or len(headers) != len(set(headers)):
                    raise ValueError("Missing or duplicate audit columns")
                labels, proxy_pairs, counts = Counter(), Counter(), Counter()
                identities = set()
                evidence_lengths = []
                for row in reader:
                    if None in row or any(value is None for value in row.values()):
                        raise ValueError("Malformed audit row")
                    patient, admission = row["subject_id"].strip(), row["hadm_id"].strip()
                    if not patient or not admission:
                        raise ValueError("Missing patient/admission identity")
                    counts["rows"] += 1
                    counts["duplicates_within_file"] += patient in identities
                    identities.add(patient)
                    raw = row[HUMAN_LABEL_COLUMN].strip()
                    mapping = {"": "unlabeled", "0": "0", "0.0": "0", "1": "1", "1.0": "1",
                               "-1": "uncertain", "-1.0": "uncertain"}
                    if raw not in mapping:
                        raise ValueError("Invalid human annotation")
                    label = mapping[raw]
                    labels[label] += 1
                    proxy = row.get("adrd_dx(icd_code)", "").strip()
                    if proxy in {"0", "1"}:
                        proxy_pairs[(label, proxy)] += 1
                    for field in ("reason_text", "reason_icd", "reason_final"):
                        counts[field + "_nonempty"] += bool(row.get(field, "").strip())
                    evidence_lengths.append(len(row.get("text", "").encode("utf-8")))
                binary_pairs = {k: n for k, n in proxy_pairs.items() if k[0] in {"0", "1"}}
                n_binary = sum(binary_pairs.values())
                agreements = sum(n for (label, proxy), n in binary_pairs.items() if label == proxy)
                reports.append({"file_name": Path(path).name, "sha256": file_hash(path),
                                "counts": dict(counts), "unique_patients": len(identities),
                                "overlap_with_previous_exports": len(identities & seen),
                                "human_label_counts": dict(labels),
                                "human_vs_icd_proxy": [{"human_label": k[0], "icd_proxy": k[1], "n": v}
                                                       for k, v in sorted(proxy_pairs.items())],
                                "binary_proxy_agreement": agreements / n_binary if n_binary else None,
                                "binary_proxy_disagreements": n_binary - agreements,
                                "maximum_note_utf8_bytes": max(evidence_lengths, default=0)})
                seen.update(identities)
    finally:
        csv.field_size_limit(previous)
    return {"files": reports, "unique_patients_across_exports": len(seen),
            "interpretation": "Agreement is not evidence of label independence or proof of automated labels",
            "independent_subset": "Not established. Requires documented review provenance and blinding; do not select only discordant cases."}
