from __future__ import annotations

import re
import unicodedata
from typing import Any

from ..state import GraphState

_DASHES = str.maketrans(
    {character: "-" for character in "\u2010\u2011\u2012\u2013\u2014\u2015\u2212"}
)
_QUOTES = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u00ab": '"',
        "\u00bb": '"',
    }
)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_DASHES).translate(_QUOTES)
    return re.sub(r"\s+", " ", text.casefold()).strip()


def _contains(value: Any, source: str) -> bool:
    normalized_value = normalize(str(value))
    return bool(normalized_value) and normalized_value in normalize(source)


def run(state: GraphState) -> GraphState:
    chunks = state.get("retrieved_chunks", [])
    chunks_by_index = {index: chunk for index, chunk in enumerate(chunks, start=1)}
    flags = state.setdefault("unverified_flags", [])
    claims_by_index: dict[int, list[dict[str, Any]]] = {}
    table_fields_by_index: dict[int, set[str]] = {}

    for claim in state.get("claims", []):
        indices = claim.get("citation_indices", [])
        quote = claim.get("evidence_quote", "")
        checks = [
            index in chunks_by_index
            and _contains(quote, str(chunks_by_index[index].get("text", "")))
            for index in indices
        ]
        claim["verified"] = bool(indices) and bool(quote) and all(checks)
        claim["citation_checks"] = [
            {"index": index, "verified": check} for index, check in zip(indices, checks)
        ]
        for index in indices:
            if isinstance(index, int):
                claims_by_index.setdefault(index, []).append(claim)
        if not claim["verified"]:
            flags.append(
                f"Утверждение не подтверждено дословной цитатой: {claim.get('claim_text', '')}"
            )

    if state.get("answer") and chunks and not state.get("claims"):
        flags.append("Ответ не содержит claims для проверки дословных цитат.")

    for row in state.get("table", []):
        indices = row.get("citation_indices", [])
        field_values = {
            "task": [row.get("task", "")],
            "method": [row.get("method", "")],
            "datasets": row.get("datasets", []),
            "metrics": row.get("metrics", []),
            "result": [row.get("result", "")],
        }
        field_checks = {}
        field_indices = {}
        for field, values in field_values.items():
            verified_indices: set[int] = set()
            field_verified = bool(values)
            for value in values:
                matching_indices = [
                    index
                    for index in indices
                    if isinstance(index, int)
                    and index in chunks_by_index
                    and _contains(value, str(chunks_by_index[index].get("text", "")))
                ]
                if not matching_indices:
                    field_verified = False
                verified_indices.update(matching_indices)
            field_checks[field] = field_verified
            field_indices[field] = sorted(verified_indices)
            for index in verified_indices:
                table_fields_by_index.setdefault(index, set()).add(field)

        row["field_verification"] = field_checks
        row["field_citation_indices"] = field_indices
        row["verified"] = all(field_checks.values())
        row["unverified_fields"] = [
            field for field, verified in field_checks.items() if not verified
        ]
        if not row["verified"]:
            flags.append(
                f"Строка таблицы для {row.get('arxiv_id', 'статьи')} содержит неподтверждённые поля: "
                f"{', '.join(row['unverified_fields']) or 'citation_indices'}"
            )

    for citation in state.get("citations", []):
        index = citation.get("index")
        linked_claims = claims_by_index.get(index, [])
        citation["verified_claim_texts"] = [
            claim.get("claim_text", "") for claim in linked_claims if claim["verified"]
        ]
        citation["unverified_claim_texts"] = [
            claim.get("claim_text", "")
            for claim in linked_claims
            if not claim["verified"]
        ]
        citation["claim_texts"] = [
            claim.get("claim_text", "") for claim in linked_claims
        ]
        citation["verified_fields"] = sorted(table_fields_by_index.get(index, set()))
        citation["verified"] = bool(
            citation["verified_claim_texts"] or citation["verified_fields"]
        )

    for row in state.get("table", []):
        supported_indices = {
            index
            for indices in row["field_citation_indices"].values()
            for index in indices
        }
        row["citations"] = [
            citation
            for citation in state.get("citations", [])
            if citation.get("index") in supported_indices
        ]

    state["unverified_flags"] = list(dict.fromkeys(flags))
    return state
