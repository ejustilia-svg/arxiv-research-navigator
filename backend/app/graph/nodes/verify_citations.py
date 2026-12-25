from __future__ import annotations

import re
import unicodedata
from typing import Any

from ..state import GraphState

FUZZY_THRESHOLD = 0.7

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


def _tokens(text: str) -> list[str]:
    return normalize(text).split()


def _fuzzy_contains(value: str, source: str, threshold: float = FUZZY_THRESHOLD) -> bool:
    """True, если не менее threshold токенов значения встречаются в источнике."""
    value_tokens = _tokens(value)
    if not value_tokens:
        return False
    source_tokens = set(_tokens(source))
    covered = sum(1 for token in value_tokens if token in source_tokens)
    return covered / len(value_tokens) >= threshold


def _match_value(value: str, source: str) -> str:
    """Возвращает уровень совпадения: exact, fuzzy или none."""
    if not str(value).strip():
        return "none"
    if _contains(value, source):
        return "exact"
    if _fuzzy_contains(str(value), source):
        return "fuzzy"
    return "none"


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

   
        if not claim["verified"] and indices and quote:
            fuzzy_checks = [
                index in chunks_by_index
                and _fuzzy_contains(quote, str(chunks_by_index[index].get("text", "")))
                for index in indices
            ]
            if all(fuzzy_checks):
                claim["near_verified"] = True
                claim["citation_checks"] = [
                    {
                        "index": index,
                        "verified": check,
                        "near_verified": fuzzy_check,
                    }
                    for index, check, fuzzy_check in zip(indices, checks, fuzzy_checks)
                ]
                flags.append(
                    f"Утверждение подтверждено неточно (цитата слегка перефразирована): "
                    f"{claim.get('claim_text', '')}"
                )
            else:
                claim["near_verified"] = False
                flags.append(
                    f"Утверждение не подтверждено дословной цитатой: "
                    f"{claim.get('claim_text', '')}"
                )
        else:
            claim["near_verified"] = False

        for index in indices:
            if isinstance(index, int):
                claims_by_index.setdefault(index, []).append(claim)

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
        field_checks: dict[str, bool] = {}
        field_indices: dict[str, list[int]] = {}
        field_levels: dict[str, str] = {}
        for field, values in field_values.items():
            present = [str(value) for value in values if str(value).strip()]
            if not present:
                
                field_checks[field] = True
                field_indices[field] = []
                field_levels[field] = "empty"
                continue

            verified_indices: set[int] = set()
            levels: list[str] = []
            field_verified = True
            field_exact = True
            for value in present:
                matching_indices: list[int] = []
                level = "none"
                for index in indices:
                    if not isinstance(index, int) or index not in chunks_by_index:
                        continue
                    chunk_text = str(chunks_by_index[index].get("text", ""))
                    value_level = _match_value(value, chunk_text)
                    if value_level != "none":
                        matching_indices.append(index)
                        if value_level == "exact":
                            level = "exact"
                        elif level != "exact":
                            level = "fuzzy"
                if not matching_indices:
                    field_verified = False
                else:
                    verified_indices.update(matching_indices)
                    if level == "fuzzy":
                        field_exact = False
                levels.append(level)
            field_checks[field] = field_verified
            field_indices[field] = sorted(verified_indices)
            if not field_verified:
                field_levels[field] = "none"
            elif not field_exact:
                field_levels[field] = "fuzzy"
            else:
                field_levels[field] = "exact"
            for index in verified_indices:
                table_fields_by_index.setdefault(index, set()).add(field)

        row["field_verification"] = field_checks
        row["field_citation_indices"] = field_indices
        row["field_match_levels"] = field_levels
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
            claim.get("claim_text", "")
            for claim in linked_claims
            if claim["verified"] or claim.get("near_verified")
        ]
        citation["unverified_claim_texts"] = [
            claim.get("claim_text", "")
            for claim in linked_claims
            if not claim["verified"] and not claim.get("near_verified")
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
