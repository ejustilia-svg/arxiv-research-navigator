from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class Period(BaseModel):
    from_date: date = Field(alias="from")
    to_date: date = Field(alias="to")

    @model_validator(mode="after")
    def validate_order(self) -> Period:
        if self.from_date > self.to_date:
            raise ValueError("period.from must be on or before period.to")
        return self


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    mode: Literal["test", "production"] = "test"
    period: Period | None = None
    categories: list[str] | None = None


class AnswerClaim(BaseModel):
    claim_text: str = Field(description="Утверждение на русском языке")
    evidence_quote: str = Field(
        description="Дословная цитата из одного или нескольких фрагментов на языке оригинала"
    )
    citation_indices: list[int] = Field(
        min_length=1,
        description="1-based индексы фрагментов, подтверждающих дословную цитату",
    )


class AnswerOutput(BaseModel):
    answer: str
    review: str = ""
    claims: list[AnswerClaim] = Field(default_factory=list)


class TableRow(BaseModel):
    task: str = Field(
        default="", description="Основная задача или проблема, решаемая статьёй"
    )
    method: str = Field(description="Название метода или подхода")
    datasets: list[str] = Field(default_factory=list, description="Список датасетов")
    metrics: list[str] = Field(default_factory=list, description="Список метрик")
    result: str = Field(
        default="", description="Краткий численный или качественный итог эксперимента"
    )
    citation_indices: list[int] = Field(
        default_factory=list,
        description="1-based индексы фрагментов, из которых взяты значения",
    )


class QueryResponse(BaseModel):
    answer: str
    mode: Literal["test", "production"] = "test"
    sources_searched: int = 0
    review: str = ""
    papers: list[dict[str, Any]] = Field(default_factory=list)
    claims: list[dict[str, Any]] = Field(default_factory=list)
    table: list[dict[str, Any]] = Field(default_factory=list)
    citations: list[dict[str, Any]] = Field(default_factory=list)
    unverified_flags: list[str] = Field(default_factory=list)
