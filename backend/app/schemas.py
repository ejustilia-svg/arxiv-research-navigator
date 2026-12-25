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


class QueryClaim(AnswerClaim):
    verified: bool | None = None
    citation_checks: list[dict[str, Any]] = Field(default_factory=list)


class QueryTableRow(TableRow):
    arxiv_id: str = ""
    title: str = ""
    field_verification: dict[str, bool] = Field(default_factory=dict)
    field_citation_indices: dict[str, list[int]] = Field(default_factory=dict)
    verified: bool | None = None
    unverified_fields: list[str] = Field(default_factory=list)
    display: dict[str, Any] = Field(default_factory=dict)
    citations: list[dict[str, Any]] = Field(default_factory=list)
    
class QueryResponse(BaseModel):
    answer: str
    mode: Literal["test", "production"] = "test"
    sources_searched: int = 0
    review: str = ""
    papers: list[dict[str, Any]] = Field(default_factory=list)
    claims: list[QueryClaim] = Field(default_factory=list)
    table: list[QueryTableRow] = Field(default_factory=list)
    citations: list[dict[str, Any]] = Field(default_factory=list)
    unverified_flags: list[str] = Field(default_factory=list)
    degraded: bool = False
    error_code: str | None = None


class ErrorDetail(BaseModel):
    code: str
    message: str
    details: Any = None
    retryable: bool = False


class ErrorResponse(BaseModel):
    error: ErrorDetail
