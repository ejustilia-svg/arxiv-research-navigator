from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from openai import LengthFinishReasonError

from .graph.builder import build_graph
from .schemas import QueryRequest, QueryResponse

app = FastAPI(title="arXiv Research Navigator API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
graph = build_graph()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    initial_state = {
        "user_query": request.question,
        "mode": request.mode,
        "period": (
            request.period.model_dump(by_alias=True, mode="json")
            if request.period
            else None
        ),
        "categories": request.categories,
        "search_query_en": "",
        "retrieved_papers": [],
        "retrieved_chunks": [],
        "sources_searched": 0,
        "answer": "",
        "review": "",
        "claims": [],
        "table": [],
        "citations": [],
        "unverified_flags": [],
    }
    try:
        result = graph.invoke(initial_state)
    except LengthFinishReasonError:
        return QueryResponse(
            answer=(
                "Не удалось сформировать полный ответ: модель исчерпала лимит вывода. "
                "Уточните вопрос или сократите период поиска и повторите запрос."
            ),
            mode=request.mode,
            sources_searched=0,
            unverified_flags=["Ответ не сформирован из-за лимита вывода модели."],
        )
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return QueryResponse(
        answer=result.get("answer", ""),
        mode=request.mode,
        sources_searched=result.get("sources_searched", 0),
        review=result.get("review", ""),
        papers=result.get("retrieved_papers", []),
        claims=result.get("claims", []),
        table=result.get("table", []),
        citations=result.get("citations", []),
        unverified_flags=result.get("unverified_flags", []),
    )
