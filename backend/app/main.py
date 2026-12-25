from __future__ import annotations

import asyncio
import copy
import json
import logging
import threading
import time

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from openai import APITimeoutError
from starlette.concurrency import run_in_threadpool

from .config import settings
from .graph.builder import build_graph
from .graph.state import mark_degraded, progress_callback
from .schemas import ErrorResponse, QueryRequest, QueryResponse
from .utils.llm import llm_is_configured

logger = logging.getLogger(__name__)
OUTER_DEADLINE_GRACE_SECONDS = 15.0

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


def _error_response(
    status_code: int,
    code: str,
    message: str,
    *,
    details=None,
    retryable: bool = False,
) -> JSONResponse:
    payload = ErrorResponse(
        error={
            "code": code,
            "message": message,
            "details": details,
            "retryable": retryable,
        }
    )
    return JSONResponse(status_code=status_code, content=payload.model_dump())


def _query_response(state: dict, mode: str) -> QueryResponse:
    return QueryResponse(
        answer=state.get("answer", ""),
        mode=mode,
        sources_searched=state.get("sources_searched", 0),
        review=state.get("review", ""),
        papers=state.get("retrieved_papers", []),
        claims=state.get("claims", []),
        table=state.get("table", []),
        citations=state.get("citations", []),
        unverified_flags=state.get("unverified_flags", []),
        degraded=state.get("degraded", False),
        error_code=state.get("error_code"),
    )


def _initial_query_state(request: QueryRequest) -> dict:
    return {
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
        "progress": None,
        "progress_detail": None,
        "degraded": False,
        "error_code": None,
        "deadline_monotonic": time.monotonic() + settings.query_deadline_seconds,
    }


def _sse_event(event: str, payload: dict) -> str:
    encoded = json.dumps(jsonable_encoder(payload), ensure_ascii=False)
    return f"event: {event}\ndata: {encoded}\n\n"


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/ready")
def ready() -> dict:
    components = {
        "papers": settings.papers_path.is_file(),
        "chunks": settings.chunks_path.is_file(),
        "dense_index": settings.chunk_index_path.is_file()
        and settings.chunk_index_manifest_path.is_file(),
        "llm": llm_is_configured(),
    }
    return {"ready": all(components.values()), "components": components}


@app.exception_handler(FileNotFoundError)
async def file_not_found_handler(_: Request, error: FileNotFoundError) -> JSONResponse:
    message = str(error)
    code = "INDEX_MISSING" if "faiss" in message.lower() else "CORPUS_MISSING"
    return _error_response(
        503,
        code,
        "Необходимый корпус или индекс не найден.",
        details=message,
        retryable=False,
    )


@app.exception_handler(ValueError)
async def value_error_handler(_: Request, error: ValueError) -> JSONResponse:
    return _error_response(
        503,
        "INDEX_MISMATCH",
        "Индекс не соответствует корпусу.",
        details=str(error),
        retryable=False,
    )


@app.exception_handler(RequestValidationError)
async def validation_error_handler(
    _: Request, error: RequestValidationError
) -> JSONResponse:
    return _error_response(
        422,
        "INVALID_REQUEST",
        "Параметры запроса некорректны.",
        details=jsonable_encoder(error.errors()),
    )


@app.exception_handler(APITimeoutError)
async def llm_timeout_handler(_: Request, error: APITimeoutError) -> JSONResponse:
    return _error_response(
        504,
        "LLM_TIMEOUT",
        "Время ожидания LLM истекло.",
        details=str(error),
        retryable=True,
    )


@app.exception_handler(Exception)
async def internal_error_handler(_: Request, error: Exception) -> JSONResponse:
    logger.error(
        "Unhandled API error",
        exc_info=(type(error), error, error.__traceback__),
    )
    return _error_response(
        500, "INTERNAL", "Внутренняя ошибка сервера.", retryable=True
    )


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest) -> QueryResponse:
    initial_state = _initial_query_state(request)
    latest_state = {"value": copy.deepcopy(initial_state)}
    state_lock = threading.Lock()

    def invoke_graph_stream() -> dict:
        result = initial_state
        for result in graph.stream(initial_state, stream_mode="values"):
            with state_lock:
                latest_state["value"] = copy.deepcopy(result)
        return result

    task = asyncio.create_task(run_in_threadpool(invoke_graph_stream))
    outer_timeout = settings.query_deadline_seconds + OUTER_DEADLINE_GRACE_SECONDS
    done, _ = await asyncio.wait({task}, timeout=outer_timeout)
    if not done:
        task.add_done_callback(
            lambda completed: (
                completed.exception() if not completed.cancelled() else None
            )
        )
        with state_lock:
            result = copy.deepcopy(latest_state["value"])
        if not result.get("answer"):
            result["answer"] = (
                "Обработка остановлена по дедлайну. Возвращены найденные к этому "
                "моменту статьи и цитаты."
            )
        mark_degraded(
            result,
            "QUERY_TIMEOUT",
            "Граф не завершился до внешнего дедлайна; возвращён последний доступный результат.",
        )
        result["error_code"] = "QUERY_TIMEOUT"
        return _query_response(result, request.mode)
    result = task.result()
    return _query_response(result, request.mode)


@app.post("/query/stream")
async def query_stream(request: QueryRequest) -> StreamingResponse:
    initial_state = _initial_query_state(request)
    latest_state = {"value": copy.deepcopy(initial_state)}
    state_lock = threading.Lock()
    event_queue: asyncio.Queue[tuple[str, object]] = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def publish(kind: str, value: object) -> None:
        loop.call_soon_threadsafe(event_queue.put_nowait, (kind, value))

    def invoke_graph_stream() -> dict:
        last_progress = None
        result = initial_state

        def publish_state(state: dict) -> None:
            nonlocal last_progress
            state_copy = copy.deepcopy(state)
            with state_lock:
                latest_state["value"] = state_copy
            progress = state.get("progress")
            if progress != last_progress:
                publish("state", state_copy)
                last_progress = progress

        callback_token = progress_callback.set(publish_state)
        try:
            for state in graph.stream(initial_state, stream_mode="values"):
                result = state
                publish_state(state)
            publish("finished", None)
            return result
        except Exception as error:
            publish("failed", error)
        finally:
            progress_callback.reset(callback_token)

    task = asyncio.create_task(run_in_threadpool(invoke_graph_stream))
    task.add_done_callback(
        lambda completed: (completed.exception() if not completed.cancelled() else None)
    )
    outer_timeout = settings.query_deadline_seconds + OUTER_DEADLINE_GRACE_SECONDS

    async def stream_events():
        deadline = loop.time() + outer_timeout
        while True:
            remaining = deadline - loop.time()
            if remaining <= 0:
                item = None
            else:
                try:
                    item = await asyncio.wait_for(event_queue.get(), timeout=remaining)
                except asyncio.TimeoutError:
                    item = None

            if item is None:
                with state_lock:
                    result = copy.deepcopy(latest_state["value"])
                result["progress"] = "Запрос остановлен по дедлайну"
                if not result.get("answer"):
                    result["answer"] = (
                        "Обработка остановлена по дедлайну. Возвращены найденные к этому "
                        "моменту статьи и цитаты."
                    )
                mark_degraded(
                    result,
                    "QUERY_TIMEOUT",
                    "Граф не завершился до внешнего дедлайна; возвращён последний доступный результат.",
                )
                result["error_code"] = "QUERY_TIMEOUT"
                yield _sse_event(
                    "state",
                    {
                        "progress": result.get("progress"),
                        "progress_detail": result.get("progress_detail"),
                        "result": _query_response(result, request.mode).model_dump(),
                    },
                )
                yield _sse_event(
                    "done", _query_response(result, request.mode).model_dump()
                )
                return

            kind, value = item
            if kind == "state":
                state = value
                yield _sse_event(
                    "state",
                    {
                        "progress": state.get("progress"),
                        "progress_detail": state.get("progress_detail"),
                        "result": _query_response(state, request.mode).model_dump(),
                    },
                )
            elif kind == "finished":
                result = await task
                yield _sse_event(
                    "done", _query_response(result, request.mode).model_dump()
                )
                return
            else:
                error = value
                logger.error(
                    "Query stream graph failed",
                    exc_info=(type(error), error, error.__traceback__),
                )
                yield _sse_event(
                    "error",
                    {
                        "error": {
                            "code": "INTERNAL",
                            "message": "Внутренняя ошибка обработки запроса.",
                            "retryable": True,
                        }
                    },
                )
                return

    return StreamingResponse(stream_events(), media_type="text/event-stream")
