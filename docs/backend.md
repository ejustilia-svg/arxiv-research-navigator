# Backend

## Архитектура

FastAPI принимает запрос и запускает линейный workflow LangGraph. Данные берутся из `data/processed/papers.parquet` и `data/processed/chunks.jsonl`. В режиме `test` BM25 объединяется с dense-поиском через FAISS и Reciprocal Rank Fusion (RRF); векторы и соответствие `chunk_id` хранятся в `chunks.faiss` и `chunks.faiss.json`. Коллекция Qdrant содержит перенесённые векторы и payload, но текущий backend пока не использует её для поиска.

```mermaid
flowchart LR
    API[POST /query] --> PARSE[Разбор запроса]
    PARSE --> RETRIEVE[Гибридный поиск статей и чанков]
    RETRIEVE --> ANSWER[Ответ и claims]
    ANSWER --> EXTRACT[Таблица: до 5 статей]
    EXTRACT --> VERIFY[Проверка цитат и ячеек]
    VERIFY --> RESPONSE[Ответ API]
```

1. `parse_query` переводит запрос на английский, если настроен LLM; иначе использует исходный текст.
2. `retrieve` одним вызовом получает статьи и чанки. В режиме `test` фильтры по периоду и категориям применяются до поиска. BM25 и FAISS независимо ранжируют кандидатов, после чего ранги объединяются через RRF с константой 60. Для dense-поиска query embedding L2-нормализуется; сохранённые векторы также нормализованы, а FAISS использует inner product, эквивалентный cosine similarity для таких векторов. Если FAISS-индекс не загружен, работает BM25 без dense-ветки. В `production` пока возвращаются заглушки.
3. `generate_answer` формирует ответ и claims через Pydantic structured output. Индексы источников начинаются с 1.
4. `extract_table` отдельно для каждой из первых пяти найденных статей извлекает `method`, `datasets`, `metrics` и `citation_indices`.
5. `verify_citations` проверяет, что дословная цитата claim и значения каждой ячейки присутствуют в соответствующих чанках. Перед сравнением нормализуются регистр, пробелы, кавычки и варианты дефисов. Результат и неподтверждённые поля добавляются в ответ.

Для генерации answer передается не более `RAG_TOP_K` чанков по умолчанию 8, а текст каждого чанка ограничен 2500 символами. Извлечение таблицы ограничено пятью статьями и одним LLM-вызовом на статью; обработка останавливается по общему дедлайну запроса. Внутренний дедлайн оставляет время на завершение графа и проверку цитат; внешний таймаут длиннее него на 15 секунд. Если граф не успел завершиться, API возвращает HTTP 200 с последним доступным state, `degraded=true` и `error_code=QUERY_TIMEOUT`. Значение `RAG_TOP_K` ограничивается сервером диапазоном от 1 до 12. LLM-сбои возвращают частичный ответ с `degraded`, `error_code` и флагами проверки; найденные статьи и citations сохраняются.

`mode` принимает `test` (по умолчанию) или `production`. Production source сейчас **не обращается в интернет**: он возвращает до 10 демонстрационных статей и чанков. Число можно изменить через `PRODUCTION_STUB_COUNT`; реальный веб-поиск пока не подключён.

Проверка подтверждает наличие текста в чанке, но не его семантическую связь с утверждением. Непрошедшие проверку значения остаются помеченными как непроверенные.

## Запуск

Из корня репозитория в PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Полные тексты нужны для поиска. Если `data/processed/chunks.jsonl` ещё не создан:

```powershell
python scripts/collect.py fulltext
```

Для гибридного поиска по умолчанию используется компактная модель `sentence-transformers/all-MiniLM-L6-v2` (384 измерения, усечение текста до 256 токенов). Имя можно переопределить через `EMBED_MODEL`. Локальный `fastembed` скачает веса модели при первом запуске; дальнейшая генерация embeddings выполняется локально. Сборщик показывает прогресс и ETA, добавляя векторы в FAISS партиями. По умолчанию используются `EMBEDDING_BATCH_SIZE=128`, `EMBEDDING_THREADS=4` и `parallel=None` (без data-parallel worker-пула). После смены модели dense-индекс необходимо перестроить. После установки зависимостей один раз постройте индекс:

```powershell
python scripts/build_chunk_index.py
```

Скрипт создаёт `data/processed/chunks.faiss` и манифест `data/processed/chunks.faiss.json`. При изменении корпуса или модели перестройте индекс. При запуске backend проверяет модель, порядок `chunk_id`, контрольную сумму корпуса и соответствие файла индекса манифесту.

## Перенос FAISS в Qdrant

Для запуска Qdrant локально через Docker из корня проекта выполните:

```powershell
docker compose up -d qdrant
Invoke-RestMethod http://localhost:6333/healthz
python -m pip install -r requirements.txt
```

Перенесите готовый индекс вместе с payload:

```powershell
python scripts/migrate_faiss_to_qdrant.py --collection arxiv_chunks --batch-size 256
```

Скрипт проверяет manifest и порядок корпуса теми же проверками, что используются backend. ID точки равен позиции в FAISS (`0`–`44078` для текущего набора); payload содержит `chunk_id` и полный текст. Коллекция создаётся с метрикой cosine. После загрузки скрипт сверяет число точек, проверяет payload точки `0` и выполняет тестовый векторный поиск. Существующая коллекция не перезаписывается без явного `--recreate`:

```powershell
python scripts/migrate_faiss_to_qdrant.py --collection arxiv_chunks --recreate
```

Qdrant сохраняет данные в Docker volume `qdrant_storage`. `--recreate` удаляет целевую коллекцию целиком. Если перенос прервался после создания коллекции, запустите команду повторно с `--recreate`. Сам перенос не меняет backend: test-поиск продолжает читать FAISS-индекс локально.

## Запуск backend

Заполните `.env` значениями `NEURALDEEP_BASE_URL`, `NEURALDEEP_API_KEY` и `NEURALDEEP_MODEL`, если нужны перевод запроса и генерация ответа/таблицы. `NEURALDEEP_MAX_COMPLETION_TOKENS` задаёт максимальную длину ответа модели; по умолчанию — 16384, допустимый диапазон — 1024–32768. `LLM_TIMEOUT_SECONDS` (60), `LLM_CONNECT_TIMEOUT_SECONDS` (10), `LLM_MAX_RETRIES` (2), `LLM_RETRY_BACKOFF_SECONDS` (0.5) и `QUERY_DEADLINE_SECONDS` (120) ограничивают запросы к модели и общий запрос; для них применяются серверные минимумы и максимумы. `.env` игнорируется Git; секреты не добавляйте в репозиторий.

Запустите API из корня проекта:

```powershell
uvicorn backend.app.main:app --reload
```

Перевод и генерация требуют все три настройки NeuralDeep. BM25 и dense-поиск в режиме `test` выполняются локально; без LLM backend запускается с резервным ответом. Изменение `.env` требует перезапуска backend. `ARXIV_DATA_DIR` необязателен и по умолчанию указывает на `data/` в корне проекта.

Frontend Vite по умолчанию работает на `http://localhost:5173`; FastAPI также разрешает `localhost` и `127.0.0.1` на порту `3000`. Клиент вызывает API напрямую. При другом адресе backend задайте `VITE_API_BASE_URL` в окружении Vite; по умолчанию используется `http://127.0.0.1:8000`.

## API

Документация FastAPI: <http://127.0.0.1:8000/docs>.

Проверка сервера:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/ready
```

Запрос:

```powershell
$body = @{
  question = "Какие методы RAG используют?"
  mode = "test"
  period = @{ from = "2025-11-01"; to = "2026-10-31" }
  categories = @("cs.CL", "cs.AI")
} | ConvertTo-Json -Depth 4

Invoke-RestMethod http://127.0.0.1:8000/query `
  -Method Post -ContentType "application/json" -Body $body
```

`POST /query` принимает обязательный `question`, `mode` (`test` по умолчанию), а также необязательные `period` (`from`, `to`) и `categories`. Frontend отправляет `mode: "test"`. Ответ содержит `mode`, `sources_searched`, `answer`, `review`, `papers`, `claims`, `table`, `citations`, `unverified_flags`, `degraded` и `error_code`. Ошибки HTTP используют `{error: {code, message, details, retryable}}`; `/ready` сообщает статус корпуса, dense-индекса и LLM.

## Статус интеграции (07.12.2026)

Полный валидационный прогон извлечения выполнен с гибридным отбором фрагментов внутри известной статьи. Результаты сохранены в `data/eval_results/` и кратко зафиксированы в `docs/validation_cp2.md`; это предварительные метрики на dev-наборе без человеческой проверки статуса всех записей.

На момент отчёта:

- все 12 backend unit-тестов проходят;
- гибридный поиск объединяет BM25 и FAISS через RRF;
- 44 079 FAISS-векторов перенесены в Qdrant с `chunk_id` и текстом в payload; health-check коллекции и тестовый поиск прошли;
- production-граф напрямую возвращает 10 stub-статей и 10 stub-чункков;
- `data/processed/chunks.jsonl` найден в рабочем каталоге: 38 988 536 байт, 44 079 строк; повторное скачивание не требуется;
- реальный test-запрос `POST /query` вернул HTTP 200 за 60.240 с: 7 статей, 10 цитат, 5 claims, 5 строк таблицы;
- Node.js v26.13.1 и npm 11.20.0 установлены;
- frontend-тесты проходят: 6 из 6; production-сборка успешна, 1655 модулей;

Для полноценного test-режима должны быть созданы `papers.parquet`, `chunks.jsonl` и dense-индекс с манифестом. После изменения корпуса перестройте индекс и перезапустите backend.

### Прогон валидации гибридного поиска

Выполнен прогон валидации гибридного поиска для 1000 запросов из Arxiv. Результаты:

- 985 успешных ответов с полями `answer`, `table` и `review`;
- 15 ответов с предупреждением о недостаточном числе статей (менее 5);
- 5 ответов с ошибкой валидации (например, таймауты, 503 ошибки);
- 2 ответа с отсутствующим полем `review`.

Планируется доработка обработки ошибок и улучшение качества stub-ответов в режиме `production`.