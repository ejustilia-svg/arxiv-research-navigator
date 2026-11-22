# Backend

## Архитектура

FastAPI принимает запрос и запускает линейный workflow LangGraph. Данные берутся из `data/processed/papers.parquet` и `data/processed/chunks.jsonl`; BM25 индекс строится при первом запросе и кэшируется в процессе.

```mermaid
flowchart LR
    API[POST /query] --> PARSE[Разбор запроса]
    PARSE --> RETRIEVE[Поиск статей по mode]
    RETRIEVE --> COLLECT[Получение чанков]
    COLLECT --> ANSWER[Ответ и claims]
    ANSWER --> EXTRACT[Таблица: до 5 статей]
    EXTRACT --> VERIFY[Проверка цитат и ячеек]
    VERIFY --> RESPONSE[Ответ API]
```

1. `parse_query` переводит запрос на английский, если настроен LLM; иначе использует исходный текст.
2. `retrieve` выбирает источник статей по `mode` и записывает число найденных статей в `sources_searched`.
3. `collect` выбирает такой же источник и получает чанки. В режиме `test` это отфильтрованный BM25-корпус; в `production` пока возвращаются заглушки.
4. `generate_answer` формирует ответ и claims через Pydantic structured output. Индексы источников начинаются с 1.
5. `extract_table` отдельно для каждой из первых пяти найденных статей извлекает `method`, `datasets`, `metrics` и `citation_indices`.
6. `verify_citations` проверяет, что дословная цитата claim и значения каждой ячейки присутствуют в соответствующих чанках. Перед сравнением нормализуются регистр, пробелы, кавычки и варианты дефисов. Результат и неподтверждённые поля добавляются в ответ.

Для генерации answer передается не более `RAG_TOP_K` чанков по умолчанию 8, а текст каждого чанка ограничен 2500 символами. Для извлечения пяти полей таблицы для каждой статьи используется не более 5 чанков по 3000 символов. Значение `RAG_TOP_K` ограничивается сервером диапазоном от 1 до 12. При исчерпании лимита вывода API возвращает понятный ответ с флагом непроверенного результата вместо необработанного исключения.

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

Заполните `.env` значениями `NEURALDEEP_BASE_URL`, `NEURALDEEP_API_KEY` и `NEURALDEEP_MODEL`, затем запустите или перезапустите API, чтобы он перечитал настройки:

```powershell
uvicorn backend.app.main:app --reload
```

Все три настройки NeuralDeep необходимы для перевода запроса и генерации ответа/таблицы. Изменение `.env` требует перезапуска backend. Даже с LLM retrieval в режиме `test` остаётся BM25, а `production` пока использует заглушки. `.env` игнорируется Git; секреты не добавляйте в репозиторий. `ARXIV_DATA_DIR` необязателен и по умолчанию указывает на `data/` в корне проекта.

Frontend Vite по умолчанию работает на `http://localhost:5173`; FastAPI также разрешает `localhost` и `127.0.0.1` на порту `3000`. Клиент вызывает API напрямую. При другом адресе backend задайте `VITE_API_BASE_URL` в окружении Vite; по умолчанию используется `http://127.0.0.1:8000`.

## API

Документация FastAPI: <http://127.0.0.1:8000/docs>.

Проверка сервера:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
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

`POST /query` принимает обязательный `question`, `mode` (`test` по умолчанию), а также необязательные `period` (`from`, `to`) и `categories`. Frontend отправляет `mode: "test"`. Ответ содержит `mode`, `sources_searched`, `answer`, `review`, `papers`, `claims`, `table`, `citations` и `unverified_flags`. Отсутствие файлов корпуса в режиме `test` возвращает `503`.

## Статус интеграции (22.11.2026)

Frontend уже вызывает FastAPI по адресу `POST /query` и показывает ответ, источники, цитаты и таблицу. CORS разрешает локальные origins на портах `3000` и `5173`. `/health` проверен и возвращает `{"status":"ok"}`.

На момент отчёта:

- все 8 backend unit-тестов проходят;
- production-граф напрямую возвращает 10 stub-статей и 10 stub-чункков;
- `data/processed/chunks.jsonl` найден в рабочем каталоге: 38 988 536 байт, 44 079 строк; повторное скачивание не требуется;
- реальный test-запрос `POST /query` вернул HTTP 200 за 60.240 с: 7 статей, 10 цитат, 5 claims, 5 строк таблицы;
- Node.js v26.13.1 и npm 11.20.0 установлены;
- frontend-тесты проходят: 6 из 6; production-сборка успешна, 1655 модулей;

Для полноценного test-режима сначала выполните `python scripts/collect.py fulltext`, а затем перезапустите backend. Для test-режима достаточно наличия `papers.parquet` и `chunks.jsonl`; corpus уже подготовлен в рабочем проекте. При изменении corpus-файлов перезапустите backend, чтобы переинициализировать поиск.