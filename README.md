# arXiv Research Navigator

Навигатор по научным статьям: собирает статьи arXiv по теме и периоду, отвечает на вопросы («какие подходы к X появились за год?») и строит таблицу сравнения (метод, датасет, метрики), где каждая ячейка подкреплена цитатой из статьи, а непроверенные значения помечены.

Финальный проект курса «Введение в LLM». Отчёты по этапам: чекпоинт 1, чекпоинт 2.

## Как работает

```mermaid
flowchart LR
    Q[Вопрос и фильтры] --> P[Перевод запроса]
    P --> S[BM25 + FAISS]
    S --> A[Ответ и таблица]
    A --> V[Проверка цитат]
```

- FAISS объединяется с BM25 через RRF. Если индекс отсутствует или не совпадает с корпусом, поиск продолжает работать по BM25.
- LLM необязателен: без него запрос ищется по исходному тексту, а ответ помечается как деградированный.
- Сбой LLM не удаляет найденные статьи и цитаты. Частичный результат возвращается с `degraded`, `error_code` и `unverified_flags`.
- Режим `production` сейчас возвращает демонстрационные записи; реальный веб-поиск не подключён.

## Быстрый запуск

Нужны Python 3.13+, Node.js и npm. Команды приведены для Windows PowerShell из корня репозитория.

1. Создайте окружение и установите backend-зависимости:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

2. Для LLM-ответов задайте в `.env` `NEURALDEEP_BASE_URL`, `NEURALDEEP_API_KEY` и `NEURALDEEP_MODEL`. Без этих значений доступны поиск и резервный ответ.

3. Запустите backend и frontend в отдельных терминалах:

```powershell
python -m uvicorn backend.app.main:app --reload
```

```powershell
cd frontend
npm install
npm run dev
```

Откройте URL, который напечатает Vite. Backend по умолчанию: `http://127.0.0.1:8000`; Swagger: `/docs`.

## Данные и настройки

Для поиска в режиме `test` нужны `data/processed/papers.parquet` и `data/processed/chunks.jsonl`. FAISS-файлы `chunks.faiss` и `chunks.faiss.json` необязательны: при их отсутствии или несовпадении включается BM25. Построить dense-индекс можно так:

```powershell
python scripts/build_chunk_index.py
```

Основные переменные `.env`:

| Переменная | По умолчанию | Назначение |
| --- | --- | --- |
| `ARXIV_DATA_DIR` | `data/` | Каталог корпуса |
| `EMBED_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Модель эмбеддингов FAISS |
| `RAG_TOP_K` | `8` | Число фрагментов для ответа |
| `LLM_TIMEOUT_SECONDS` | `60` | Таймаут вызова LLM |
| `LLM_CONNECT_TIMEOUT_SECONDS` | `10` | Таймаут подключения к LLM |
| `LLM_MAX_RETRIES` | `2` | Число повторов клиента LLM |
| `QUERY_DEADLINE_SECONDS` | `120` | Общий дедлайн запроса |

Дополнительные параметры и устройство workflow описаны в [docs/backend.md](docs/backend.md).

## API

| Endpoint | Назначение |
| --- | --- |
| `GET /health` | Проверка доступности процесса |
| `GET /ready` | Статусы корпуса, dense-индекса и LLM |
| `POST /query` | Поиск и генерация ответа |

Минимальный запрос:

```json
{"question":"Какие методы RAG используют?","mode":"test"}
```

`POST /query` принимает `question`, `mode` (`test` или `production`), необязательные `period` (`from`, `to`) и `categories`. Ответ содержит статьи, claims, таблицу, citations, флаги проверки и поля деградации. Если обработка превышает общий дедлайн, API возвращает последний доступный результат с `degraded=true` и `error_code="QUERY_TIMEOUT"`; если граф успевает завершить поиск, найденные статьи и цитаты сохраняются. Ошибки API имеют единый формат:

```json
{"error":{"code":"INVALID_REQUEST","message":"Параметры запроса некорректны.","details":[],"retryable":false}}
```

## Проверки

[Метрики поиска, цитат и ссылок](docs/rag_metrics.md). Для пересчёта по сохранённым прогонам достаточно Python и файлов репозитория.

```bash
python scripts/eval_rag.py --historical
python scripts/test_eval_rag.py
```

```powershell
Push-Location backend
python -m unittest discover -s tests -v
Pop-Location

Push-Location frontend
npm run test:panel
npm run build
Pop-Location
```

Архитектура API: [docs/backend.md](docs/backend.md). Отчёты проекта: [checkpoint 1](docs/checkpoint1_report.md), [checkpoint 2](docs/checkpoint2_report.md). Дизайн интерфейса: [docs/design_system.md](docs/design_system.md).

Скриншоты сделаны в Chrome при разрешении 1440×1000. Логотип сделан с помощью ChatGPT, вектор в `frontend/public/brand/` перерисован по этому изображению.

### Главная страница

Поисковая строка, фильтры периода и категорий arXiv, примеры исследовательских вопросов.

![Главная страница NaviGators с формой поиска и примерами вопросов](docs/screenshots/01-home.png)

### Ответ с цитатами

Ответ со ссылками на источники и отдельной отметкой утверждения, не подтверждённого цитатой.

![Ответ NaviGators с нумерованными ссылками на источники](docs/screenshots/02-ai-answer.png)

### Список статей

Карточки с авторами, датой, кратким описанием, категориями и показателем релевантности.

![Список научных статей NaviGators](docs/screenshots/03-papers.png)

### Сравнительная таблица

Задача, метод, датасеты, метрики и результат. Непроверенные значения выделены тёплым акцентом.

![Сравнительная таблица NaviGators](docs/screenshots/04-comparison.png)

### Панель источников

Данные выбранной статьи, аннотация и подтверждающие цитаты. Цитата из текста статьи ведёт к своему абзацу в HTML-версии на arXiv, цитата из аннотации ведёт на страницу статьи. Кнопки внизу открывают страницу статьи (HTML-версию) и PDF на arXiv. Ответ остаётся доступным в центре.

![Правая панель NaviGators со статьёй и подтверждающей цитатой](docs/screenshots/05-expanded-sources.png)
