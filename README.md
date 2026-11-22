# arXiv Research Navigator

Навигатор по научным статьям: собирает статьи arXiv по теме и периоду, отвечает на вопросы
(«какие подходы к X появились за год?») и строит таблицу сравнения (метод, датасет, метрики),
где каждая ячейка подкреплена цитатой из статьи, а непроверенные значения помечены.

Финальный проект курса «Введение в LLM». Отчёты по этапам: [чекпоинт 1](docs/checkpoint1_report.md), [чекпоинт 2](docs/checkpoint2_report.md).

> **Статус на 22.11.2026:** backend и frontend имеют рабочий API-контракт (`POST /query`) и CORS-настройки. 8 backend unit-тестов проходят. `data/processed/chunks.jsonl` найден (38 988 536 байт, 44 079 строк). Node.js v26.13.1 и npm 11.20.0 установлены. 6 frontend-тестов проходят, production-сборка успешна. Реальный test-запрос к `POST /query` вернул HTTP 200 за 60.240 с.

## Что проверено

- Backend и frontend подключены через `POST /query` и работают локально.
- `GET /health` возвращает `{"status":"ok"}`.
- Backend unit-тесты: 8 из 8 проходят.
- Frontend unit-тесты: 6 из 6 проходят.
- Production-сборка frontend: успешна.
- Test-запрос к backend: HTTP `200`, 7 найденных статей, ответ за 60.240 секунды.
- Node.js: v26.13.1, npm: 11.20.0.

Подробнее о проверках: [docs/checkpoint2_report.md](docs/checkpoint2_report.md).

## Структура проекта

```text
arxiv-research-navigator/
├── backend/app/                  # FastAPI и LangGraph-пайплайн
│   ├── main.py                   # endpoints /health и /query
│   ├── schemas.py                # входные и выходные Pydantic-модели
│   ├── graph/                    # workflow и узлы обработки запроса
│   ├── services/                 # corpus, BM25 и источники данных
│   └── utils/llm.py              # подключение к NeuralDeep/LLM
├── frontend/                     # React + TypeScript + Vite
│   ├── src/pages/                # главная и рабочая страницы
│   ├── src/components/           # интерфейс ответов, карточек и таблицы
│   └── src/lib/api.ts            # вызов backend API
├── src/navigator/collect/        # сбор arXiv и Semantic Scholar данных
├── scripts/collect.py            # CLI загрузки corpus и фрагментов
├── data/
│   ├── processed/papers.parquet  # метаданные корпуса
│   ├── processed/chunks.jsonl    # фрагменты полных текстов для поиска
│   └── STATS.md                  # статистика корпуса
├── docs/                         # отчёты, архитектура и дизайн
├── config/corpus.yaml            # настройки корпуса и поисковые запросы
├── .env.example                  # шаблон переменных окружения
└── requirements.txt              # Python-зависимости
```

## Быстрый запуск

Нужны Python 3.13, Node.js и npm. Все команды ниже выполняются в корне репозитория на Windows PowerShell.

### 1. Установить Python-зависимости

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 2. Настроить переменные окружения

Скопируйте шаблон:

```powershell
Copy-Item .env.example .env
```

Заполните `.env`:

```dotenv
NEURALDEEP_BASE_URL=<URL API>
NEURALDEEP_API_KEY=<API-ключ>
NEURALDEEP_MODEL=<название модели>
ARXIV_DATA_DIR=
RAG_TOP_K=8
RAG_MAX_PAPERS=20
PRODUCTION_STUB_COUNT=10
```

Для запуска BM25-поиска достаточно уже подготовленных файлов:

- `data/processed/papers.parquet` — метаданные статей;
- `data/processed/chunks.jsonl` — фрагменты текста для поиска.

LLM-переменные нужны для перевода запроса и генерации ответа с таблицей. Без них backend всё равно запускается и доступен для health-check и тестовых сценариев.

Не добавляйте `.env` и API-ключи в Git.

### 3. Запустить backend

Откройте первое окно терминала из корня проекта:

```powershell
.\.venv\Scripts\Activate.ps1
uvicorn backend.app.main:app --reload
```

Backend доступен по адресу:

- API: http://127.0.0.1:8000
- Swagger: http://127.0.0.1:8000/docs
- Health-check: http://127.0.0.1:8000/health

Проверка:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

Ожидаемый ответ:

```json
{"status":"ok"}
```

### 4. Запустить frontend

Откройте второе окно терминала:

```powershell
cd frontend
npm install
npm run dev
```

Обычно интерфейс открывается по адресу http://localhost:5173. Адрес покажет сама команда Vite, если порт занят.

По умолчанию frontend обращается к backend по адресу `http://127.0.0.1:8000`. Другой адрес можно задать переменной `VITE_API_BASE_URL` в frontend или `.env.local`:

```dotenv
VITE_API_BASE_URL=http://127.0.0.1:8000
```

### 5. Проверить API вручную

```powershell
$body = @{
  question = "Какие методы RAG используют?"
  mode = "test"
  period = @{
    from = "2025-11-01"
    to = "2026-10-31"
  }
  categories = @("cs.CL", "cs.AI")
} | ConvertTo-Json -Depth 4

Invoke-RestMethod http://127.0.0.1:8000/query `
  -Method Post `
  -ContentType "application/json" `
  -Body $body
```

## Данные corpus

Файл `data/processed/chunks.jsonl` уже подготовлен в проекте: 38 988 536 байт, 44 079 строк. Повторно скачивать corpus для обычного test-запуска не нужно.

Чтобы обновить полный corpus заново:

```powershell
python scripts/collect.py fulltext
```

Это необязательно для быстрого запуска, а основной корпус уже собран. Для эталонных датасетов QASPER и ArxivDIGESTables можно выполнить:

```powershell
python scripts/collect.py evalsets
```

Этапы `meta` и `s2` не нужны для обычного запуска: они заново собирают и могут изменить корпус.

## Тестирование

Backend:

```powershell
Push-Location backend
python -m unittest discover -s tests -v
Pop-Location
```

Frontend:

```powershell
cd frontend
npm run test:panel
npm run build
```

Описание API и архитектуры: [docs/backend.md](docs/backend.md). Описание интерфейса: [docs/design_system.md](docs/design_system.md).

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
