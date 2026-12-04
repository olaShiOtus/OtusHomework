# JSONPlaceholder API tests with Ollama

Проект запускает локальную модель Ollama в Docker и использует её для
генерации контрактных API-тестов JSONPlaceholder на Python, pytest и requests.
Для генерации используется минимальная OpenAPI-спецификация операций,
покрываемых тестами.

## Требования

- Python 3.10+
- Docker Desktop с Docker Compose

## Установка и запуск Ollama

Из корня проекта:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
.\scripts\start-ollama.ps1
```

Скрипт запускает контейнер `ollama/ollama` и загружает модель
`qwen2.5-coder:3b`. Первый запуск может занять несколько минут и потребует
скачать образ Docker и модель.

## Генерация тестов

```powershell
python .\scripts\generate_tests.py
```

Генератор передаёт промпт из `prompts/api_tests.prompt.txt` и спецификацию
`openapi/jsonplaceholder.yaml` локальному Ollama API, проверяет синтаксис,
наличие ровно трёх pytest-тестов и запускает их. Результат сохраняется в
`tests/test_jsonplaceholder_api.py`, только если все тесты прошли; иначе
текущий файл не перезаписывается.

Для другой модели или адреса Ollama:

```powershell
python .\scripts\generate_tests.py --model qwen2.5-coder:3b --ollama-url http://localhost:11434
```

## Запуск тестов

```powershell
python -m pytest -v
```

Тесты обращаются к публичному API, поэтому для их выполнения нужен доступ в
интернет. JSONPlaceholder имитирует создание записи и не сохраняет её.

Остановить контейнер:

```powershell
docker compose down
```
