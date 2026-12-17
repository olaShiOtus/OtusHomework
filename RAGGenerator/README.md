# RAG Generator

Учебный локальный RAG-генератор без внешних API и сетевых вызовов.

## Что реализовано

- локальный датасет из 10 текстовых документов в `data/knowledge_base.json`;
- извлечение релевантных документов методом TF-IDF и косинусного сходства;
- порог релевантности и расширение запросов основными синонимами;
- формирование текстового контекста из найденных документов;
- генерация extractive-ответа только на основании контекста;
- опциональная генерация через локальную Ollama;
- CLI-запуск и интерактивный ввод вопроса.

## Требования

- Python 3.10 или новее.
- Дополнительные библиотеки не нужны.

## Запуск

Из корня репозитория:

```powershell
python .\RAGGenerator\rag_generator.py "Как работает Git?"
python .\RAGGenerator\rag_generator.py "Для чего нужен Docker Compose?"
python .\RAGGenerator\rag_generator.py
```

Для генерации естественного ответа через локальную Ollama:

```powershell
python .\RAGGenerator\rag_generator.py "Как работает Git?" --ollama-model qwen2.5-coder:3b
```

Ollama должна быть доступна по адресу `http://localhost:11434`.
Если `--ollama-model` не указан, используется локальный extractive-режим без сетевых вызовов.

Для выборочного датасета и количества источников:

```powershell
python .\RAGGenerator\rag_generator.py "Что такое RAG?" --dataset .\RAGGenerator\data\knowledge_base.json --limit 2
```

## Тесты

```powershell
python -m unittest discover -s RAGGenerator -p "test_*.py" -v
```
