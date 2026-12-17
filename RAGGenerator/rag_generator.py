import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


TOKEN_PATTERN = re.compile(r"[a-zа-яё0-9]+", re.IGNORECASE)
STOP_WORDS = {
    "а", "и", "или", "для", "до", "из", "как", "к", "на", "не", "но",
    "о", "по", "при", "про", "с", "со", "то", "что", "это", "зачем",
}
QUERY_ALIASES = {
    "репозиторий": ("git", "репозиторий"),
    "ветка": ("git", "ветка"),
    "контейнер": ("docker", "контейнер"),
    "база": ("sql", "database", "база"),
    "смысловой": ("rag", "retrieval", "смысловой"),
    "machine": ("machine", "машинное"),
    "learning": ("learning", "обучение"),
}
DEFAULT_THRESHOLD = 0.08
ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = ROOT / "data" / "knowledge_base.json"


def tokenize(text: str) -> list[str]:
    return [
        token.lower()
        for token in TOKEN_PATTERN.findall(text)
        if token.lower() not in STOP_WORDS
    ]


class RagGenerator:
    def __init__(self, dataset_path: Path) -> None:
        self.documents = self._load_documents(dataset_path)
        self.idf = self._build_idf([document["text"] for document in self.documents])
        self.document_vectors = [self._vectorize(document["text"]) for document in self.documents]

    @staticmethod
    def _load_documents(dataset_path: Path) -> list[dict[str, str]]:
        with dataset_path.open("r", encoding="utf-8") as file:
            documents = json.load(file)
        if not isinstance(documents, list) or not documents:
            raise ValueError("Датасет должен быть непустым списком документов.")
        for document in documents:
            if not all(key in document for key in ("id", "title", "text")):
                raise ValueError("Документ должен содержать поля id, title и text.")
        return documents

    def _build_idf(self, texts: list[str]) -> dict[str, float]:
        document_frequency: Counter[str] = Counter()
        for text in texts:
            document_frequency.update(set(tokenize(text)))
        return {
            token: math.log((1 + len(texts)) / (1 + frequency)) + 1
            for token, frequency in document_frequency.items()
        }

    def _vectorize(self, text: str) -> dict[str, float]:
        counts = Counter(tokenize(text))
        weighted = {
            token: count * self.idf.get(token, 1.0)
            for token, count in counts.items()
        }
        norm = math.sqrt(sum(value * value for value in weighted.values()))
        if norm:
            return {token: value / norm for token, value in weighted.items()}
        return {}

    @staticmethod
    def _cosine(left: dict[str, float], right: dict[str, float]) -> float:
        if not left or not right:
            return 0.0
        shared = left.keys() & right.keys()
        return sum(left[token] * right[token] for token in shared)

    def retrieve(
        self,
        query: str,
        limit: int = 3,
        threshold: float = DEFAULT_THRESHOLD,
    ) -> list[dict[str, object]]:
        query_tokens = tokenize(query)
        for token in list(query_tokens):
            query_tokens.extend(QUERY_ALIASES.get(token, ()))
        expanded_query = " ".join(query_tokens)
        query_vector = self._vectorize(expanded_query)
        scored = [
            (document, self._cosine(query_vector, document_vector))
            for document, document_vector in zip(self.documents, self.document_vectors)
        ]
        ranked = sorted(scored, key=lambda item: item[1], reverse=True)
        return [
            {"document": document, "score": score}
            for document, score in ranked[:limit]
            if score >= threshold
        ]

    def generate(
        self,
        query: str,
        limit: int = 3,
        threshold: float = DEFAULT_THRESHOLD,
        ollama_model: str | None = None,
        ollama_url: str = "http://localhost:11434",
    ) -> str:
        retrieved = self.retrieve(query, limit, threshold)
        if not retrieved:
            return (
                "В локальной базе знаний не найдено документа, достаточно релевантного "
                "вашему запросу."
            )

        context_blocks = []
        for rank, result in enumerate(retrieved, start=1):
            document = result["document"]
            context_blocks.append(
                f"[Источник {rank}: {document['title']}]\n{document['text']}"
            )

        context = "\n\n".join(context_blocks)
        sources = ", ".join(
            f"{result['document']['title']} ({result['score']:.3f})"
            for result in retrieved
        )

        if ollama_model:
            answer = self._generate_with_ollama(
                query=query,
                context=context,
                model=ollama_model,
                ollama_url=ollama_url,
            )
        else:
            answer = " ".join(
                re.split(r"(?<=[.!?])\s+", result["document"]["text"], maxsplit=1)[0]
                for result in retrieved
            )
        return (
            f"{answer}\n\n"
            f"Контекст для ответа:\n{context}\n\n"
            f"Источники: {sources}"
        )

    @staticmethod
    def _generate_with_ollama(
        query: str,
        context: str,
        model: str,
        ollama_url: str,
    ) -> str:
        prompt = (
            "Ответь кратко и по существу только на основе контекста ниже.\n"
            "Если контекста недостаточно, прямо скажи об этом. Не выдумывай факты "
            "и не упоминай документы, которых нет в контексте.\n\n"
            f"Контекст:\n{context}\n\n"
            f"Вопрос пользователя:\n{query}\n\n"
            "Ответ:"
        )
        payload = json.dumps(
            {
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.1},
            }
        ).encode("utf-8")
        request = Request(
            f"{ollama_url.rstrip('/')}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=300) as response:
                result = json.loads(response.read().decode("utf-8"))
        except (HTTPError, URLError, TimeoutError) as error:
            raise RuntimeError(
                f"Не удалось получить ответ от локальной Ollama: {error}"
            ) from error
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise RuntimeError(
                "Ollama вернула ответ в некорректном формате JSON."
            ) from error

        answer = result.get("response")
        if not isinstance(answer, str) or not answer.strip():
            raise RuntimeError("Ollama вернула пустой или некорректный ответ.")
        return answer.strip()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Локальный RAG-генератор на мини-датасете"
    )
    parser.add_argument("query", nargs="?", help="Вопрос для генератора")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
        help="Путь к JSON-файлу с документами",
    )
    parser.add_argument("--limit", type=int, default=3, help="Количество источников")
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="Минимальное косинусное сходство для выдачи документа",
    )
    parser.add_argument(
        "--ollama-model",
        help="Локальная модель Ollama для генерации ответа",
    )
    parser.add_argument(
        "--ollama-url",
        default="http://localhost:11434",
        help="Адрес локального API Ollama",
    )
    args = parser.parse_args()

    if args.limit < 1:
        parser.error("--limit должен быть не меньше 1")
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold должен находиться в диапазоне от 0 до 1")

    generator = RagGenerator(args.dataset)
    query = args.query
    if not query:
        try:
            query = input("Введите вопрос: ").strip()
        except (EOFError, KeyboardInterrupt):
            return
    if not query:
        parser.error("Запрос не должен быть пустым")

    try:
        print(
            generator.generate(
                query,
                args.limit,
                args.threshold,
                args.ollama_model,
                args.ollama_url,
            )
        )
    except RuntimeError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
