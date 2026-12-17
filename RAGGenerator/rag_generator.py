import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path


TOKEN_PATTERN = re.compile(r"[a-zа-яё0-9]+", re.IGNORECASE)
STOP_WORDS = {
    "а", "и", "или", "для", "до", "из", "как", "к", "на", "не", "но",
    "о", "по", "при", "про", "с", "со", "то", "что", "это", "зачем",
}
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

    def retrieve(self, query: str, limit: int = 3) -> list[dict[str, object]]:
        query_vector = self._vectorize(query)
        scored = [
            (document, self._cosine(query_vector, document_vector))
            for document, document_vector in zip(self.documents, self.document_vectors)
        ]
        ranked = sorted(scored, key=lambda item: item[1], reverse=True)
        return [
            {"document": document, "score": score}
            for document, score in ranked[:limit]
            if score > 0
        ]

    def generate(self, query: str, limit: int = 3) -> str:
        retrieved = self.retrieve(query, limit)
        if not retrieved:
            return (
                "В локальной базе знаний не найдено документа, достаточно релевантного "
                "вашему запросу."
            )

        context_blocks = []
        answer_blocks = []
        for rank, result in enumerate(retrieved, start=1):
            document = result["document"]
            score = result["score"]
            context_blocks.append(
                f"[Источник {rank}: {document['title']}]\n{document['text']}"
            )
            sentences = re.split(r"(?<=[.!?])\s+", document["text"])
            answer_blocks.append(
                sentences[0] if len(sentences) > 1 else document["text"]
            )

        context = "\n\n".join(context_blocks)
        answer = " ".join(answer_blocks)
        sources = ", ".join(
            f"{result['document']['title']} ({result['score']:.3f})"
            for result in retrieved
        )
        return (
            f"{answer}\n\n"
            f"Контекст для ответа:\n{context}\n\n"
            f"Источники: {sources}"
        )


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
    args = parser.parse_args()

    if args.limit < 1:
        parser.error("--limit должен быть не меньше 1")

    generator = RagGenerator(args.dataset)
    query = args.query
    if not query:
        try:
            query = input("Введите вопрос: ").strip()
        except (EOFError, KeyboardInterrupt):
            return
    if not query:
        parser.error("Запрос не должен быть пустым")

    print(generator.generate(query, args.limit))


if __name__ == "__main__":
    main()
