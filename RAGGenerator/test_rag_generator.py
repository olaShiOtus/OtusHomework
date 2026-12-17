import unittest
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from rag_generator import RagGenerator


DATASET = Path(__file__).parent / "data" / "knowledge_base.json"


class RagGeneratorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.generator = RagGenerator(DATASET)

    def test_dataset_contains_ten_documents(self) -> None:
        self.assertEqual(len(self.generator.documents), 10)

    def test_retrieval_finds_git_document(self) -> None:
        result = self.generator.retrieve("Что делает git commit и как работать с ветками?")
        self.assertEqual(result[0]["document"]["id"], "git-workflow")

    def test_retrieval_finds_rag_document(self) -> None:
        result = self.generator.retrieve("Как работает retrieval augmented generation?")
        self.assertEqual(result[0]["document"]["id"], "rag")

    def test_generated_answer_contains_context_and_source(self) -> None:
        answer = self.generator.generate("Для чего нужен Docker Compose?")
        self.assertIn("Контекст для ответа:", answer)
        self.assertIn("Docker и контейнеры", answer)
        self.assertIn("Источники:", answer)

    def test_unknown_query_is_reported(self) -> None:
        answer = self.generator.generate("Космическая геодезия кристаллов")
        self.assertIn("не найдено", answer)

    def test_repository_alias_finds_git_document(self) -> None:
        result = self.generator.retrieve("Как создать репозиторий и ветку?")
        self.assertEqual(result[0]["document"]["id"], "git-workflow")

    def test_threshold_rejects_weak_matches(self) -> None:
        result = self.generator.retrieve(
            "Погода и температура в космосе",
            threshold=0.8,
        )
        self.assertEqual(result, [])

    def test_relevance_metrics_for_known_queries(self) -> None:
        cases = [
            ("Как создать git репозиторий?", "git-workflow"),
            ("Для чего нужен Docker?", "docker"),
            ("Что такое machine learning?", "machine-learning"),
        ]
        reciprocal_ranks = []
        precisions = []
        for query, expected_id in cases:
            results = self.generator.retrieve(query, limit=3)
            ids = [item["document"]["id"] for item in results]
            rank = ids.index(expected_id) + 1 if expected_id in ids else 0
            reciprocal_ranks.append(1 / rank if rank else 0)
            precisions.append(
                sum(document_id == expected_id for document_id in ids) / len(ids)
                if ids else 0
            )
        self.assertGreater(sum(reciprocal_ranks) / len(reciprocal_ranks), 0.9)
        self.assertGreater(sum(precisions) / len(precisions), 0.3)

    @patch("rag_generator.urlopen")
    def test_ollama_answer_uses_generated_context(self, urlopen_mock) -> None:
        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps(
            {"response": "Docker Compose запускает связанные контейнеры."}
        ).encode("utf-8")
        urlopen_mock.return_value = response

        answer = self.generator.generate(
            "Для чего нужен Docker Compose?",
            ollama_model="qwen2.5-coder:3b",
        )

        self.assertIn("Docker Compose запускает связанные контейнеры.", answer)
        self.assertIn("Docker и контейнеры", answer)


if __name__ == "__main__":
    unittest.main()
