import unittest
from pathlib import Path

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


if __name__ == "__main__":
    unittest.main()
