import importlib.util
from pathlib import Path
import unittest

MODEL_PATH = Path(__file__).with_name("llm_model-hm1.py")
SPEC = importlib.util.spec_from_file_location("llm_model", MODEL_PATH)
if SPEC is None or SPEC.loader is None:
    raise ImportError(f"Unable to load model from {MODEL_PATH}")
MODEL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODEL)
CAT_EXAMPLES = MODEL.CAT_EXAMPLES
TRAINING_EXAMPLES = MODEL.TRAINING_EXAMPLES
TestLLM = MODEL.TestLLM


class TestChecklistModel(unittest.TestCase):
    def setUp(self) -> None:
        self.model = TestLLM()
        self.model.train(CAT_EXAMPLES, TRAINING_EXAMPLES)

    def test_existing_bigram_prediction_still_works(self) -> None:
        self.assertEqual(self.model.predict_next_word("кот"), "спит")

    def test_classifies_requirement_using_training_examples(self) -> None:
        self.assertEqual(
            self.model.classify_requirement("Выбрать уровень Professional и проверить выдачу"),
            "level",
        )

    def test_classifies_filter_reset_requirement(self) -> None:
        self.assertEqual(
            self.model.classify_requirement(
                "После сброса фильтров значения очищаются и выдача возвращается к исходному состоянию"
            ),
            "reset_filters",
        )

    def test_generated_checklist_includes_input_and_url(self) -> None:
        requirement = "Поиск находит курсы по части названия."
        checklist = self.model.generate_checklist(
            requirement,
            "https://otus.ru/catalog/courses?categories=programming",
        )
        self.assertIn(requirement, checklist)
        self.assertIn("TC-01. Поиск по каталогу", checklist)
        self.assertIn("https://otus.ru/catalog/courses?categories=programming", checklist)

    def test_empty_requirements_are_reported(self) -> None:
        with self.assertRaises(ValueError):
            self.model.generate_checklist(" \n# заголовок\n", "https://example.com")


if __name__ == "__main__":
    unittest.main()
