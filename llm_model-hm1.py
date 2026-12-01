import argparse
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional


TOKENS = re.compile(r"[a-zа-яё0-9]+", re.IGNORECASE)

TRAINING_EXAMPLES: list[tuple[str, str]] = [
    ("направление программирование выбрать категорию раздел каталога", "direction"),
    ("изменить направление курса и увидеть список программирования", "direction"),
    ("фильтр уровня basic professional advanced уровень сложности", "level"),
    ("выбрать уровень обучения для курса", "level"),
    ("тип обучения курсы специализации подготовительные программы", "course_type"),
    ("фильтр типа курса выбрать специализацию", "course_type"),
    ("продолжительность длительность от и до месяцев диапазон", "duration"),
    ("изменить границы срока обучения в месяцах", "duration"),
    ("поиск по названию найти курс поисковая строка", "search"),
    ("ввести запрос и отфильтровать результаты поиска", "search"),
    ("карточка курса название дата начала стоимость ссылка описание", "course_cards"),
    ("открыть страницу курса из карточки каталога", "course_cards"),
    ("одновременно выбрать несколько фильтров параметры выдачи", "filter_combination"),
    ("комбинация фильтров категория и уровень курса", "filter_combination"),
    ("нет результатов пустая выдача сообщение совпадений", "no_results"),
    ("показать пустое состояние если ничего не найдено", "no_results"),
    ("сбросить очистить фильтры вернуть начальные значения", "reset_filters"),
    ("очистка выбранных параметров восстановить каталог", "reset_filters"),
    ("после сброса фильтров значения очищаются выдача возвращается к исходному состоянию", "reset_filters"),
    ("значения очищены фильтры сброшены первоначальное состояние каталога", "reset_filters"),
    ("адрес url query параметры фильтра восстановление после обновления", "url_state"),
    ("ссылка сохраняет выбранную категорию после перезагрузки страницы", "url_state"),
    ("мобильный адаптивный экран ширина горизонтальная прокрутка", "responsive"),
    ("проверить отображение на смартфоне и планшете", "responsive"),
    ("доступность клавиатура tab фокус кнопки поля управления", "accessibility"),
    ("элементы имеют подписи и доступны без мыши", "accessibility"),
]

CAT_EXAMPLES = [
    "кот спит на диване",
    "кот ест рыбу",
    "кот играет с мячом",
    "кот спит на окне",
    "кот гуляет по улице",
    "кот ест молоко",
    "кот играет с мышкой",
    "кот спит в коробке",
    "кот смотрит в окно",
    "кот гуляет в парке",
]

SCENARIOS: dict[str, tuple[str, str, str]] = {
    "direction": (
        "Фильтр по направлению",
        "Открыть страницу и выбрать направление «Программирование». Затем переключить направление и вернуться к программированию.",
        "Выбранное направление отмечено; список содержит курсы выбранного направления и обновляется при переключении.",
    ),
    "level": (
        "Фильтр по уровню",
        "Последовательно выбрать Basic, Professional и Advanced; проверить карточки после каждого выбора.",
        "В выдаче остаются курсы выбранного уровня; выбранное значение видно в фильтре.",
    ),
    "course_type": (
        "Фильтр по типу обучения",
        "Проверить значения «Курсы», «Специализации» и «Подготовительные курсы» по очереди.",
        "В выдаче остаются элементы выбранного типа обучения.",
    ),
    "duration": (
        "Фильтр по продолжительности",
        "Изменить нижнюю и верхнюю границы продолжительности, включая крайние значения диапазона.",
        "Отображаемые курсы соответствуют выбранному диапазону; границы отображаются корректно.",
    ),
    "search": (
        "Поиск по каталогу",
        "Ввести часть названия существующего курса, очистить запрос, затем выполнить поиск по строке без совпадений.",
        "Результаты обновляются по запросу; очистка возвращает список, а отсутствие совпадений обрабатывается без ошибки.",
    ),
    "course_cards": (
        "Содержание карточек курсов",
        "Проверить несколько карточек и открыть одну из них по ссылке.",
        "Карточки показывают название, тип, дату начала и длительность; ссылка ведёт на соответствующую страницу курса.",
    ),
    "filter_combination": (
        "Комбинация фильтров",
        "Выбрать направление, уровень и тип обучения одновременно, затем изменить один из параметров.",
        "Выдача учитывает все выбранные параметры; изменение одного фильтра не сбрасывает остальные без причины.",
    ),
    "no_results": (
        "Пустая выдача",
        "Задать заведомо несуществующий поисковый запрос или комбинацию фильтров без совпадений.",
        "Показано понятное состояние «ничего не найдено»; интерфейс остаётся работоспособным.",
    ),
    "reset_filters": (
        "Очистка фильтров",
        "Выбрать несколько фильтров и очистить их кнопкой сброса, если она есть; иначе снять выбор вручную.",
        "Значения фильтров очищены, исходная выдача восстановлена, направление из URL не теряется без явного действия.",
    ),
    "url_state": (
        "Состояние фильтров в URL",
        "Открыть страницу с параметром categories=programming, изменить фильтр и обновить страницу.",
        "Ссылка открывает каталог программирования; выбранные параметры сохраняются или восстанавливаются согласно поведению страницы.",
    ),
    "responsive": (
        "Адаптивность страницы",
        "Проверить страницу на ширине смартфона, планшета и десктопа; прокрутить фильтры и карточки.",
        "Содержание и элементы управления доступны, нет наложений и горизонтальной прокрутки страницы.",
    ),
    "accessibility": (
        "Клавиатурная доступность",
        "Перейти по фильтрам, поиску и карточкам клавишей Tab; активировать элементы клавиатурой.",
        "Фокус виден, интерактивные элементы доступны с клавиатуры и имеют понятные названия.",
    ),
    "general": (
        "Проверка требования",
        "Открыть страницу и проверить поведение, описанное в требовании.",
        "Фактическое поведение соответствует переданному требованию; ошибок интерфейса нет.",
    ),
}


class TestLLM:
    """Учебная модель: биграммное предсказание и классификация требований."""

    def __init__(self) -> None:
        self.ngram_counts: defaultdict[str, Counter[str]] = defaultdict(Counter)
        self.train_data: list[str] = []
        self.class_word_counts: defaultdict[str, Counter[str]] = defaultdict(Counter)
        self.class_document_counts: Counter[str] = Counter()
        self.vocabulary: set[str] = set()
        self.training_example_count = 0

    def train(
        self,
        data: list[str],
        labeled_examples: Optional[list[tuple[str, str]]] = None,
    ) -> None:
        """Обучает биграммы и на размеченных примерах — классификатор требований."""
        self.ngram_counts.clear()
        self.class_word_counts.clear()
        self.class_document_counts.clear()
        self.vocabulary.clear()
        self.train_data = list(data)

        for sentence in data:
            words = self._tokens(sentence)
            for current_word, next_word in zip(words, words[1:]):
                self.ngram_counts[current_word][next_word] += 1

        examples = labeled_examples or []
        self.training_example_count = len(examples)
        for text, label in examples:
            words = self._tokens(text)
            if not words:
                continue
            self.class_document_counts[label] += 1
            self.class_word_counts[label].update(words)
            self.vocabulary.update(words)

    def predict_next_word(self, start_word: str) -> str:
        """Сохраняет предсказание биграммной модели из предыдущего задания."""
        if start_word not in self.ngram_counts:
            return "Слово не найдено в обучающей выборке."
        return max(self.ngram_counts[start_word], key=self.ngram_counts[start_word].get)

    def classify_requirement(self, requirement: str) -> str:
        """Определяет тип проверки по вероятностям, выученным на примерах."""
        words = [word for word in self._tokens(requirement) if word in self.vocabulary]
        if not words or not self.class_document_counts:
            return "general"

        total_documents = sum(self.class_document_counts.values())
        vocabulary_size = len(self.vocabulary)
        scores: dict[str, float] = {}
        for label, document_count in self.class_document_counts.items():
            word_counts = self.class_word_counts[label]
            total_words = sum(word_counts.values())
            score = math.log(document_count / total_documents)
            for word in words:
                score += math.log((word_counts[word] + 1) / (total_words + vocabulary_size))
            scores[label] = score
        return max(scores, key=scores.get)

    def generate_checklist(self, requirements: str, page_url: str) -> str:
        """Создаёт Markdown-чек-лист из требований, переданных по одному на строку."""
        clean_requirements = [
            line.strip().lstrip("-* ").strip()
            for line in requirements.splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        if not clean_requirements:
            raise ValueError("Файл требований пуст: добавьте каждое требование отдельной строкой.")

        lines = [
            "# Чек-лист проверки каталога курсов OTUS",
            "",
            f"**Страница:** {page_url}",
            "",
            "Список сформирован моделью на основе переданных требований. "
            "Даты, состав курсов и наличие элементов управления могут меняться.",
            "",
        ]
        for number, requirement in enumerate(clean_requirements, start=1):
            category = self.classify_requirement(requirement)
            title, steps, expected = SCENARIOS[category]
            lines.extend(
                [
                    f"## [ ] TC-{number:02d}. {title}",
                    "",
                    f"**Требование:** {requirement}",
                    "",
                    f"**Шаги:** {steps}",
                    "",
                    f"**Ожидаемый результат:** {expected}",
                    "",
                ]
            )
        return "\n".join(lines)

    @staticmethod
    def _tokens(text: str) -> list[str]:
        return [token.lower() for token in TOKENS.findall(text)]


def main() -> None:
    repo_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Генератор чек-листа для страницы каталога курсов.")
    parser.add_argument(
        "--url",
        default="https://otus.ru/catalog/courses?categories=programming",
        help="URL страницы для проверки",
    )
    parser.add_argument(
        "--requirements",
        type=Path,
        default=repo_dir / "requirements_otus.txt",
        help="Путь к текстовому файлу требований (по одному на строку)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=repo_dir / "checklist_otus.md",
        help="Путь для сохранения Markdown-чек-листа",
    )
    args = parser.parse_args()

    requirements = args.requirements.read_text(encoding="utf-8")
    model = TestLLM()
    model.train(CAT_EXAMPLES, TRAINING_EXAMPLES)
    checklist = model.generate_checklist(requirements, args.url)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(checklist, encoding="utf-8")
    print(f"Модель обучена на {model.training_example_count} размеченных примерах.")
    print(f"Чек-лист сохранён: {args.output}")
    print(f"Сформировано проверок: {checklist.count('## [ ] TC-')}")


if __name__ == "__main__":
    main()
