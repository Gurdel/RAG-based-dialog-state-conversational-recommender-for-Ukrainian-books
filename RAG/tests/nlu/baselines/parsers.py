"""Rule, fuzzy n-gram, and combined parsers extracted from the baseline notebook.

The notebook used a legacy flat output schema.  These implementations retain
its parsing strategies, then adapt their output to the current NLU frame:
database entities become structured constraints, book references become
``books``, and mood/theme keywords become ``semantic_query.text``.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Iterable

from rapidfuzz import fuzz, process


LANGUAGES = [
    "Італійська", "Англійська", "Арабська", "Білоруська",
    "Давньогрецька", "Для слабозорих", "Кримськотатарська",
    "Латинська", "Німецька", "Польська", "Сербська", "Словацька",
    "Старослов'янська", "Українська", "Французька",
    "Церковнослов'янська", "Шрифт Брайля",
]
TYPES = ["Аудіо", "Електронна", "Паперова"]
THEMES = ["кохання", "війна", "самотність", "дружба", "дорослішання", "пригоди", "містика"]
MOODS = ["веселий", "сумний", "атмосферний", "напружений", "мотиваційний"]

LANGUAGE_ALIASES = {
    "англійською": "Англійська", "англійська": "Англійська", "англомовна": "Англійська",
    "українською": "Українська", "українська": "Українська", "україномовна": "Українська",
    "французькою": "Французька", "французька": "Французька",
    "німецькою": "Німецька", "німецька": "Німецька",
    "польською": "Польська", "польська": "Польська",
    "італійською": "Італійська", "італійська": "Італійська",
    "арабською": "Арабська", "арабська": "Арабська",
    **{value.lower(): value for value in LANGUAGES},
}
TYPE_ALIASES = {
    "паперова": "Паперова", "паперову": "Паперова", "друкована": "Паперова",
    "друковану": "Паперова", "фізична": "Паперова",
    "електронна": "Електронна", "електронну": "Електронна",
    "ebook": "Електронна", "e-book": "Електронна",
    "аудіокнига": "Аудіо", "аудіокнигу": "Аудіо", "аудіо": "Аудіо",
}
PERIOD_ALIASES = {
    "сучасна література": "Сучасна література",
    "сучасну літературу": "Сучасна література",
    "сучасні автори": "Сучасна література",
    "новинки": "Сучасна література",
    "20 століття": "Література XX ст.", "xx століття": "Література XX ст.",
    "двадцятого століття": "Література XX ст.",
    "19 століття": "Література XIX - поч. XX ст. (до 1918 р)",
    "xix століття": "Література XIX - поч. XX ст. (до 1918 р)",
    "дев'ятнадцятого століття": "Література XIX - поч. XX ст. (до 1918 р)",
    "17 століття": "Література XVII - XVIII ст.",
    "18 століття": "Література XVII - XVIII ст.",
    "середньовічна": "Середньовічна література. Відродження",
    "середньовіччя": "Середньовічна література. Відродження",
    "відродження": "Середньовічна література. Відродження",
}
MOOD_ALIASES = {
    "сумна": "сумний", "сумне": "сумний", "сумний": "сумний",
    "весела": "веселий", "веселе": "веселий", "веселий": "веселий",
    "мотиваційна": "мотиваційний", "мотиваційне": "мотиваційний",
    "атмосферна": "атмосферний", "атмосферне": "атмосферний",
    "романтична": "романтичний", "романтичне": "романтичний",
    "легка": "легкий", "легке": "легкий", "похмура": "похмурий",
    "похмуре": "похмурий", "напружена": "напружений",
    "напружене": "напружений", "іронічна": "іронічний",
    "іронічне": "іронічний",
}
THEME_ALIASES = {
    "війна": "війна", "війну": "війна", "кохання": "кохання",
    "любов": "кохання", "дружба": "дружба", "дружбу": "дружба",
    "дорослішання": "дорослішання", "пригоди": "пригоди",
    "пригодницька": "пригоди", "містика": "містика", "містику": "містика",
    "магія": "магія", "магію": "магія", "космос": "космос",
    "психологія": "психологія", "психологію": "психологія",
}
CATEGORY_KEYWORDS = {
    "детектив": "Детективи", "детективи": "Детективи",
    "фентезі": "Фентезі", "fantasy": "Фентезі", "трилер": "Трилери",
    "трилери": "Трилери", "роман": "Романи", "романи": "Романи",
    "поезія": "Поезія", "есеїстика": "Есеїстика",
    "біографія": "Біографії", "біографії": "Біографії",
    "історична проза": "Історична проза",
    "наукова фантастика": "Наукова фантастика", "фантастика": "Наукова фантастика",
    "дитяча література": "Дитяча література",
}
BOOK_TRIGGERS = ["схоже на", "подібне до", "як книга", "як книжка", "аналог книги", "на кшталт", "у стилі", "в стилі"]
AUTHOR_TRIGGERS = ["як у", "як у автора", "схоже на автора", "подібне до автора", "у стилі автора", "в стилі автора"]
STOPWORDS = {
    "а", "або", "без", "би", "б", "в", "від", "для", "до", "з", "за",
    "і", "із", "й", "на", "не", "по", "про", "та", "у", "чи", "що",
    "книга", "книги", "книгу", "книжка", "книжки", "порадь", "порадьте",
    "порекомендуй", "порекомендуйте", "автор", "автора", "серія", "серії",
    "видавництво", "видавництва",
}


@dataclass
class LegacyFrame:
    intent: str = "unknown"
    similar_to_books: list[str] = field(default_factory=list)
    similar_to_authors: list[str] = field(default_factory=list)
    authors: list[str] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)
    series: list[str] = field(default_factory=list)
    publishers: list[str] = field(default_factory=list)
    languages: list[str] = field(default_factory=list)
    periods: list[str] = field(default_factory=list)
    types: list[str] = field(default_factory=list)
    year_from: int | None = None
    year_to: int | None = None
    pages_min: int | None = None
    pages_max: int | None = None
    moods: list[str] = field(default_factory=list)
    themes: list[str] = field(default_factory=list)


def normalize(text: str) -> str:
    text = text.lower().replace("’", "'").replace("`", "'").replace("ʼ", "'")
    text = re.sub(r"[«»\"“”(){}\[\],.!?;:]", " ", text)
    text = re.sub(r"[-_/]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def unique(values: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(value for value in values if value))


def contains_phrase(text: str, phrase: str) -> bool:
    phrase = normalize(phrase)
    return bool(phrase and re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", normalize(text)))


def generate_ngrams(text: str, maximum: int = 6) -> list[str]:
    words = [word for word in normalize(text).split() if word not in STOPWORDS]
    return [" ".join(words[index:index + size]) for size in range(1, maximum + 1) for index in range(len(words) - size + 1)]


def detect_rule_intent(text: str, extended_recommend: bool = False) -> str:
    lower = normalize(text)
    if any(value in lower for value in ["привіт", "добрий день", "доброго дня"]):
        return "greeting"
    # The early rule and fuzzy notebook cells checked positive feedback first.
    if any(value in lower for value in ["сподобалась", "подобається", "улюблена книга"]):
        return "feedback_like"
    if any(value in lower for value in ["не сподобалась", "не подобається"]):
        return "feedback_dislike"
    if any(value in lower for value in ["схоже на книгу", "як книга", "аналог книги"]):
        return "similar_book"
    recommend = ["порадь", "порекомендуй", "що почитати", "шукаю книгу"]
    if extended_recommend:
        recommend.extend(["порадьте", "рекомендуй"])
    if any(value in lower for value in recommend):
        return "recommend_book"
    if any(value in lower for value in ["інформація про книгу", "розкажи про книгу", "деталі книги", "опиши книгу", "про що книга"]):
        return "book_query"
    if any(value in lower for value in ["інформація про автора", "хто написав", "розкажи про автора", "автор книги"]):
        return "author_query"
    if any(value in lower for value in ["так", "ні", "звісно", "правильно", "неправильно", "мається на увазі"]):
        return "clarification_answer"
    return "unknown"


def detect_combined_intent(text: str) -> str:
    lower = normalize(text)
    if any(value in lower for value in ["привіт", "добрий день", "доброго дня"]):
        return "greeting"
    if any(value in lower for value in ["не сподобалась", "не подобається"]):
        return "feedback_dislike"
    if any(value in lower for value in ["сподобалась", "подобається", "улюблена книга"]):
        return "feedback_like"
    if any(value in lower for value in ["порадь", "порадьте", "порекомендуй", "порекомендуйте", "що почитати", "шукаю книгу", "шукаю книжку", "рекомендуй"]):
        return "recommend_book"
    if any(value in lower for value in BOOK_TRIGGERS):
        return "similar_book"
    if any(value in lower for value in ["інформація про книгу", "розкажи про книгу", "деталі книги", "опиши книгу", "про що книга"]):
        return "book_query"
    if any(value in lower for value in ["інформація про автора", "хто написав", "розкажи про автора", "автор книги"]):
        return "author_query"
    if any(value in lower for value in ["так", "ні", "звісно", "правильно", "неправильно", "мається на увазі"]):
        return "clarification_answer"
    return "unknown"


def extract_rule_years_pages(text: str, frame: LegacyFrame) -> None:
    lower = normalize(text)
    match = re.search(r"з\s*(\d{4})\s*по\s*(\d{4})", lower)
    if match:
        frame.year_from, frame.year_to = int(match.group(1)), int(match.group(2))
    match = re.search(r"від\s*(\d+)\s*стор", lower)
    if match:
        frame.pages_min = int(match.group(1))
    match = re.search(r"до\s*(\d+)\s*стор", lower)
    if match:
        frame.pages_max = int(match.group(1))


def extract_fuzzy_years_pages(text: str, frame: LegacyFrame) -> None:
    lower = normalize(text)
    match = re.search(r"з\s*(\d{4})\s*по\s*(\d{4})", lower)
    if match:
        frame.year_from, frame.year_to = int(match.group(1)), int(match.group(2))
    else:
        years = [int(value) for value in re.findall(r"\b(1[0-9]{3}|20[0-9]{2}|2100)\b", text)]
        if years:
            frame.year_from, frame.year_to = min(years), max(years)
    match = re.search(r"(?:до|не більше)\s*(\d+)\s*(?:сторінок|сторінки|стор)", lower)
    if match:
        frame.pages_max = int(match.group(1))
    match = re.search(r"(?:сторінок|сторінки|стор)\s*до\s*(\d+)", lower)
    if match:
        frame.pages_max = int(match.group(1))
    match = re.search(r"(?:від|не менше)\s*(\d+)\s*(?:сторінок|сторінки|стор)", lower)
    if match:
        frame.pages_min = int(match.group(1))


def extract_years_pages(text: str, frame: LegacyFrame) -> None:
    lower = normalize(text)
    for pattern in [r"з\s*(\d{4})\s*(?:по|до|-)\s*(\d{4})", r"від\s*(\d{4})\s*(?:по|до|-)\s*(\d{4})", r"між\s*(\d{4})\s*(?:і|та|-)\s*(\d{4})"]:
        match = re.search(pattern, lower)
        if match:
            frame.year_from, frame.year_to = sorted([int(match.group(1)), int(match.group(2))])
            break
    else:
        after = re.search(r"(?:після|від|з)\s*(\d{4})", lower)
        before = re.search(r"(?:до|перед|не\s+пізніше)\s*(\d{4})", lower)
        if after:
            frame.year_from = int(after.group(1))
        if before:
            frame.year_to = int(before.group(1))
        if not after and not before:
            years = [int(value) for value in re.findall(r"\b(1[0-9]{3}|20[0-9]{2}|2100)\b", lower)]
            if years:
                frame.year_from, frame.year_to = min(years), max(years)

    page_word = r"(?:сторінок|сторінки|сторінку|стор|с)"
    match = re.search(rf"(?:до|не більше|максимум)\s*(\d+)\s*{page_word}", lower)
    if match:
        frame.pages_max = int(match.group(1))
    match = re.search(rf"(?:від|не менше|мінімум)\s*(\d+)\s*{page_word}", lower)
    if match:
        frame.pages_min = int(match.group(1))
    match = re.search(rf"(\d+)\s*[-–]\s*(\d+)\s*{page_word}", lower)
    if match:
        frame.pages_min, frame.pages_max = sorted([int(match.group(1)), int(match.group(2))])


def current_frame(legacy: LegacyFrame, utterance: str) -> dict:
    semantic_terms = unique([*legacy.moods, *legacy.themes])
    return {
        "intent": legacy.intent,
        "structured_constraints": {
            "authors": unique(legacy.authors), "categories": unique(legacy.categories),
            "series": unique(legacy.series), "publishers": unique(legacy.publishers),
            "languages": unique(legacy.languages), "periods": unique(legacy.periods),
            "types": unique(legacy.types), "year_from": legacy.year_from,
            "year_to": legacy.year_to, "pages_min": legacy.pages_min,
            "pages_max": legacy.pages_max,
        },
        "semantic_query": {"text": " ".join(semantic_terms) or None},
        "books": unique(legacy.similar_to_books),
        "requested_count": None,
        "unresolved_entities": {
            "authors": [], "books": [], "categories": [], "series": [],
            "publishers": [], "languages": [], "periods": [], "types": [],
        },
        "raw_utterance": utterance,
    }


class Metadata:
    def __init__(self, db_path: Path):
        connection = sqlite3.connect(db_path)
        try:
            self.values = {
                table: [row[0] for row in connection.execute(f"SELECT DISTINCT name FROM {table} ORDER BY name")]
                for table in ["books", "authors", "categories", "series", "publishers", "periods"]
            }
        finally:
            connection.close()


class RuleBasedParser:
    """The notebook's dictionary/regex baseline."""

    name = "rule_based"

    def __init__(self, metadata: Metadata):
        self.metadata = metadata

    def parse(self, text: str) -> dict:
        lower = normalize(text)
        frame = LegacyFrame(intent=detect_rule_intent(text))
        frame.languages = unique(value for alias, value in LANGUAGE_ALIASES.items() if contains_phrase(lower, alias))
        frame.types = unique(value for alias, value in TYPE_ALIASES.items() if contains_phrase(lower, alias))
        frame.periods = unique(value for alias, value in PERIOD_ALIASES.items() if contains_phrase(lower, alias))
        frame.moods = unique(value for alias, value in MOOD_ALIASES.items() if contains_phrase(lower, alias))
        frame.themes = unique(value for alias, value in THEME_ALIASES.items() if contains_phrase(lower, alias))
        frame.categories = unique(value for alias, value in CATEGORY_KEYWORDS.items() if contains_phrase(lower, alias))
        frame.authors = unique(re.findall(r"([А-ЯІЇЄҐ][а-яіїєґ'-]+\s+[А-ЯІЇЄҐ][а-яіїєґ'-]+)", text))
        for pattern in [r"схож\w*\s+на\s+книг\w*\s+[«\"]([^»\"]+)[»\"]", r"як\s+[«\"]([^»\"]+)[»\"]", r"на\s+кшталт\s+[«\"]([^»\"]+)[»\"]"]:
            frame.similar_to_books.extend(re.findall(pattern, text, flags=re.I))
        frame.series = re.findall(r"сері[яї]\s*[«\"]([^»\"]+)[»\"]", text, flags=re.I)
        frame.publishers = re.findall(r"видавництв\w*\s*[«\"]([^»\"]+)[»\"]", text, flags=re.I)
        extract_rule_years_pages(text, frame)
        return current_frame(frame, text)


class FuzzyNgramParser:
    """The notebook's fuzzy token-set and word n-gram baseline."""

    name = "fuzzy_ngram"
    thresholds = {"authors": 95, "books": 95, "categories": 95, "series": 95, "publishers": 80, "other": 90}

    def __init__(self, metadata: Metadata):
        self.metadata = metadata

    @staticmethod
    def _whole(text: str, choices: list[str], threshold: int, limit: int = 10) -> list[str]:
        return [match[0] for match in process.extract(text, choices, scorer=fuzz.token_set_ratio, score_cutoff=threshold, limit=limit)]

    @staticmethod
    def _ngram(text: str, choices: list[str], threshold: int) -> list[str]:
        normalized = {normalize(choice): choice for choice in choices}
        exact = [original for key, original in normalized.items() if contains_phrase(text, key)]
        if exact:
            return exact
        scores: dict[str, float] = {}
        for chunk in generate_ngrams(text):
            match = process.extractOne(chunk, normalized.keys(), scorer=fuzz.token_set_ratio, score_cutoff=threshold)
            if match:
                scores[match[0]] = max(scores.get(match[0], 0), match[1])
        return [normalized[value] for value, _ in sorted(scores.items(), key=lambda item: item[1], reverse=True)]

    def parse(self, text: str) -> dict:
        values = self.metadata.values
        lower = normalize(text)
        frame = LegacyFrame(intent=detect_rule_intent(text, extended_recommend=True))
        frame.authors = self._whole(text, values["authors"], self.thresholds["authors"])
        frame.categories = self._whole(text, values["categories"], self.thresholds["categories"])
        frame.series = self._ngram(text, values["series"], self.thresholds["series"])
        frame.publishers = self._ngram(text, values["publishers"], self.thresholds["publishers"])
        if any(trigger in lower for trigger in BOOK_TRIGGERS):
            frame.similar_to_books = self._whole(text, values["books"], self.thresholds["books"])
        frame.periods = self._whole(text, values["periods"], self.thresholds["other"])
        frame.types = self._whole(text, TYPES, self.thresholds["other"])
        frame.languages = self._whole(text, LANGUAGES, self.thresholds["other"])
        frame.moods = self._whole(text, MOODS, self.thresholds["other"])
        frame.themes = self._whole(text, THEMES, self.thresholds["other"])
        extract_fuzzy_years_pages(text, frame)
        return current_frame(frame, text)


def token_set_ratio(left: str, right: str) -> float:
    left_tokens, right_tokens = set(normalize(left).split()), set(normalize(right).split())
    if not left_tokens or not right_tokens:
        return 0.0
    if normalize(left) == normalize(right):
        return 100.0
    string_score = max(
        SequenceMatcher(None, normalize(left), normalize(right)).ratio(),
        SequenceMatcher(None, " ".join(sorted(left_tokens)), " ".join(sorted(right_tokens))).ratio(),
    ) * 100
    overlap = len(left_tokens & right_tokens) / len(left_tokens | right_tokens) * 100
    return string_score * 0.75 + overlap * 0.25


class CombinedParser:
    """Notebook baseline combining aliases, regex, exact DB, and fuzzy n-grams."""

    name = "combined"

    def __init__(self, metadata: Metadata):
        self.metadata = metadata
        self.normalized = {
            key: {normalize(value): value for value in values}
            for key, values in metadata.values.items()
        }
        self.index = {key: self._token_index(values) for key, values in metadata.values.items()}
        self.prefix_index = {
            key: self._build_prefix_index(index)
            for key, index in self.index.items()
        }
        self.short_token_index = {
            key: {
                token: values
                for token, values in index.items()
                if len(token) < 5
            }
            for key, index in self.index.items()
        }

    @staticmethod
    def _token_index(values: list[str]) -> dict[str, list[str]]:
        result: dict[str, list[str]] = {}
        for value in values:
            for token in normalize(value).split():
                if len(token) > 2 and token not in STOPWORDS:
                    result.setdefault(token, []).append(value)
        return result

    @staticmethod
    def _build_prefix_index(index: dict[str, list[str]]) -> dict[str, list[str]]:
        prefixes: dict[str, list[str]] = {}
        for token, values in index.items():
            if len(token) >= 5:
                prefixes.setdefault(token[:5], []).extend(values[:50])
        return prefixes

    def _choices(self, key: str, chunk: str, limit: int = 500) -> list[str]:
        ranked: dict[str, int] = {}
        index = self.index[key]
        for token in [token for token in normalize(chunk).split() if len(token) > 2 and token not in STOPWORDS]:
            for value in index.get(token, []):
                ranked[value] = ranked.get(value, 0) + 3
            if len(token) >= 5:
                for value in self.prefix_index[key].get(token[:5], []):
                    ranked[value] = ranked.get(value, 0) + 1
                for indexed_token, values in self.short_token_index[key].items():
                    if token.startswith(indexed_token):
                        for value in values[:50]:
                            ranked[value] = ranked.get(value, 0) + 1
        return [value for value, _ in sorted(ranked.items(), key=lambda item: item[1], reverse=True)[:limit]]

    def _db_entities(self, text: str, key: str, threshold: float) -> list[str]:
        exact = [value for normalized, value in self.normalized[key].items() if contains_phrase(text, normalized)]
        scores = {value: 100.0 for value in exact}
        for chunk in generate_ngrams(text):
            if len(chunk) < 3:
                continue
            candidates = self._choices(key, chunk)
            if not candidates:
                continue
            value, score = max(((value, token_set_ratio(chunk, value)) for value in candidates), key=lambda item: item[1])
            if score >= threshold:
                scores[value] = max(scores.get(value, 0), score)
        return [value for value, _ in sorted(scores.items(), key=lambda item: item[1], reverse=True)[:10]]

    def parse(self, text: str) -> dict:
        lower = normalize(text)
        frame = LegacyFrame(intent=detect_combined_intent(text))
        frame.languages = unique(value for alias, value in LANGUAGE_ALIASES.items() if contains_phrase(lower, alias))
        frame.types = unique(value for alias, value in TYPE_ALIASES.items() if contains_phrase(lower, alias))
        frame.periods = unique(value for alias, value in PERIOD_ALIASES.items() if contains_phrase(lower, alias))
        frame.moods = unique(value for alias, value in MOOD_ALIASES.items() if contains_phrase(lower, alias))
        frame.themes = unique(value for alias, value in THEME_ALIASES.items() if contains_phrase(lower, alias))
        frame.authors = self._db_entities(text, "authors", 88)
        frame.categories = self._db_entities(text, "categories", 86)
        frame.series = self._db_entities(text, "series", 82)
        frame.publishers = self._db_entities(text, "publishers", 78)
        if any(trigger in lower for trigger in BOOK_TRIGGERS):
            frame.similar_to_books = self._db_entities(text, "books", 82)
        extract_years_pages(text, frame)
        return current_frame(frame, text)
