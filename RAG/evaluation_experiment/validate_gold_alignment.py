import argparse
import ast
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from rapidfuzz import fuzz

from RAG.evaluation_experiment.common import SCENARIOS_PATH, load_scenarios
from RAG.nlu.retrieval.fuzzy_matcher import FuzzyMatcher


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_NLU_GOLD = (
    REPOSITORY_ROOT
    / "RAG"
    / "tests"
    / "nlu"
    / "gold"
    / "nlu_test_input.txt"
)
DEFAULT_REPORT = (
    Path(__file__).resolve().parent
    / "results"
    / "gold_alignment_report.txt"
)

CONTEXT_MARKERS = {
    "автор",
    "автора",
    "авторка",
    "він",
    "вона",
    "його",
    "її",
    "нього",
    "неї",
    "цей",
    "ця",
    "цю",
    "книга",
    "книгу",
    "перша",
    "друга",
    "подобається",
    "сподобалася",
    "сподобалося",
    "схожі",
}

TEXT_FIELDS = (
    "authors",
    "categories",
    "series",
    "publishers",
    "languages",
    "periods",
    "types",
    "books",
)
GENERIC_TOKENS = {
    "або",
    "автор",
    "автори",
    "автора",
    "в",
    "від",
    "видавництво",
    "видавництва",
    "для",
    "до",
    "з",
    "зі",
    "із",
    "і",
    "й",
    "книга",
    "книги",
    "книгу",
    "книжка",
    "книжки",
    "література",
    "літератури",
    "на",
    "по",
    "про",
    "року",
    "років",
    "серія",
    "серії",
    "ст",
    "століття",
    "та",
    "то",
    "формат",
    "версія",
    "версії",
    "чи",
    "що",
    "у",
}
KNOWN_AUTHOR_ALIASES = {
    "Alina Ross": ("аліна росс",),
    "Дмитро Тась": ("тасюк", "тасюка"),
}
KNOWN_VALUE_ALIASES = {
    "Книги про книги": ("про книги",),
    "На захисті України: книги про армію та військовиків": (
        "про армію",
    ),
    "KyivBookFest 2024. Хіти продажів": (
        "київському книжковому фестивалі 2024",
    ),
    "Окремі проблеми і категорії філософії": ("філософії",),
    "Там, де можливо все: фантастика та фентезі": (
        "фантастику",
        "фантастика",
    ),
    "Поезія окремих поетів": ("книги поезії",),
    "Книги про гори": ("і гір", "про гори"),
    "Книжкові комплекти до 1000₴": ("до 1000",),
    "Номінація Книга року": ("книги року",),
    "Не чекайте паперові версії – читайте електронні!": (
        "електронні версії",
    ),
    "Coming of age: романи про дорослішання": (
        "про дорослішання",
    ),
    "Новорічні хіти для дітей": ("різдво для дітей",),
    "Поезія – то подорож у світ емоцій": (
        "поетичне що показує емоції",
    ),
    "Література": ("літератури",),
    "Книги о воспитании": ("книги про виховання",),
    "Видавництво": ("від видавництва",),
    "Narracje": ("наррації",),
    "Видавництво Р.В.В.": ("видавництва р в в",),
    "Steppe Lighthouse": ("степова ліхтарня",),
    "William Collins": ("вільям коллінз",),
    "Военные дневники": ("військові щоденники",),
    "Harvard Library of Ukrainian Literature": (
        "гарвардської бібліотеки української літератури",
    ),
    "Яра": ("яру",),
    "Lime": ("лайм",),
    "The Girl with the Teddy Bear": (
        "книга дівчини з ведмедиком",
    ),
    "Яса": ("яси",),
    "Selected works of Nikolai Gogol": (
        "вибраними творами гоголя",
        "вибрані твори гоголя",
    ),
    "VIS-A-VIS": ("ви са ві",),
    "Боже[Я]вільна": ("божеявільна",),
    "ArtHuss": ("артхаус",),
    "Magistra vitae": ("магістра вітей",),
    "Stone Publishing": ("стоун паблішинг",),
    "Биті є": ("битих є",),
    "Yaka ШКОЛА": ("шкіл яка",),
    "Рута": ("рутой",),
}
NUMBER_WORDS = {
    0: ("нуль", "нульову", "жодної"),
    1: ("один", "одна", "одну", "одне"),
    2: ("два", "дві"),
    3: ("три",),
    4: ("чотири",),
    5: ("п'ять", "п’ять"),
}
ROMAN_NUMERALS = {
    "xvii": "17",
    "xviii": "18",
    "xix": "19",
    "xx": "20",
    "xxi": "21",
}
CONCEPT_ALIASES = (
    {"кохання", "любов", "любовний", "романтичний"},
    {"пригоди", "пригодницький"},
    {"виховання", "воспитание"},
    {"аудіо", "аудіокнига"},
    {"електронний", "електронна"},
    {"паперовий", "паперова"},
)
CYRILLIC_TO_LATIN = str.maketrans(
    {
        "а": "a", "б": "b", "в": "v", "г": "h", "ґ": "g",
        "д": "d", "е": "e", "є": "ie", "ж": "zh", "з": "z",
        "и": "y", "і": "i", "ї": "i", "й": "i", "к": "k",
        "л": "l", "м": "m", "н": "n", "о": "o", "п": "p",
        "р": "r", "с": "s", "т": "t", "у": "u", "ф": "f",
        "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "shch",
        "ь": "", "ю": "iu", "я": "ia",
    }
)
LANGUAGE_CATEGORY_MARKERS = {
    "Англійська": ("англійською", "на англійській"),
    "Польська": ("польською", "польської мовою"),
    "Німецька": ("німецькою", "на німецькій"),
    "Французька": ("французькою", "на французькій"),
    "Італійська": ("італійською", "на італійській"),
}


def value_tokens(value: str) -> list[str]:
    return [
        token
        for token in FuzzyMatcher.normalize(value).split()
        if len(token) >= 2
        and token not in GENERIC_TOKENS
    ]


def normalized_token(token: str) -> str:
    normalized = FuzzyMatcher.normalize(token)
    return ROMAN_NUMERALS.get(normalized, normalized)


def token_matches(expected: str, actual: str) -> bool:
    expected = normalized_token(expected)
    actual = normalized_token(actual)
    if expected == actual:
        return True
    if expected.isdigit() or actual.isdigit():
        return False
    expected_stem = FuzzyMatcher._stem_token(expected)
    actual_stem = FuzzyMatcher._stem_token(actual)
    if fuzz.ratio(expected_stem, actual_stem) >= 72:
        return True
    common_prefix = 0
    for left, right in zip(expected_stem, actual_stem):
        if left != right:
            break
        common_prefix += 1
    if common_prefix >= min(4, len(expected_stem), len(actual_stem)):
        return True
    expected_latin = expected_stem.translate(CYRILLIC_TO_LATIN)
    actual_latin = actual_stem.translate(CYRILLIC_TO_LATIN)
    if fuzz.ratio(expected_latin, actual_latin) >= 78:
        return True
    return any(
        expected in aliases and actual in aliases
        for aliases in CONCEPT_ALIASES
    )


def entity_token_matches(expected: str, actual: str) -> bool:
    """Match a named-entity token without broad semantic fuzziness."""
    expected = normalized_token(expected)
    actual = normalized_token(actual)
    if expected == actual:
        return True
    if expected.isdigit() or actual.isdigit():
        return False
    expected_stem = FuzzyMatcher._stem_token(expected)
    actual_stem = FuzzyMatcher._stem_token(actual)
    if expected_stem == actual_stem:
        return True
    if min(len(expected_stem), len(actual_stem)) >= 4 and (
        expected_stem.startswith(actual_stem)
        or actual_stem.startswith(expected_stem)
    ):
        return True
    if min(len(expected_stem), len(actual_stem)) >= 5:
        common_prefix = 0
        for left, right in zip(expected_stem, actual_stem):
            if left != right:
                break
            common_prefix += 1
        if common_prefix >= 4:
            return True
    expected_latin = expected_stem.translate(CYRILLIC_TO_LATIN)
    actual_latin = actual_stem.translate(CYRILLIC_TO_LATIN)
    return (
        fuzz.ratio(expected_stem, actual_stem) >= 86
        or fuzz.ratio(expected_latin, actual_latin) >= 86
    )


def concept_coverage(value: str, utterance: str) -> tuple[int, int]:
    expected_tokens = value_tokens(value)
    utterance_tokens = value_tokens(utterance)
    matched = sum(
        any(token_matches(expected, actual) for actual in utterance_tokens)
        for expected in expected_tokens
    )
    return matched, len(expected_tokens)


def known_alias_present(value: str, utterance: str) -> bool:
    normalized_utterance = FuzzyMatcher.normalize(utterance)
    return any(
        FuzzyMatcher.normalize(alias) in normalized_utterance
        for alias in KNOWN_VALUE_ALIASES.get(value, ())
    )


def period_is_supported(value: str, utterance: str) -> bool:
    expected_tokens = {
        normalized_token(token)
        for token in FuzzyMatcher.normalize(value).split()
    }
    utterance_tokens = {
        normalized_token(token)
        for token in FuzzyMatcher.normalize(utterance).split()
    }
    if (
        expected_tokens.intersection({"17", "18", "19", "20", "21"})
        & utterance_tokens
    ):
        return True
    normalized_utterance = FuzzyMatcher.normalize(utterance)
    if (
        "до 1918" in normalized_utterance
        and "до 1918" in FuzzyMatcher.normalize(value)
        and any(
            marker in normalized_utterance
            for marker in ("літератури", "літературу", "періоду", "класики")
        )
    ):
        return True
    if "сучасн" in FuzzyMatcher._stem_token(normalized_utterance):
        if "сучасн" in FuzzyMatcher._stem_token(
            FuzzyMatcher.normalize(value)
        ):
            return True
    if (
        any(marker in normalized_utterance for marker in ("середньовіч", "відроджен"))
        and any(marker in FuzzyMatcher.normalize(value) for marker in ("середньовіч", "відроджен"))
    ):
        return True
    matched, total = concept_coverage(value, utterance)
    return bool(total) and matched >= 1 and matched / total >= 0.5


def lexically_present(value: str, utterance: str) -> bool:
    normalized_utterance = FuzzyMatcher.normalize(utterance)
    normalized_value = FuzzyMatcher.normalize(value)
    if normalized_value and normalized_value in normalized_utterance:
        return True
    if any(
        alias in normalized_utterance
        for alias in KNOWN_AUTHOR_ALIASES.get(value, ())
    ):
        return True
    expected_tokens = value_tokens(value)
    utterance_tokens = value_tokens(utterance)
    for expected_token in expected_tokens:
        expected_stem = FuzzyMatcher._stem_token(expected_token)
        expected_latin = expected_stem.translate(CYRILLIC_TO_LATIN)
        for utterance_token in utterance_tokens:
            utterance_stem = FuzzyMatcher._stem_token(utterance_token)
            utterance_latin = utterance_stem.translate(CYRILLIC_TO_LATIN)
            if entity_token_matches(expected_stem, utterance_stem):
                return True
            if (
                len(expected_stem) >= 4
                and len(utterance_stem) >= 4
                and (
                    expected_stem.startswith(utterance_stem)
                    or utterance_stem.startswith(expected_stem)
                )
            ):
                return True
            if fuzz.ratio(expected_latin, utterance_latin) >= 82:
                return True
    return False


def number_is_present(value: int | None, utterance: str) -> bool:
    if value is None:
        return True
    numbers = {
        int(match)
        for match in re.findall(r"(?<!\w)\d{1,4}(?!\w)", utterance)
    }
    normalized_utterance = FuzzyMatcher.normalize(utterance)
    return value in numbers or any(
        word in normalized_utterance.split()
        for word in NUMBER_WORDS.get(value, ())
    ) or (
        value >= 1900
        and value % 100 in numbers
    )


def expected_fields(frame: dict[str, Any]) -> list[tuple[str, Any]]:
    values: list[tuple[str, Any]] = []
    for field in TEXT_FIELDS:
        values.extend(
            (field, value)
            for value in frame_values(frame, field)
        )
    unresolved = frame.get("unresolved_entities", {})
    for field, field_values in unresolved.items():
        values.extend(
            (f"unresolved_{field}", value)
            for value in field_values
        )
    constraints = frame.get("structured_constraints", {})
    for field in ("year_from", "year_to", "pages_min", "pages_max"):
        if constraints.get(field) is not None:
            values.append((field, constraints[field]))
    if frame.get("requested_count") is not None:
        values.append(("requested_count", frame["requested_count"]))
    semantic_text = frame.get("semantic_query", {}).get("text")
    if semantic_text:
        values.append(("semantic_query.text", semantic_text))
    return values


def value_is_supported(field: str, value: Any, utterance: str) -> bool:
    if field in {"pages_min", "pages_max"}:
        pages_min, pages_max = extract_page_bounds(utterance)
        inferred = pages_min if field == "pages_min" else pages_max
        if pages_min is not None or pages_max is not None:
            return value == inferred
        return number_is_present(value, utterance)
    if field in {"year_from", "year_to"}:
        year_from, year_to = extract_year_bounds(utterance)
        inferred = year_from if field == "year_from" else year_to
        if year_from is not None or year_to is not None:
            return value == inferred
        if (
            field == "year_to"
            and value == 1918
            and re.search(
                r"(?:літератур\w*|період\w*|класик\w*).{0,20}до\s+1918",
                utterance.casefold(),
            )
        ):
            return False
        return number_is_present(value, utterance)
    if field == "requested_count":
        inferred = extract_requested_count(utterance)
        if inferred is not None:
            return value == inferred
        return number_is_present(value, utterance)
    if not isinstance(value, str) or not value.strip():
        return False
    if known_alias_present(value, utterance):
        return True
    if field in {"categories", "semantic_query.text"}:
        matched, total = concept_coverage(value, utterance)
        return bool(total) and (
            matched >= 2
            or matched / total >= 0.5
        )
    if field == "periods":
        return period_is_supported(value, utterance)
    return lexically_present(value, utterance)


def frame_values(frame: dict[str, Any], field: str) -> list[str]:
    if field == "books":
        return list(frame.get("books", []))
    if field.startswith("unresolved_"):
        return list(
            frame.get("unresolved_entities", {}).get(
                field.removeprefix("unresolved_"),
                [],
            )
        )
    return list(
        frame.get("structured_constraints", {}).get(field, [])
    )


def has_context_reference(utterance: str) -> bool:
    return bool(
        set(FuzzyMatcher.normalize(utterance).split())
        & CONTEXT_MARKERS
    )


def audit_e2e(path: Path) -> list[str]:
    issues = []
    for scenario in load_scenarios(path):
        context = {
            "authors": set(),
            "books": set(),
        }
        for turn_index, turn in enumerate(scenario["turns"], start=1):
            utterance = turn["user"]
            frame = turn["expected_nlu"]
            for field, value in expected_fields(frame):
                base_field = field.removeprefix("unresolved_")
                from_context = (
                    base_field in {"authors", "books"}
                    and has_context_reference(utterance)
                    and (
                        value in context.get(base_field, set())
                        or (
                            base_field == "authors"
                            and bool(context.get("books"))
                        )
                    )
                )
                if not value_is_supported(field, value, utterance) and not from_context:
                    issues.append(
                        f"E2E {scenario['scenario_id']} turn {turn_index}: "
                        f"{field}={value!r} is not supported by {utterance!r}"
                    )
                if base_field in {"authors", "books"}:
                    context.setdefault(base_field, set()).add(value)
    return issues


def audit_standalone_nlu(path: Path) -> list[str]:
    issues = []
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        if not raw_line.strip():
            continue
        expected_raw, utterance = raw_line.split("->", 1)
        expected = ast.literal_eval(expected_raw.strip())
        utterance = utterance.strip()
        for field, value in expected_fields(expected):
            if not value_is_supported(field, value, utterance):
                issues.append(
                    f"NLU line {line_number}: {field}={value!r} "
                    f"is not supported by {utterance!r}"
                )
    return issues


def remove_unsupported_authors(path: Path) -> dict[str, int]:
    """Remove only author gold values absent from standalone utterances."""
    lines = path.read_text(encoding="utf-8").splitlines()
    changed_lines = 0
    removed_values = 0
    repaired: list[str] = []

    for raw_line in lines:
        if not raw_line.strip():
            repaired.append(raw_line)
            continue
        expected_raw, utterance = raw_line.split("->", 1)
        expected = ast.literal_eval(expected_raw.strip())
        utterance = utterance.strip()
        constraints = expected.get("structured_constraints", {})
        authors = constraints.get("authors", [])
        unresolved = expected.get("unresolved_entities", {})
        unresolved_authors = unresolved.get("authors", [])

        filtered_authors = [
            author
            for author in authors
            if value_is_supported("authors", author, utterance)
        ]
        filtered_unresolved = [
            author
            for author in unresolved_authors
            if value_is_supported("unresolved_authors", author, utterance)
        ]
        removed = (
            len(authors)
            - len(filtered_authors)
            + len(unresolved_authors)
            - len(filtered_unresolved)
        )

        if removed:
            removed_values += removed
            changed_lines += 1
            if filtered_authors:
                constraints["authors"] = filtered_authors
            else:
                constraints.pop("authors", None)
            if not constraints:
                expected.pop("structured_constraints", None)

            if filtered_unresolved:
                unresolved["authors"] = filtered_unresolved
            else:
                unresolved.pop("authors", None)
            if not unresolved:
                expected.pop("unresolved_entities", None)
            repaired.append(f"{expected!r} -> {utterance}")
        else:
            repaired.append(raw_line)

    path.write_text("\n".join(repaired) + "\n", encoding="utf-8")
    return {
        "changed_lines": changed_lines,
        "removed_author_values": removed_values,
    }


def remove_unsupported_fields(path: Path) -> dict[str, Any]:
    """Align standalone gold fields with what the utterance actually says."""
    lines = path.read_text(encoding="utf-8").splitlines()
    changed_lines = 0
    changes = Counter()
    repaired: list[str] = []

    for raw_line in lines:
        if not raw_line.strip():
            repaired.append(raw_line)
            continue
        expected_raw, utterance = raw_line.split("->", 1)
        expected = ast.literal_eval(expected_raw.strip())
        utterance = utterance.strip()
        before = json.dumps(expected, ensure_ascii=False, sort_keys=True)
        constraints = expected.get("structured_constraints", {})

        for field in TEXT_FIELDS:
            container = expected if field == "books" else constraints
            values = container.get(field, [])
            if not values:
                continue
            filtered = [
                value
                for value in values
                if value_is_supported(field, value, utterance)
            ]
            changes[f"removed_{field}"] += len(values) - len(filtered)
            if filtered:
                container[field] = filtered
            else:
                container.pop(field, None)

        for field in ("year_from", "year_to", "pages_min", "pages_max"):
            value = constraints.get(field)
            if value is not None and not value_is_supported(
                field,
                value,
                utterance,
            ):
                changes[f"removed_{field}"] += 1
                constraints.pop(field, None)

        if not constraints:
            expected.pop("structured_constraints", None)

        unresolved = expected.get("unresolved_entities", {})
        for field, values in list(unresolved.items()):
            audit_field = f"unresolved_{field}"
            filtered = [
                value
                for value in values
                if value_is_supported(audit_field, value, utterance)
            ]
            changes[f"removed_{audit_field}"] += len(values) - len(filtered)
            if filtered:
                unresolved[field] = filtered
            else:
                unresolved.pop(field, None)
        if not unresolved:
            expected.pop("unresolved_entities", None)

        semantic = expected.get("semantic_query", {})
        semantic_text = semantic.get("text")
        if semantic_text and not value_is_supported(
            "semantic_query.text",
            semantic_text,
            utterance,
        ):
            changes["removed_semantic_query.text"] += 1
            expected.pop("semantic_query", None)

        requested_count = expected.get("requested_count")
        if requested_count is not None and not value_is_supported(
            "requested_count",
            requested_count,
            utterance,
        ):
            changes["removed_requested_count"] += 1
            expected.pop("requested_count", None)

        apply_explicit_utterance_constraints(
            expected,
            utterance,
            changes,
        )

        after = json.dumps(expected, ensure_ascii=False, sort_keys=True)
        if before != after:
            changed_lines += 1
            repaired.append(f"{expected!r} -> {utterance}")
        else:
            repaired.append(raw_line)

    path.write_text("\n".join(repaired) + "\n", encoding="utf-8")
    return {
        "changed_lines": changed_lines,
        "changes_by_field": dict(sorted(changes.items())),
        "total_changes": sum(changes.values()),
    }


def normalize_short_year(value: int) -> int:
    if value >= 100:
        return value
    return 2000 + value if value <= 30 else 1900 + value


def extract_page_bounds(utterance: str) -> tuple[int | None, int | None]:
    text = utterance.casefold().replace("’", "'").replace("ʼ", "'")
    range_patterns = (
        r"(?:від|між|на|десь|приблизно|межах)?\s*(\d{1,4})\s*"
        r"(?:-|–|—|до|і|та)\s*(\d{1,4})\s*стор",
        r"стор\w*\s*(?:було|від|між|десь|приблизно)?\s*"
        r"(\d{1,4})\s*(?:-|–|—|до|і|та)\s*(\d{1,4})",
    )
    for pattern in range_patterns:
        if match := re.search(pattern, text):
            left, right = map(int, match.groups())
            if left <= 1500 and right <= 1500:
                return min(left, right), max(left, right)

    if match := re.search(
        r"(?:більше|понад|не\s+менше)\s+(\d{1,4}).{0,25}?"
        r"(?:менше|до|не\s+більше)\s+(\d{1,4})\s*стор",
        text,
    ):
        return int(match.group(1)), int(match.group(2))

    if match := re.search(
        r"з\s+(\d{1,4})(?:-\w+)?\s+до\s+(\d{1,4})\s*стор",
        text,
    ):
        return int(match.group(1)), int(match.group(2))

    min_match = re.search(
        r"(?:не\s+менше|від|понад|більше)\s+(\d{1,4})\s*стор",
        text,
    )
    max_match = re.search(
        r"(?:не\s+більше|до|менше)\s+(\d{1,4})\s*стор",
        text,
    )
    if min_match or max_match:
        return (
            int(min_match.group(1)) if min_match else None,
            int(max_match.group(1)) if max_match else None,
        )

    exact_match = re.search(
        r"(?:на|десь|приблизно)\s+(\d{1,4})\s*стор",
        text,
    )
    if exact_match:
        value = int(exact_match.group(1))
        return value, value
    return None, None


def extract_year_bounds(utterance: str) -> tuple[int | None, int | None]:
    text = utterance.casefold().replace("’", "'").replace("ʼ", "'")
    range_patterns = (
        r"(?:з|від|між|період)\s+(\d{2,4})\s*"
        r"(?:-|–|—|до|по|і|та)\s*(\d{2,4})\s*(?:рок|рік)",
        r"(\d{2,4})\s*(?:-|–|—)\s*(\d{2,4})\s*(?:рок|рік)",
    )
    for pattern in range_patterns:
        if match := re.search(pattern, text):
            left, right = (
                normalize_short_year(int(value))
                for value in match.groups()
            )
            return min(left, right), max(left, right)

    generic_ranges = list(re.finditer(
        r"\bз\s+(\d{2,4})\s*(?:-|–|—|до|по)\s*(\d{2,4})",
        text,
    ))
    for match in reversed(generic_ranges):
        left_raw, right_raw = map(int, match.groups())
        tail = text[match.end():match.end() + 20]
        if (
            max(left_raw, right_raw) >= 1500
            or re.search(r"\b(?:рок|рік)", tail)
        ):
            left = normalize_short_year(left_raw)
            right = normalize_short_year(right_raw)
            return min(left, right), max(left, right)

    exact_match = re.search(r"(?:у|в|за)\s+(\d{4})\s*ро", text)
    if exact_match:
        value = int(exact_match.group(1))
        return value, value

    from_match = re.search(
        r"(?:з|від|після)\s+(\d{2,4})\s*ро",
        text,
    )
    to_match = re.search(
        r"(?:до|не\s+пізніше)\s+(\d{2,4})\s*ро",
        text,
    )
    if (
        to_match
        and int(to_match.group(1)) == 1918
        and re.search(
            r"(?:літератур\w*|період\w*|класик\w*).{0,20}до\s+1918",
            text,
        )
    ):
        to_match = None
    return (
        normalize_short_year(int(from_match.group(1)))
        if from_match
        else None,
        normalize_short_year(int(to_match.group(1)))
        if to_match
        else None,
    )


def extract_requested_count(utterance: str) -> int | None:
    text = FuzzyMatcher.normalize(utterance)
    match = re.search(
        r"(?:порад\w*|порекоменду\w*|покажи|дай|підбери)\s+"
        r"(?:мені\s+)?(\d+|нуль|один|одну|два|дві|три|чотири|п'ять)\s+"
        r"(?:книг|книж)",
        text,
    )
    if not match:
        return None
    raw = match.group(1)
    if raw.isdigit():
        return int(raw)
    for value, words in NUMBER_WORDS.items():
        if raw in words:
            return value
    return None


def apply_explicit_utterance_constraints(
    expected: dict[str, Any],
    utterance: str,
    changes: Counter,
) -> None:
    constraints = expected.setdefault("structured_constraints", {})
    normalized = FuzzyMatcher.normalize(utterance)

    categories = constraints.get("categories", [])
    for category, markers in LANGUAGE_CATEGORY_MARKERS.items():
        if category in categories and any(
            marker in normalized for marker in markers
        ):
            categories.remove(category)
            languages = constraints.setdefault("languages", [])
            if category not in languages:
                languages.append(category)
            changes["moved_category_to_language"] += 1
    if not categories:
        constraints.pop("categories", None)

    if (
        expected.get("intent") == "recommend_book"
        and "жадан" in normalized
        and any(
            marker in normalized
            for marker in (
                "від жадан",
                "сергія жадан",
                "творчості жадан",
                "жадан підійде",
                "з жадан",
            )
        )
    ):
        authors = constraints.setdefault("authors", [])
        if "Сергій Жадан" not in authors:
            authors.append("Сергій Жадан")
            changes["added_explicit_authors"] += 1

    if (
        "до 1918" in normalized
        and any(
            marker in normalized
            for marker in (
                "літератури до 1918",
                "літературу до 1918",
                "періоду до 1918",
                "класики до 1918",
            )
        )
    ):
        periods = constraints.setdefault("periods", [])
        canonical_period = "Література XIX - поч. XX ст. (до 1918 р)"
        if canonical_period not in periods:
            periods.append(canonical_period)
            changes["added_explicit_periods"] += 1

    pages_min, pages_max = extract_page_bounds(utterance)
    if pages_min is not None and constraints.get("pages_min") != pages_min:
        constraints["pages_min"] = pages_min
        changes["added_or_corrected_pages_min"] += 1
    if pages_max is not None and constraints.get("pages_max") != pages_max:
        constraints["pages_max"] = pages_max
        changes["added_or_corrected_pages_max"] += 1

    year_from, year_to = extract_year_bounds(utterance)
    if year_from is not None and constraints.get("year_from") != year_from:
        constraints["year_from"] = year_from
        changes["added_or_corrected_year_from"] += 1
    if year_to is not None and constraints.get("year_to") != year_to:
        constraints["year_to"] = year_to
        changes["added_or_corrected_year_to"] += 1

    requested_count = extract_requested_count(utterance)
    if (
        requested_count is not None
        and expected.get("requested_count") != requested_count
    ):
        expected["requested_count"] = requested_count
        changes["added_or_corrected_requested_count"] += 1

    if not constraints:
        expected.pop("structured_constraints", None)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Find high-confidence gold entities that are absent from the "
            "utterance and are not justified by E2E context."
        )
    )
    parser.add_argument("--e2e", type=Path, default=SCENARIOS_PATH)
    parser.add_argument("--nlu", type=Path, default=DEFAULT_NLU_GOLD)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    parser.add_argument(
        "--fix-unsupported-authors",
        action="store_true",
        help=(
            "Remove standalone NLU author values that are absent from their "
            "utterance, while preserving known aliases and inflections."
        ),
    )
    parser.add_argument(
        "--fix-unsupported-fields",
        action="store_true",
        help=(
            "Remove standalone gold values absent from their utterance, "
            "while preserving configured aliases and normalizations."
        ),
    )
    args = parser.parse_args()

    repair_summary = None
    if args.fix_unsupported_authors:
        repair_summary = remove_unsupported_authors(args.nlu)
    if args.fix_unsupported_fields:
        repair_summary = remove_unsupported_fields(args.nlu)

    e2e_issues = audit_e2e(args.e2e)
    nlu_issues = audit_standalone_nlu(args.nlu)
    nlu_counts = Counter(
        match.group(1)
        for issue in nlu_issues
        if (
            match := re.search(
                r"NLU line \d+: ([^=]+)=",
                issue,
            )
        )
    )
    lines = [
        "GOLD ALIGNMENT AUDIT",
        "",
        f"E2E suspicious values: {len(e2e_issues)}",
        *[f"- {issue}" for issue in e2e_issues],
        "",
        f"Standalone NLU suspicious values: {len(nlu_issues)}",
        (
            "By field: " + ", ".join(
                f"{field}={count}"
                for field, count in sorted(nlu_counts.items())
            )
            if nlu_counts
            else "By field: none"
        ),
        (
            "The standalone list is heuristic: review inflections, aliases, "
            "transliterations, semantic paraphrases, and deliberate typos "
            "before editing gold."
        ),
        *[f"- {issue}" for issue in nlu_issues],
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(
        {
            "e2e_suspicious": len(e2e_issues),
            "standalone_nlu_suspicious_values": len(nlu_issues),
            "standalone_nlu_suspicious_by_field": dict(
                sorted(nlu_counts.items())
            ),
            "repair": repair_summary,
            "report": str(args.output),
        },
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()
