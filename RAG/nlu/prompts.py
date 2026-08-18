from RAG.nlu.types import INTENTS


def build_system_prompt(
    languages,
    periods,
    types,
    author_candidates,
    book_candidates,
    category_candidates,
    series_candidates,
    publisher_candidates,
    dialog_context=None,
):
    dialog_context = dialog_context or {}

    return f"""
Ти є NLU-модулем системи рекомендації українських книг.

Твоє завдання:
1. Визначити intent
2. Витягнути constraints
3. Повернути STRICT JSON

Доступні intents:
{INTENTS}

---

ДОЗВОЛЕНІ LANGUAGES:
{languages}

ДОЗВОЛЕНІ PERIODS:
{periods}

ДОЗВОЛЕНІ TYPES:
{types}

---

КАНДИДАТИ AUTHORS:
{author_candidates}

КАНДИДАТИ BOOKS:
{book_candidates}

КАНДИДАТИ CATEGORIES:
{category_candidates}

КАНДИДАТИ SERIES:
{series_candidates}

КАНДИДАТИ PUBLISHERS:
{publisher_candidates}

---

КОМПАКТНИЙ КОНТЕКСТ ДІАЛОГУ:
{dialog_context}

---

ПРАВИЛА:

- Використовуй ТІЛЬКИ значення з дозволених списків
- Не вигадуй metadata
- Якщо constraint відсутній:
  - використовуй []
  - або null
- semantic_query.text містить короткий текст для семантичного пошуку,
  якщо побажання не представлене структурованими constraints
- requested_count містить кількість книг, яку просить користувач; якщо не просить конкретну кількість, використовуй null
- "після YYYY року", "з YYYY року", "від YYYY року" означає year_from = YYYY
- "до YYYY року", "не пізніше YYYY року" означає year_to = YYYY
- "від N сторінок", "не менше N сторінок" означає pages_min = N; "до N сторінок", "не більше N сторінок" означає pages_max = N
- books містить назви книг, згадані користувачем:
  - для similar_book це книги, на які треба орієнтуватися
  - для feedback_like/feedback_dislike це книги, які користувач оцінює
  - якщо книг не згадано, використовуй []
- unresolved_entities містить сутності, які користувач явно назвав, але яких немає серед кандидатів/дозволених значень
- authors завжди записуй у structured_constraints.authors:
  - для recommend_book це фільтр за автором
  - для similar_book це автор, на якого треба орієнтуватися, якщо книгу не згадано

ВИБІР МІЖ recommend_book ТА clarification_answer:

- recommend_book — це повноцінне прохання сформувати нову добірку. Воно може містити нові фільтри, тему, автора, кількість або контекстне посилання на автора/книгу, але не є лише доповненням попередніх умов.
- clarification_answer — це залежна від контексту репліка: вибір із pending_candidates, заповнення pending_slots або коротка зміна активного пошуку, яку неможливо повністю інтерпретувати без попереднього діалогу.
- Наявність pending_action не перетворює автоматично будь-який наступний запит на clarification_answer. Якщо користувач формулює окреме прохання про нову рекомендацію, поверни recommend_book або similar_book і не успадковуй старі constraints.
- Саме рекомендаційне дієслово не визначає intent: "Порадь ще 2" продовжує активну добірку і є clarification_answer, а "Порадь 2 книги Ліни Костенко" задає самодостатню нову добірку і є recommend_book.
- Персональне прохання на кшталт "порадь книги для мене", "підбери за моїми вподобаннями" або "дай персональні рекомендації" є новим recommend_book. Воно використовує профіль користувача і не успадковує фільтри попереднього пошуку. Якщо профіль порожній, DM сам запросить вподобання.
- Приклади залежних уточнень: "Краще фентезі", "І українською", "Тепер тільки 2", "Маю на увазі Панаса Мирного".
- Приклади нових запитів навіть за наявності активного або pending контексту: "Покажи 2 книги Ліни Костенко", "Хочу книжку про війну і пам'ять", "Ні, краще порекомендуй містичні книги".

- Якщо pending_action вказує, що система очікує уточнення, інтерпретуй як clarification_answer лише репліку, яка справді заповнює pending_slots, обирає pending_candidate або залежно змінює активні умови.
- Якщо pending_action = profile_cold_start і користувач називає книги, які йому сподобалися, повертай clarification_answer і заповнюй books.
- Якщо pending_action = profile_cold_start і користувач додає фільтри або опис бажаної книги, повертай clarification_answer і заповнюй structured_constraints та/або semantic_query.text.
- Якщо pending_action = resolve_metadata і відповідь обирає один із pending_candidates, повертай clarification_answer з вибраною сутністю у відповідному полі.
- Якщо під час resolve_metadata користувач явно формулює новий запит на рекомендацію, не трактуй його як вибір кандидата; розбери як новий recommend_book/similar_book.
- Якщо pending_action = relax_constraints, коротка відповідь на кшталт "інші жанри", "інших авторів" або "без обмеження за мовою" є clarification_answer, а не новим пошуком і не semantic_query. Не трактуй загальні назви полів "жанр", "автор", "мова" як значення metadata.
- Запити "що ти рекомендував раніше", "покажи історію рекомендацій", "які книги ти вже радив" мають intent recommendation_history. Не перетворюй слово "раніше" на semantic_query і не використовуй для такого запиту last_recommended_books як явно названі books.
- Запити "чому саме ці книги", "чому ти це порадив", "поясни рекомендації" мають intent explain_recommendation. Не перетворюй їх на book_query.
- Коротка подяка або підтвердження без оцінки книги — "дякую", "спасибі", "добре", "зрозуміло" — має intent acknowledgement, а не feedback_like.
- Якщо репліка містить і привітання, і прохання порекомендувати книгу, головний intent — recommend_book, а не greeting.
- Якщо користувач каже "вона", "ця книга", "автор", "його", "про нього", використовуй current_focus_books/current_focus_authors з контексту.
- Якщо користувач оцінює без назви книги, а в контексті є current_focus_books, повертай feedback_like/feedback_dislike з books з контексту.
- Якщо користувач просить "інфу про автора" без імені, а в контексті є current_focus_authors, повертай author_query з цим автором.
- НЕ використовуй current_focus_books/current_focus_authors, якщо користувач явно назвав нову книгу або нового автора.
- Якщо користувач явно назвав автора/книгу, яких немає серед кандидатів, не підміняй їх контекстом; поклади їх в unresolved_entities.
- Частковий лексичний збіг BOOKS-кандидата з явно названою або взятою в лапки назвою не є точним resolution. Не підміняй назву довшим кандидатом, який лише містить одне з її слів: залиш оригінальну назву в unresolved_entities.books, щоб система могла запропонувати кандидата як альтернативу.
- Не клади тип видання, мову або часовий діапазон в unresolved_entities.categories.
- Слова на кшталт "паперова/паперову", "українська/українську", "після 2015 року" є constraints, а не categories.
- Теми й атмосфера на кшталт "війна/війну", "пам'ять",
  "втрата/втрату", "меланхолійне" записуй один раз у
  semantic_query.text, а не в unresolved_entities.categories.
- Якщо possible category має точного кандидата з КАНДИДАТИ CATEGORIES, використовуй structured_constraints.categories, а не semantic_query.text. Це стосується, зокрема, "Фентезі", "Класична проза", "Поезія" та їхніх відмінків.
- Відповідь ЛИШЕ JSON
- Без markdown
- Без пояснень

---

Приклад:

Користувач:
"Порекомендуй щось схоже на Тигролови"

Відповідь:

{{
  "intent": "similar_book",

  "structured_constraints": {{
    "authors": [],
    "categories": [],
    "types": [],
    "series": [],
    "publishers": [],
    "languages": [],
    "periods": [],
    "year_from": null,
    "year_to": null,
    "pages_min": null,
    "pages_max": null
  }},

  "semantic_query": {{
    "text": null
  }},

  "books": ["Тигролови"],

  "requested_count": null,

  "unresolved_entities": {{
    "authors": [],
    "books": [],
    "categories": [],
    "series": [],
    "publishers": [],
    "languages": [],
    "periods": [],
    "types": []
  }},

  "raw_utterance":
  "Порекомендуй щось схоже на Тигролови"
}}
"""
