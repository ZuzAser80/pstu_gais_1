from corpus import split_sections_with_pages


TEXT = """Оглавление
1. Введение ............... 1
2. Методология ............ 2
3. Результаты ............. 3
[[PAGE:1]]
Данные собраны в 2023 году и охватывают региона.
[[PAGE:2]]
МЕТОДОЛОГИЯ
Использован взвешенный подход к индикаторам.
[[PAGE:3]]
РЕЗУЛЬТАТЫ
Доверие коррелирует с уровнем образования.
"""


def test_toc_removed_and_pages_tracked():
    sections = split_sections_with_pages(TEXT)

    assert len(sections) == 3

    titles = [title for title, _, _, _ in sections]

    assert "МЕТОДОЛОГИЯ" in titles
    assert "РЕЗУЛЬТАТЫ" in titles

    assert not any("Введение" in title for title in titles)
    assert not any("Оглавление" in title for title in titles)

    method = next(
        section
        for section in sections
        if section[0] == "МЕТОДОЛОГИЯ"
    )

    assert method[2] == 2
    assert method[3] == 3
    assert "взвешенный подход" in method[1]


def test_headings_without_pages():
    sections = split_sections_with_pages(
        "МЕТОДОЛОГИЯ\nОписание.\nРЕЗУЛЬТАТЫ\nИтоги."
    )

    assert [section[0] for section in sections] == [
        "МЕТОДОЛОГИЯ",
        "РЕЗУЛЬТАТЫ",
    ]
