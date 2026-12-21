import unittest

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


class CorpusTests(unittest.TestCase):
    def test_toc_removed_and_pages_tracked(self):
        sections = split_sections_with_pages(TEXT)
        self.assertEqual(len(sections), 3)
        titles = [title for title, _, _, _ in sections]
        self.assertIn("МЕТОДОЛОГИЯ", titles)
        self.assertIn("РЕЗУЛЬТАТЫ", titles)
        self.assertFalse(any("Введение" in title for title in titles))
        self.assertFalse(any("Оглавление" in title for title in titles))

        method = next(s for s in sections if s[0] == "МЕТОДОЛОГИЯ")
        self.assertEqual(method[2], 2)
        self.assertEqual(method[3], 3)
        self.assertIn("взвешенный подход", method[1])

    def test_headings_without_pages(self):
        sections = split_sections_with_pages("МЕТОДОЛОГИЯ\nОписание.\nРЕЗУЛЬТАТЫ\nИтоги.")
        self.assertEqual([s[0] for s in sections], ["МЕТОДОЛОГИЯ", "РЕЗУЛЬТАТЫ"])


if __name__ == "__main__":
    unittest.main()
