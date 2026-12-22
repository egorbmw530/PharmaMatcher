import unittest
from collections import Counter
from src.entity_matching.multilingual_sampling import balanced_group_epoch


class SamplingTests(unittest.TestCase):
    def rows(self):
        return [
            dict(split="train", language=lang, group=group)
            for lang, values in (
                ("en", ["common", "en1", "en2", "en3"]),
                ("ja", ["common", "ja1", "ja2"]),
            )
            for group in values
        ]

    def test_language_and_group_weight_balance(self):
        rows = self.rows()
        indices, weights = balanced_group_epoch(rows)
        language = Counter()
        group = Counter()
        for i, w in zip(indices, weights):
            language[rows[i]["language"]] += w
            group[rows[i]["group"]] += w
        self.assertEqual(language["en"], language["ja"])
        self.assertTrue(all(w == 1 for w in group.values()))
        self.assertEqual(len(indices), len(set(indices)))

    def test_repeatable_and_no_control_split(self):
        self.assertEqual(
            balanced_group_epoch(self.rows()), balanced_group_epoch(self.rows())
        )
        with self.assertRaises(ValueError):
            balanced_group_epoch(
                self.rows() + [dict(split="development", language="ja", group="val")]
            )

    def test_duplicate_group_language_rejected(self):
        rows = self.rows()
        with self.assertRaises(ValueError):
            balanced_group_epoch(rows + [rows[0]])
