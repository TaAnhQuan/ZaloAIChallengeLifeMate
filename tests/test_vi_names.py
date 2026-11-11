"""codes/vi_text/names_vi.py: sound-aware matching of misheard names against a candidate list."""
import unittest

from codes.vi_text import names_vi as nm

CONTACTS = ["chú Tám", "anh Long", "bác Hùng", "cô Mai", "Sếp Dũng", "mẹ", "chị Linh", "bà Ngoại"]


class SyllableTests(unittest.TestCase):
    def test_tones_and_diacritics_are_ignored(self):
        self.assertEqual(nm.syllable_distance("Tám", "tạm"), 0.0 + nm.syllable_distance("tám", "tạm"))
        self.assertLess(nm.syllable_distance("tám", "tạm"), 0.01)
        self.assertLess(nm.syllable_distance("hùng", "hung"), 0.01)

    def test_identical_is_zero_and_unrelated_is_large(self):
        self.assertEqual(nm.syllable_distance("long", "long"), 0.0)
        self.assertGreater(nm.syllable_distance("long", "mai"), 0.6)

    def test_initial_confusions_cost_nothing(self):
        for a, b in (("chú", "trú"), ("sơn", "xơn"), ("dung", "giung"), ("dung", "rung"), ("cao", "kao"), ("ngon", "nghon")):
            with self.subTest(a=a, b=b):
                self.assertLess(nm.syllable_distance(a, b), 0.01)

    def test_l_and_n_are_close_but_not_equal(self):
        d = nm.syllable_distance("lam", "nam")
        self.assertGreater(d, 0.05)
        self.assertLess(d, 0.2)

    def test_final_nasals_and_stops_are_cheap(self):
        self.assertAlmostEqual(nm.syllable_distance("tám", "tán"), 0.09, places=2)
        self.assertAlmostEqual(nm.syllable_distance("hạnh", "hạng"), 0.09, places=2)
        self.assertLess(nm.syllable_distance("bác", "bát"), 0.1)
        self.assertGreater(nm.syllable_distance("tam", "tat"), 0.25)             # nasal vs stop is not cheap

    def test_a_dropped_final_consonant_is_penalised(self):
        self.assertGreater(nm.syllable_distance("chiếc", "chi"), 0.2)

    def test_d_with_stroke_is_not_d(self):
        self.assertGreater(nm.syllable_distance("đức", "dức"), 0.2)

    def test_kinship_groups(self):
        for a, b in (("mẹ", "má"), ("má", "u"), ("mẹ", "bầm"), ("bố", "ba"), ("cha", "tía"), ("ba", "bố")):
            with self.subTest(a=a, b=b):
                self.assertEqual(nm.syllable_distance(a, b), 0.0)
        self.assertEqual(nm.syllable_distance("mẹ", "bố"), 0.6)

    def test_syllables_split_and_clean(self):
        self.assertEqual(nm.syllables("  Chú Tám, 2 !"), ["chú", "tám"])
        self.assertEqual(nm.syllables(""), [])


class SimilarityTests(unittest.TestCase):
    def test_exact_and_case_insensitive(self):
        self.assertEqual(nm.similarity("chú tám", "Chú Tám"), 1.0)

    def test_misheard_forms_are_still_close(self):
        self.assertGreater(nm.similarity("chiếc tán", "chú Tám"), 0.55)
        self.assertGreater(nm.similarity("anh Lâm", "anh Long"), 0.7)

    def test_unrelated_names_are_far(self):
        self.assertLess(nm.similarity("cô Mai", "bác Hùng"), 0.4)

    def test_dropping_or_adding_a_title_is_cheap(self):
        self.assertGreater(nm.similarity("Tám", "chú Tám"), 0.7)
        self.assertGreater(nm.similarity("anh Long", "Long"), 0.7)

    def test_dropping_a_real_name_syllable_is_expensive(self):
        self.assertLess(nm.similarity("Nguyễn Văn", "Nguyễn Văn An Khang"), 0.6)

    def test_empty_inputs(self):
        self.assertEqual(nm.similarity("", "chú Tám"), 0.0)
        self.assertEqual(nm.similarity("chú Tám", ""), 0.0)

    def test_symmetric(self):
        for a, b in (("chiếc tán", "chú Tám"), ("anh Lâm", "anh Long"), ("mẹ", "má")):
            self.assertAlmostEqual(nm.similarity(a, b), nm.similarity(b, a), places=6)


class MatchTests(unittest.TestCase):
    def test_required_cases(self):
        r = nm.match_entity("chiếc tán", CONTACTS, lo=0.4)
        self.assertEqual(r.top.candidate, "chú Tám")
        self.assertEqual(nm.match_entity("anh Lâm", CONTACTS).top.candidate, "anh Long")

    def test_exact_name_is_use_top(self):
        r = nm.match_entity("chị Linh", CONTACTS)
        self.assertEqual((r.top.candidate, r.recommendation, r.ambiguous), ("chị Linh", "use_top", False))

    def test_kinship_synonym_resolves(self):
        self.assertEqual(nm.match_entity("má", CONTACTS).top.candidate, "mẹ")
        self.assertEqual(nm.match_entity("u", CONTACTS).recommendation, "use_top")

    def test_two_equally_close_candidates_are_ambiguous_and_ask(self):
        r = nm.match_entity("anh Lan", ["anh Lam", "anh Lang", "bác Hùng"])
        self.assertTrue(r.ambiguous)
        self.assertEqual(r.recommendation, "ask")

    def test_nothing_close_means_none(self):
        r = nm.match_entity("xyz qwerty", CONTACTS)
        self.assertEqual(r.recommendation, "none")

    def test_no_candidates_or_empty_query(self):
        self.assertEqual(nm.match_entity("chú Tám", []).recommendation, "none")
        self.assertEqual(nm.match_entity("", CONTACTS).recommendation, "none")

    def test_duplicates_are_collapsed_and_ranking_is_stable(self):
        r = nm.match_entity("cô Mai", ["cô Mai", "cô Mai", "bác Hùng"])
        self.assertEqual([m.candidate for m in r.ranked], ["cô Mai", "bác Hùng"])
        self.assertEqual(nm.match_entity("cô Mai", CONTACTS).ranked, nm.match_entity("cô Mai", CONTACTS).ranked)

    def test_thresholds_are_parameters(self):
        loose = nm.match_entity("chiếc tán", CONTACTS, hi=0.5, lo=0.3)
        strict = nm.match_entity("chiếc tán", CONTACTS, hi=0.95, lo=0.3)
        self.assertEqual(loose.recommendation, "use_top")
        self.assertEqual(strict.recommendation, "ask")

    def test_ranked_scores_are_descending(self):
        scores = [m.score for m in nm.match_entity("anh Lâm", CONTACTS).ranked]
        self.assertEqual(scores, sorted(scores, reverse=True))


if __name__ == "__main__":
    unittest.main()
