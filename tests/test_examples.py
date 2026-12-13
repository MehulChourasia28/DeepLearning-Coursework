"""Tests for the example figures: display-only tweet clean-up (scripts/summarise.py) and the model comparison
picker (scripts/compare_models.py). No images or GPU needed."""
import unittest

import pandas as pd

from scripts import compare_models
from scripts.summarise import display_text


class DisplayTextTests(unittest.TestCase):
    """Tweet text clean-up used only for the example figures."""

    def check(self, raw, expected):
        """display_text(raw) gives the expected text."""
        self.assertEqual(display_text(raw, width=10**6, max_lines=1), expected)

    def test_cp1252_and_mac_roman_mojibake(self):
        """Both kinds of mojibake are repaired."""
        self.check("Puerto Ricoâ€™s grid", "Puerto Rico’s grid")
        self.check("the drones are ready to go!‚Ä¶", "the drones are ready to go!…")
        self.check("Ã©tÃ© hot", "été hot")

    def test_genuine_text_is_kept_next_to_mojibake(self):
        """Real accents and symbols are left alone."""
        self.check("Ricoâ€™s café, naïve, Mayagüez £5", "Rico’s café, naïve, Mayagüez £5")

    def test_emoji_and_lost_byte_remnants_are_removed(self):
        """Emoji and broken byte leftovers are dropped."""
        self.check("many people ὤF❤️ storm", "many people storm")
        self.check("Spell Tornado! á½ 1á½‰6#amwriting", "Spell Tornado! #amwriting")
        self.check("Fisher Says: ¬ another update", "Fisher Says: another update")
        self.check("Genoa want ¬60m", "Genoa want €60m")

    def test_links_dropped(self):
        """Links are removed."""
        self.check("relief update https://t.co/abc", "relief update")


class ComparePickTests(unittest.TestCase):
    """How compare_models.py picks the examples to show."""

    def frame(self):
        """Comparison frame covering every right/wrong combination of two models."""
        rows = []
        for i, (ra, rb, pa, pb) in enumerate([(True, False, .9, .1), (True, False, .6, .5), (False, True, .2, .8),
                                             (False, False, .1, .1), (True, True, .9, .9)]):
            rows.append({"tweet_id": str(i), "image_id": f"{i}_0", "a__right": ra, "b__right": rb,
                         "a__p_true": pa, "b__p_true": pb})
        return pd.DataFrame(rows)

    def test_groups_and_clearest_first(self):
        """Examples are grouped correctly, biggest confidence gap first."""
        groups = compare_models.pick(self.frame(), ["a", "b"], n=1, how="clearest", seed=0)
        self.assertEqual([g[0] for g in groups], ["a right, b wrong", "b right, a wrong", "both wrong"])
        self.assertEqual([g[3] for g in groups], [2, 1, 1])  # pool sizes
        self.assertEqual(groups[0][2].tweet_id.tolist(), ["0"])  # largest confidence gap

    def test_names_containing_letters_a_or_b_are_not_mangled(self):
        """Real model names work as column prefixes."""
        groups = compare_models.pick(self.frame().rename(columns=lambda c: c.replace("a__", "fusion_bilstm__")
                                                         .replace("b__", "text_bilstm__")),
                                     ["fusion_bilstm", "text_bilstm"], n=1, how="clearest", seed=0)
        self.assertEqual(groups[0][0], "Fusion (BiLSTM) right, Text (BiLSTM) wrong")
        self.assertEqual(compare_models.heading(groups[0][0], ["fusion_bilstm", "text_bilstm"]),
                         "✓ Fusion (BiLSTM)\n✗ Text (BiLSTM)")


if __name__ == "__main__":
    unittest.main()
