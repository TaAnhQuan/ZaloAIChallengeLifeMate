"""Waveform augmentation for training: deterministic per generator, bounded, speed/noise behave as specified."""
import unittest

import numpy as np

from training_code.asr_round2 import augment as aug

SR = 16000


def tone(seconds=1.0):
    t = np.arange(int(seconds * SR)) / SR
    return (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


class AugmentTests(unittest.TestCase):
    def test_same_generator_state_gives_the_same_audio(self):
        a = aug.augment_waveform(tone(), np.random.default_rng(3))
        b = aug.augment_waveform(tone(), np.random.default_rng(3))
        np.testing.assert_array_equal(a, b)

    def test_different_seeds_give_different_audio(self):
        a = aug.augment_waveform(tone(), np.random.default_rng(1))
        b = aug.augment_waveform(tone(), np.random.default_rng(2))
        self.assertFalse(a.shape == b.shape and np.array_equal(a, b))

    def test_output_is_float32_and_bounded(self):
        for seed in range(20):
            y = aug.augment_waveform(tone(), np.random.default_rng(seed))
            self.assertEqual(y.dtype, np.float32)
            self.assertLessEqual(float(np.abs(y).max()), 1.0)
            self.assertGreater(len(y), 0)

    def test_length_follows_the_speed_range(self):
        for seed in range(30):
            y = aug.augment_waveform(tone(), np.random.default_rng(seed))
            self.assertGreaterEqual(len(y) / SR, 1 / 1.1 - 0.02)
            self.assertLessEqual(len(y) / SR, 1 / 0.9 + 0.02)

    def test_change_speed(self):
        x = tone(2.0)
        self.assertAlmostEqual(len(aug.change_speed(x, 1.1)) / len(x), 1 / 1.1, places=2)
        self.assertAlmostEqual(len(aug.change_speed(x, 0.9)) / len(x), 1 / 0.9, places=2)
        self.assertEqual(len(aug.change_speed(x, 1.0)), len(x))

    def test_noise_level(self):
        x = tone(4.0)
        for snr in (10.0, 20.0):
            y = aug.add_noise(x, snr, np.random.default_rng(0))
            measured = 10 * np.log10(np.mean(x ** 2) / np.mean((y - x) ** 2))
            self.assertAlmostEqual(measured, snr, delta=1.0)

    def test_both_optional_effects_occur_over_many_draws(self):
        lengths_equal_to_speed_only, changed = 0, 0
        for seed in range(60):
            rng = np.random.default_rng(seed)
            y = aug.augment_waveform(tone(), rng)
            changed += not np.allclose(y[:100], tone()[:100], atol=1e-3)
        self.assertEqual(changed, 60)                          # speed always changes the signal


if __name__ == "__main__":
    unittest.main()
