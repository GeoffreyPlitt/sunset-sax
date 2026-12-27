#!/usr/bin/env python3
"""Tests for build.py, on a few plain synthetic notes.

Run:  uv run --no-project --python 3.11 --with-requirements build/requirements.txt python build/test_build.py
"""
import contextlib
import io
import json
import os
import re
import sys
import tempfile
import unittest
from glob import glob

import librosa
import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build
from build import RATE, BuildError

with open(os.path.join(HERE, "settings.json"), encoding="utf-8") as f:
    SETTINGS = {**json.load(f), "files": ["loud_*.wav"], "soft_files": ["soft_*.wav"], "name": "Test"}


def edge(audio):
    """2 to 5 kHz against everything below, in dB."""
    power = np.abs(np.fft.rfft(audio * np.hanning(len(audio)))) ** 2
    hz = np.fft.rfftfreq(len(audio), 1 / RATE)
    return 10 * np.log10(power[(hz > 2000) & (hz < 5000)].sum() / power[(hz > 60) & (hz < 2000)].sum())


def plain_note(key, seconds=2.5, dull=2.5):
    """Dull and slow to start, as a sampled library's notes are."""
    t = np.arange(int(seconds * RATE)) / RATE
    tone = sum(np.sin(2 * np.pi * k * librosa.midi_to_hz(key) * t) / k ** dull for k in range(1, 14))
    return .2 * tone * np.minimum(1, t / .08) + 1e-4 * np.random.default_rng(key).standard_normal(len(t))


class Build(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.plain, cls.out = (os.path.join(cls.folder.name, n) for n in ("plain", "out"))
        os.mkdir(cls.plain)
        for key in (62, 67):
            sf.write(os.path.join(cls.plain, f"loud_{key}.wav"), plain_note(key), RATE)
            sf.write(os.path.join(cls.plain, f"soft_{key}.wav"), .7 * plain_note(key, dull=3.5), RATE)
        cls.run_on(SETTINGS, cls.out)
        with open(os.path.join(cls.out, "Test.sfz"), encoding="utf-8") as f:
            cls.sfz = f.read()

    @classmethod
    def run_on(cls, settings, out):
        path = os.path.join(cls.folder.name, "settings.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(settings, f)
        with contextlib.redirect_stdout(io.StringIO()):
            build.main([path, cls.plain, out])

    def read(self, name):
        return sf.read(os.path.join(self.out, "samples", name))[0]

    def rough(self, audio):
        """What sounds between the harmonics, against the harmonics."""
        power = np.abs(np.fft.rfft(audio * np.hanning(len(audio)))) ** 2
        away = np.fft.rfftfreq(len(audio), 1 / RATE) / librosa.midi_to_hz(62)
        away = np.abs(away - np.round(away))
        return 10 * np.log10(power[away > .25].sum() / power[away < .1].sum())

    def test_brighter_with_a_lifted_attack(self):
        before, after = plain_note(62), self.read("D4_plain_1.wav")
        self.assertGreater(edge(after[RATE // 4:]), edge(before[RATE // 4:]) + 1.5)
        flat = os.path.join(self.folder.name, "flat")
        self.run_on({**SETTINGS, "bite_db": 0, "punch_db": 0}, flat)
        plain, _ = sf.read(os.path.join(flat, "samples", "D4_plain_1.wav"))
        self.assertAlmostEqual(edge(plain[RATE // 4:]), edge(before[RATE // 4:]), delta=.5)
        early = slice(int(.06 * RATE), int(.09 * RATE))
        self.assertGreater(np.std(after[early]), 1.03 * np.std(plain[early]))

    def test_adds_no_crunch(self):
        before = self.rough(plain_note(62)[RATE // 3:])
        for kind in ("plain", "hard"):
            self.assertLess(self.rough(self.read(f"D4_{kind}_1.wav")[RATE // 3:]), before + 3)

    def test_grit_is_gone_when_a_note_is_held(self):
        start, held = slice(int(.1 * RATE), int(.35 * RATE)), slice(int(.8 * RATE), int(1.4 * RATE))
        for kind in ("soft", "plain", "hard"):
            clean, grit = self.read(f"D4_{kind}_1.wav"), self.read(f"grit/D4_{kind}_1.wav")
            self.assertGreater(self.rough(grit[start]), self.rough(clean[start]) + 6)
            if kind != "soft":    # the soft test note has hardly any overtones to shake: its breath is all there is
                self.assertGreater(self.rough(grit[start]), self.rough(grit[held]) + 6)

    def test_grit_doesnt_come_back_with_the_loop(self):
        for wet in ("", " Wet"):
            with open(os.path.join(self.out, f"Test Grit{wet}.sfz"), encoding="utf-8") as f:
                sfz = f.read()
            self.assertIn("default_path=samples/grit/", sfz)
            self.assertEqual("type=fverb" in sfz, bool(wet))
            regions = re.findall(r"sample=(\S+) .*loop_start=(\d+)", sfz)
            self.assertEqual(len(regions), len(re.findall("<region>", self.sfz)))
            for name, start in regions:
                self.assertTrue(os.path.exists(os.path.join(self.out, "samples", "grit", name)))
                self.assertGreater(int(start), SETTINGS["grit_clean_s"] * RATE)

    def test_hard_notes_slide_into_the_same_pitch(self):
        pitch = [librosa.hz_to_midi(librosa.yin(self.read(f"D4_{kind}_1.wav").astype("f4"), fmin=200, fmax=450, sr=RATE))
                 for kind in ("plain", "hard")]
        for curve in pitch:
            self.assertAlmostEqual(np.median(curve), 62, delta=.1)
        self.assertLess(pitch[1][:4].min(), 61.6)

    def test_each_key_and_velocity_has_one_sound(self):
        parts = self.sfz.split("<master>")[1:]
        for slurred in (False, True):
            touched = []
            for part in parts:
                if ("trigger=legato" in part) != slurred:
                    continue
                low, high = map(int, re.search(r"lovel=(\d+) hivel=(\d+)", part).groups())
                touched += range(low, high + 1)
                kind = "soft" if low < SETTINGS["soft_below"] else "hard" if low == SETTINGS["hard_from"] else "plain"
                self.assertEqual(set(re.findall(r"sample=\S+?_(\w+?)_\d", part)), {kind})
                keys = [k for a, b in re.findall(r"lokey=(\d+) hikey=(\d+)", part) for k in range(int(a), int(b) + 1)]
                self.assertEqual(sorted(keys), list(range(62 - SETTINGS["extra_keys"], 67 + SETTINGS["extra_keys"] + 1)))
            self.assertEqual(sorted(touched), list(range(128)))

    def test_tilt_goes_from_one_velocity_to_the_other(self):
        base, more = map(float, re.search(r"eq2_gain=(\S+) eq2_vel2gain=(\S+)", build.tilt(60, -3, 100, 0)).groups())
        self.assertAlmostEqual(base + more * 60 / 127, -3, delta=.02)
        self.assertAlmostEqual(base + more * 100 / 127, 0, delta=.02)

    def test_samples_have_no_offset_and_dont_clip(self):
        folder = os.path.join(self.out, "samples")
        for name in glob("*.wav", root_dir=folder) + glob("grit/*.wav", root_dir=folder):
            samples = self.read(name)
            self.assertLess(abs(samples.mean()), .002)
            self.assertLess(np.abs(samples).max(), .99)

    def test_says_when_no_file_fits(self):
        with self.assertRaisesRegex(BuildError, "No files like"):
            self.run_on({**SETTINGS, "files": ["*.flac"]}, os.path.join(self.folder.name, "none"))


if __name__ == "__main__":
    unittest.main()
