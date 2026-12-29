#!/usr/bin/env python3
"""Builds the instrument from Weresax's recordings: Sunset Sax.sfz, Sunset Sax Grit.sfz, both again as Wet, and samples/.

    build.py settings.json SAMPLES OUT

SAMPLES is a folder of WAV files, one long note each. OUT must be new or empty. settings.json says which files to use
and how far to go, and its comments explain each setting. Another sampled wind instrument works too.

Each note is tuned as a whole, looped, brightened and given a slightly stronger attack. There's no distortion, and the
pitch isn't corrected from moment to moment: both made the tone rough. The Grit version is rough on purpose, but only
where a note begins: it plays a second recording with each clean one, which holds only what the grit adds, so that the
player can turn it up with the loudness and a little at random.
"""
import argparse
import json
import os
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from glob import glob
from multiprocessing import get_context

import librosa
import numpy as np
import soundfile as sf
from scipy.ndimage import median_filter, uniform_filter1d

RATE = 44100
HOP = 256                    # 5.8 ms
FRAME = 2048
BEND = 5                     # semitones
LOUDNESS = 40                # dB that CC 11 goes over
LEVEL = -20                  # dB RMS of every sample's sustain
LOWEST, HIGHEST = 80, 1200   # Hz, to look for a note's pitch


class BuildError(Exception):
    """Something the build can't do. The message is for the person running it."""


def read(path):
    """The recording in mono."""
    audio, rate = sf.read(path, always_2d=True, dtype="float32")
    audio = audio.mean(axis=1)
    return audio if rate == RATE else librosa.resample(audio, orig_sr=rate, target_sr=RATE)


def db(x):
    return 20 * np.log10(np.maximum(x, 1e-7))


def frames(seconds):
    return max(1, round(seconds * RATE / HOP))


def note_name(key):
    return librosa.midi_to_note(key, unicode=False)


def pitch_of(job):
    piece, low, high = job
    f0, voiced, _ = librosa.pyin(piece, fmin=low, fmax=high, sr=RATE, frame_length=FRAME, hop_length=HOP)
    return np.where(voiced, librosa.hz_to_midi(f0), np.nan)


def refine(piece, pitch):
    """pyin answers in steps of 10 cents. This reads the pitch between them, from where the first harmonics' peaks are."""
    spectrum = np.abs(librosa.stft(piece, n_fft=2 * FRAME, win_length=FRAME, hop_length=HOP))[:, :len(pitch)]
    step = RATE / (2 * FRAME)
    # A weak fundamental or the last note's reverb can make pyin answer an octave, or an octave and a fifth, too low.
    # Then only every second or third of its harmonics is really there
    times = np.ones(len(pitch))
    for i in np.flatnonzero(~np.isnan(pitch)):
        tops = []
        for k in range(1, 13):
            place = k * librosa.midi_to_hz(pitch[i]) / step
            tops.append(spectrum[int(place - 2):int(place + 2) + 2, i].max(initial=1e-9))
        contrast = {m: np.mean([db(t) for k, t in enumerate(tops[:6], 1) if k % m == 0])
                    - np.mean([db(t) for k, t in enumerate(tops[:6], 1) if k % m]) for m in (2, 3)}
        if db(tops[0]) < db(max(tops[:6])) - 24 and max(contrast.values()) > 10:
            times[i] = max(contrast, key=contrast.get)    # not even a trace of the fundamental
            continue
        for m in (3, 2):
            there = [t for k, t in enumerate(tops, 1) if k % m == 0]
            missing = [t for k, t in enumerate(tops, 1) if k % m]
            if db(np.mean(missing)) < db(np.mean(there)) - 16:
                times[i] = m
                break
    pitch = pitch + 12 * np.log2(median_filter(times, 9))
    out = pitch.copy()
    for i in np.flatnonzero(~np.isnan(pitch)):
        hz, total, weight = librosa.midi_to_hz(pitch[i]), 0., 0.
        for k in range(1, 7):
            middle, around = k * hz / step, max(2, .03 * k * hz / step)
            lowest = int(middle - around)
            near = spectrum[lowest:int(middle + around) + 2, i]
            at = int(near.argmax()) if len(near) else 0
            if not 0 < at < len(near) - 1:
                continue
            left, top, right = np.log(near[at - 1:at + 2] + 1e-9)
            place = lowest + at + .5 * (left - right) / (left - 2 * top + right - 1e-9)
            strong = near[at] * k                      # a higher harmonic shows the pitch more exactly
            total, weight = total + strong * place * step / k, weight + strong
        if weight:
            out[i] = librosa.hz_to_midi(total / weight)
    return out


def sinc(audio, where, half=16):
    """Reads the audio at fractional places."""
    padded = np.concatenate([np.zeros(half), audio, np.zeros(half + 2)])
    whole = np.floor(where).astype(int)
    part = where - whole
    out = np.zeros(len(where))
    for k in range(-half + 1, half + 1):
        x = part - k
        out += padded[np.minimum(whole + k + half, len(padded) - 1)] * np.sinc(x) * np.cos(np.pi * x / 2 / half) ** 2
    return out


def loop(samples, attack, key):
    """Finds the best loop in the sustain and fades its end into its start, so that it closes without a seam.
    Returns the samples up to the loop's end, the loop's first and last sample, and how well it closes (1 is perfectly)."""
    period = RATE / librosa.midi_to_hz(key)
    first = attack + int(.02 * RATE)
    last = len(samples) - int(.03 * RATE)
    window = int(max(4 * period, .012 * RATE))
    best = (-2., 0, 0)
    room = last - first - window
    if room < 6 * period:
        return None
    for start in np.linspace(first + window, first + window + .3 * room, 12).astype(int):
        head = samples[start - window:start]
        # Compare what comes before the loop's start with what comes before each possible end
        for length in np.linspace(max(5 * period, .45 * room), .98 * (last - start), 14):
            guess = start + round(round(length / period) * period)
            near = int(period / 2) + 2
            ends = np.arange(guess - near, guess + near + 1)
            ends = ends[(ends <= last) & (ends - start > 4 * period)]
            if not len(ends):
                continue
            tails = np.lib.stride_tricks.sliding_window_view(samples, window)[ends - window]
            score = tails @ head / (np.linalg.norm(tails, axis=1) * np.linalg.norm(head) + 1e-9)
            i = int(score.argmax())
            value = float(score[i]) + .04 * min(1, (ends[i] - start) / RATE)  # a longer loop sounds less like one
            if value > best[0]:
                best = (value, int(start), int(ends[i]))
    value, start, end = best
    if end <= start:
        return None
    out = samples[:end].copy()
    fade = min(int(.06 * RATE), start - attack, (end - start) // 2)
    ramp = np.linspace(0, 1, fade)
    into, over = out[start - fade:start].copy(), out[end - fade:end]
    alike = float(np.corrcoef(into, over)[0, 1])
    # Equal loudness through the fade, whatever the two sides have in common
    power = np.sqrt(np.maximum(ramp ** 2 + (1 - ramp) ** 2 + 2 * ramp * (1 - ramp) * alike, .25))
    out[end - fade:end] = (over * (1 - ramp) + into * ramp) / power
    return out, start, end - 1, alike


def zones(keys, low, high):
    """Which keys each recorded key plays: the nearest recorded one."""
    have = sorted(keys)
    out = {k: [] for k in have}
    for key in range(low, high + 1):
        out[min(have, key=lambda k: (abs(k - key), k < key))].append(key)
    return {k: (min(v), max(v)) for k, v in out.items() if v}


def bell(audio, hz, gain, octaves):
    """A peak or a dip of `gain` dB, without shifting anything in time."""
    f = np.fft.rfftfreq(len(audio), 1 / RATE)
    curve = gain * np.exp(-.5 * (np.log2(np.maximum(f, 1) / hz) / (octaves / 2)) ** 2)
    return np.fft.irfft(np.fft.rfft(audio) * 10 ** (curve / 20), len(audio))


def scoop(audio, cents, ms):
    """The same note, sliding up into its pitch."""
    n = int(ms / 1000 * RATE)
    bend = np.zeros(len(audio) + n)
    bend[:n] = -cents * (1 - np.arange(n) / n) ** 1.5
    where = np.cumsum(2 ** (bend / 1200))
    return sinc(audio, where[where < len(audio) - 1])


def shaped(samples, attack, s, hard):
    """One note through the whole chain. Returns it and where its attack ends."""
    out = bell(samples.astype("f8"), s["bite_hz"], s["bite_db"], 1.6) if s["bite_db"] else samples.astype("f8")
    out = out * 10 ** (s["punch_db"] / 20 * np.exp(-np.arange(len(out)) / RATE / .06))
    if hard:
        out = scoop(out, s["scoop_cents"], s["scoop_ms"])
        attack += int(s["scoop_ms"] / 1000 * RATE * .5)
    out *= 10 ** (LEVEL / 20) / np.std(out[attack:attack + RATE])
    return out, attack


def equalize(audio, s, curve):
    """Filters by a curve of dB at grit_hz, without shifting anything in time."""
    f = np.fft.rfftfreq(len(audio), 1 / RATE)
    gain = np.interp(np.log(np.maximum(f, 20)), np.log(s["grit_hz"]), curve)
    gain -= 48 * np.log2(np.maximum(f, s["grit_hz"][-1]) / s["grit_hz"][-1])
    return np.fft.irfft(np.fft.rfft(audio) * 10 ** (gain / 20), len(audio))


def fading(count, s):
    """1 at a note's start, and smoothly down to 0 where it's clean."""
    t = np.arange(count) / RATE
    return .5 + .5 * np.cos(np.pi * np.clip((t - s["grit_full_s"]) / (s["grit_clean_s"] - s["grit_full_s"]), 0, 1))


def gritty(voice, attack, key, s, soft, rng):
    """What grit adds to a shaped note, to be mixed with it. All of it makes the note brighter, with a rough start, as when a
    player growls into it: above 1 kHz its loudness shakes, at a third of the note's pitch on the high notes, and
    unevenly on all of them. That and most of the breath are gone when the note has been held for grit_clean_s."""
    share = s["grit_soft_pct"] / 100 if soft else 1
    n = len(voice)
    padded = np.concatenate([voice, np.zeros(RATE // 2)])    # so that the filters don't wrap the end into the start
    out = equalize(padded, s, share * np.array(s["grit_tone_db"]))
    rough = fading(len(out), s)

    def wander(hz):
        f = np.fft.rfftfreq(len(out), 1 / RATE)
        y = np.fft.irfft(np.fft.rfft(rng.standard_normal(len(out))) * np.exp(-(f / hz) ** 2), len(out))
        return y / y.std()

    pitch = librosa.midi_to_hz(key)
    growl = np.sin(2 * np.pi * pitch / 3 * np.arange(len(out)) / RATE + .5 * wander(12)) * (1 + .4 * wander(4))
    shake = np.interp(pitch, [560, 610], [.35, 1]) * growl + .55 * wander(110)
    top = equalize(out, s, np.interp(np.log(s["grit_hz"]), np.log([250, 500, 1000, 2000]), [-60, -36, -6, 0]))
    loudness = np.sqrt(np.maximum(uniform_filter1d(out ** 2, RATE // 100), 0))
    air = equalize(rng.standard_normal(len(out)), s, s["grit_breath_db"]) * loudness
    held = s["grit_breath_held_pct"] / 100
    out += share * (s["grit"] * rough * np.clip(shake, -1.6, 1.6) * top + (held + (1 - held) * rough) * air)
    out = out[:n]
    return out * 10 ** (LEVEL / 20) / np.std(out[attack:attack + RATE]) - voice


def layer(made, key, s, soft, rng):
    """The grit to play along with a finished, looped note. Its loop is as long as the note's, so that the two stay in step
    for as long as they're held, but it starts where the growl is over, or the growl would come back with each round."""
    first, last = made["loop"]
    length, fade = last + 1 - first, int(.03 * RATE)
    later = max(0, int(s["grit_clean_s"] * RATE) + fade - first)
    end = last + 1 + later
    place = np.arange(end + RATE // 2)                       # the note as it sounds when it's held, and some more for the filters
    held = made["samples"].astype("f8")[np.where(place > last, first + (place - first) % length, place)]
    out = gritty(held, made["attack"], key, s, soft, rng)[:end]
    # The note repeats exactly, but the breath in the grit doesn't
    ramp = np.linspace(0, 1, fade)
    out[end - fade:] = out[end - fade:] * (1 - ramp) + out[end - length - fade:end - length] * ramp
    return {**made, "samples": out.astype("f4"), "loop": (first + later, end - 1)}


def make(job):
    path, s, soft = job
    audio = read(path)
    level = db(librosa.feature.rms(y=audio, frame_length=1024, hop_length=HOP)[0])
    # The note begins where it rises out of the silence
    begin = max(0, int(np.argmax(level > level.max() - 40)) * HOP - HOP)
    audio = audio[begin:begin + int(s["seconds"] * RATE)]
    pitch = pitch_of((audio, LOWEST, HIGHEST))
    if np.isnan(pitch).mean() > .5:
        return path, None, None
    exact = float(np.nanmedian(refine(audio, pitch)[frames(.3):]))
    key = round(exact)
    # Only one correction for the whole note: following the pitch from moment to moment roughens the tone
    samples = sinc(audio, np.arange(int((len(audio) - 1) / 2 ** ((key - exact) / 12))) * 2 ** ((key - exact) / 12))
    attack = int(.13 * RATE)
    out = {}
    for kind in ("soft",) if soft else ("plain", "hard"):
        voice, starts = shaped(samples, attack, s, kind == "hard")
        made = loop(voice, starts, key)
        if made is None:
            return path, None, None
        audio, first, last, closes = made
        audio = audio * min(1, .98 / np.abs(audio).max())
        out[kind] = {"samples": audio.astype("f4"), "attack": starts, "loop": (first, last), "closes": closes}
        rng = np.random.default_rng(zlib.crc32(f"{os.path.basename(path)} {kind}".encode()))
        out[kind + " grit"] = layer(out[kind], key, s, soft, rng)
    return path, key, out


def tilt(v1, db1, v2, db2):
    """A high shelf that goes from db1 at velocity v1 to db2 at v2, and on in a straight line."""
    slope = (db2 - db1) / (v2 - v1)
    return (f"eq2_type=hshelf eq2_freq=1800 eq2_bw=1 eq2_gain={db1 - slope * v1:.2f} "
            f"eq2_vel2gain={slope * 127:.2f}")


def grit_level(s, volume):
    """Settings for the grit's regions: more of it the louder the note is, by velocity and by CC 11, and a little at random."""
    points = []                                              # amp_veltrack=100 with these points sets the gain outright
    for velocity in sorted({*range(1, 128, 6), *(v for v, _ in s["grit_by_velocity"])}):
        clean = 1 - s["velocity_pct"] / 100 * (1 - (velocity / 127) ** 2)     # what amp_veltrack does to the note itself
        share = np.interp(velocity, *zip(*s["grit_by_velocity"])) / 100
        points.append(f"amp_velcurve_{velocity}={clean * share:.4f}")
    more, spread = s["grit_expression_db"], s["grit_random_db"]
    return (f"volume={volume - more - spread / 2:g} volume_oncc11={LOUDNESS + more:g} amp_random={spread:g} "
            f"amp_veltrack=100 " + " ".join(points))


def write(path, s, keys, spread, grit):
    """The instrument's two files, dry and wet, clean or with grit."""
    title = s["name"] + (" Grit" if grit else "")
    about = (["// With grit where a note begins: the louder the more, and a little different each time.",
              f"// It fades, and the growl is gone when the note has been held for {s['grit_clean_s']} s."]
             if grit else [])
    lines = [f"// {title}", *(f"// {line}" for line in s["credits"]),
             *about, f"// Velocity below {s['soft_below']}: the soft recordings. {s['hard_from']} and up: slides up into the note. CC 1: more vibrato. CC 11: loudness and brightness.",
             f"// Pitch bend: {BEND} semitones. One note at a time: a note played before the last one ends is slurred.",
             "<control>", "default_path=samples/", "set_cc1=0 set_cc11=127", "label_cc1=Vibrato label_cc11=Expression",
             "<global>", f"bend_up={BEND * 100} bend_down=-{BEND * 100}",
             "loop_mode=loop_continuous group=1 off_by=1 off_mode=time off_time=0.045 ampeg_release=0.12",
             f"amp_veltrack={s['velocity_pct']} volume_oncc11={LOUDNESS} volume=-28",
             f"lfo01_freq={s['vibrato_hz']} lfo01_pitch={s['vibrato_cents']} lfo01_pitch_oncc1={s['vibrato_more_cents']} "
             "lfo01_delay=0.15 lfo01_fade=0.35",
             "eq1_type=hshelf eq1_freq=2000 eq1_bw=1 eq1_gain=-8 eq1_gain_oncc11=8"]
    softest, hard = s["soft_below"], s["hard_from"]
    # A slurred note doesn't slide: it would start in the middle of it
    parts = [("soft", False, 0, softest - 1), ("plain", False, softest, hard - 1), ("hard", False, hard, 127),
             ("soft", True, 0, softest - 1), ("plain", True, softest, 127)]
    for kind, slurred, low, high in parts:
        loud = -28 + (s["soft_db"] if kind == "soft" else 0)
        # The loud notes get darker towards the soft ones, and the soft ones brighter towards the loud: no step between
        tone = tilt(0, 0, softest, s["soft_brighter_db"]) if kind == "soft" else \
            tilt(softest, s["loud_darker_db"], softest + 40, 0) if kind == "plain" else ""
        for layer_of, level in (("", f"volume={loud}"), (" grit", grit_level(s, loud)))[:1 + grit]:
            lines += ["<master>", ("trigger=legato ampeg_attack=0.030" if slurred else "trigger=first") + f" lovel={low} hivel={high}",
                      f"{level} {tone}".rstrip()]
            for key, (first, last) in sorted(spread[kind].items()):
                found = [v[kind + layer_of] for v in keys[key] if kind in v]
                lines.append(f"<group> lokey={first} hikey={last} pitch_keycenter={key} seq_length={len(found)}")
                for i, v in enumerate(found, 1):
                    offset = f" offset={v['attack']}" if slurred else ""
                    lines.append(f"<region> sample={'grit/' if layer_of else ''}{v['file']} seq_position={i} "
                                 f"loop_start={v['loop'][0]} loop_end={v['loop'][1]}{offset}")
    text = "\n".join(lines) + "\n"
    with open(os.path.join(path, title + ".sfz"), "w", encoding="utf-8") as f:
        f.write(text)
    with open(os.path.join(path, title + " Wet.sfz"), "w", encoding="utf-8") as f:
        f.write(text + f"<effect> bus=main type=fverb reverb_type=large_hall reverb_input=100 reverb_dry=100 "
                f"reverb_wet={s['reverb_wet']} reverb_size={s['reverb_size']} reverb_predelay=0.02 reverb_tone=80 reverb_damp=10\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("settings")
    parser.add_argument("samples")
    parser.add_argument("out")
    args = parser.parse_args(argv)
    with open(args.settings, encoding="utf-8") as f:
        s = {k: v for k, v in json.load(f).items() if not k.startswith("//")}
    jobs = [(path, s, soft) for soft, patterns in ((False, s["files"]), (True, s["soft_files"]))
            for path in sorted(p for pattern in patterns for p in glob(os.path.join(args.samples, pattern)))]
    for soft, patterns in ((False, s["files"]), (True, s["soft_files"])):
        if not any(job[2] == soft for job in jobs):
            raise BuildError(f"No files like {' or '.join(patterns)} in {args.samples}")
    if os.path.isdir(args.out) and os.listdir(args.out):
        raise BuildError(f"{args.out} isn't empty")
    os.makedirs(os.path.join(args.out, "samples", "grit"), exist_ok=True)
    keys = {}
    if len(jobs) < 3:
        answers = map(make, jobs)
    else:
        # librosa compiles pyin on its first use ever and keeps the result. Several processes doing that at once can
        # leave a broken one, so it's done once here first
        pitch_of((np.sin(np.arange(4 * FRAME) * .05).astype("f4"), LOWEST, HIGHEST))
        with ProcessPoolExecutor(min(len(jobs), os.cpu_count() or 1), mp_context=get_context("spawn")) as pool:
            answers = list(pool.map(make, jobs))
    for path, key, voices in answers:
        if voices is None:
            print(f"Left out {os.path.basename(path)}: no steady note in it")
            continue
        for name, v in voices.items():
            kind, _, grit = name.partition(" ")
            take = sum(name in other for other in keys.get(key, [])) + 1
            v["file"] = f"{note_name(key).replace('#', 's')}_{kind}_{take}.wav"
            sf.write(os.path.join(args.out, "samples", grit, v["file"]), v["samples"], RATE, subtype="PCM_24")
        keys.setdefault(key, []).append(voices)
    spread = {}
    for kind in ("soft", "plain", "hard"):
        have = [k for k, takes in keys.items() if any(kind in t for t in takes)]
        if not have:
            raise BuildError(f"None of the {'soft ' if kind == 'soft' else ''}files has a steady note in it")
        spread[kind] = zones(have, min(keys) - s["extra_keys"], max(keys) + s["extra_keys"])
    for grit in (False, True):
        write(args.out, s, keys, spread, grit)
    closes = [v["closes"] for takes in keys.values() for t in takes for v in t.values()]
    print(f"{s['name']}: {len(keys)} keys, {note_name(min(keys))} to {note_name(max(keys))}, "
          f"{len(jobs)} files. Loops close to {np.median(closes):.2f}, the worst to {min(closes):.2f}")


if __name__ == "__main__":
    try:
        main()
    except BuildError as e:
        sys.exit(str(e))
