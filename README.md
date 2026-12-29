# Sunset Sax

A free alto sax for SFZ players, for solos and lead lines: bright, punchy and clean, or with some grit. It's made from [Weresax](https://github.com/sfzinstruments/karoryfer.weresax) by Karoryfer Samples, and like Weresax it's in the public domain.

## Listen

One phrase played softly, normally and hard, then a line from the softest note to the loudest. Also as an [mp3](demo/soft-to-loud.mp3).

https://github.com/user-attachments/assets/928f9985-9d43-4bd3-82c5-36702d34bb3c

The four versions, one after the other: clean, grit, clean with reverb, grit with reverb. [mp3](demo/four-versions.mp3)

## Install

1. Press **Code › Download ZIP** and unpack it, or clone this repo.
2. Open one of these in an SFZ player such as [sfizz](https://sfztools.github.io/sfizz/), and keep `samples/` beside it:

   | | Dry | With a hall reverb |
   |---|---|---|
   | **Clean** | `Sunset Sax.sfz` | `Sunset Sax Wet.sfz` |
   | **Grit** | `Sunset Sax Grit.sfz` | `Sunset Sax Grit Wet.sfz` |

It was made and tested with sfizz. Other players may treat the reverb, the brightness or the vibrato differently.

## Play

It plays one note at a time. A note that you play before letting go of the last one is slurred.

| Do this | Get this |
|---|---|
| Velocity 1–59 | The soft recordings |
| Velocity 60–111 | The loud recordings |
| Velocity 112–127 | The loud recordings, sliding up into the note |
| Mod wheel (CC 1) | Vibrato |
| Expression (CC 11) | Loudness, and with it brightness. Full until you move it |
| Pitch bend | 5 semitones up and down |

**Range:** C#3 to G#5 is recorded, two takes per key that alternate, soft and loud. Five more keys at each end are stretched from the nearest recording. (C4 is middle C, MIDI note 60.)

## Grit

The Grit versions are brighter, with a growl and some breath where each note begins. How much depends on how loud you play:

- **Harder notes get more:** hardly any when you play softly, and the most at velocity 127.
- **Expression (CC 11) turns it down too,** faster than the note itself.
- **No two notes are quite the same:** each gets a slightly random amount, within 6 dB.

It fades as you hold the note: half of the growl is gone after 0.45 seconds and all of it after 0.75, so long notes ring out clean. A slurred note gets its own grit too, but bending a held note doesn't start it again.

In these versions each note plays two recordings: the clean one, and one in `samples/grit/` with only what the grit adds. So they need two voices per note. To change the amounts, edit `amp_velcurve`, `volume_oncc11` and `amp_random` in the SFZ file, or `build/settings.json`.

Everything else plays the same, so you can swap one version for another.

## What's different from Weresax

- Only the condenser microphone's recordings are used.
- Each note is tuned, trimmed to 4.5 seconds at most and looped, so you can hold it as long as you like.
- A wide 8 dB boost around 3 kHz makes it brighter, and the attack is up to 2.5 dB stronger.
- Soft and loud notes are matched in level and brightness where they meet.
- The mapping and the controls are new.

There's no distortion or compression in it, in the Grit versions either: their growl is a fast shake in the loudness of the higher overtones.

## Build it yourself

[build/settings.json](build/settings.json) has every amount, with comments. With [uv](https://docs.astral.sh/uv/):

```sh
git clone --depth 1 https://github.com/sfzinstruments/karoryfer.weresax
uv run --no-project --python 3.11 --with-requirements build/requirements.txt \
  python build/build.py build/settings.json karoryfer.weresax/Samples/alto out
```

It takes about two minutes. `build/test_build.py` has the tests.

## License

[CC0 1.0](LICENSE), for the samples, the instrument and the code. Use it for anything, also commercially. No credit is needed, but the recordings are Karoryfer Samples' work, and they'd surely like a mention.
