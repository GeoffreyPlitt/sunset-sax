# Sunset Sax

A free alto sax for SFZ players: bright, punchy and clean, for solos and lead lines. It's made from [Weresax](https://github.com/sfzinstruments/karoryfer.weresax) by Karoryfer Samples, and like Weresax it's in the public domain.

## Listen

One phrase played softly, normally and hard, then a line from the softest note to the loudest. Also as an [mp3](demo/soft-to-loud.mp3).

https://github.com/user-attachments/assets/928f9985-9d43-4bd3-82c5-36702d34bb3c

## Install

1. Press **Code › Download ZIP** and unpack it, or clone this repo.
2. Open one of these in an SFZ player such as [sfizz](https://sfztools.github.io/sfizz/), and keep `samples/` beside it:
   - `Sunset Sax.sfz`: dry.
   - `Sunset Sax Wet.sfz`: with a hall reverb.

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

## What's different from Weresax

- Only the condenser microphone's recordings are used.
- Each note is tuned, trimmed to 4.5 seconds at most and looped, so you can hold it as long as you like.
- A wide 8 dB boost around 3 kHz makes it brighter, and the attack is up to 2.5 dB stronger.
- Soft and loud notes are matched in level and brightness where they meet.
- The mapping and the controls are new.

There's no distortion or compression in it.

## Build it yourself

[build/settings.json](build/settings.json) has every amount, with comments. With [uv](https://docs.astral.sh/uv/):

```sh
git clone --depth 1 https://github.com/sfzinstruments/karoryfer.weresax
uv run --no-project --python 3.11 --with-requirements build/requirements.txt \
  python build/build.py build/settings.json karoryfer.weresax/Samples/alto out
```

It takes a minute or two. `build/test_build.py` has the tests.

## License

[CC0 1.0](LICENSE), for the samples, the instrument and the code. Use it for anything, also commercially. No credit is needed, but the recordings are Karoryfer Samples' work, and they'd surely like a mention.
