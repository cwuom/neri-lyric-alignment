# Neri Lyric Alignment

Audio + the lyrics you already have → the time of every word. In Chinese, Cantonese and Japanese, of every character.

This is the research code behind "Generate Word-Timed Lyrics" in [NeriPlayer](https://github.com/cwuom/NeriPlayer): data preparation, training, evaluation, export, and the C++ aligner that runs on the phone. It does not transcribe lyrics, and it listens to the original mix: no vocal separation is needed when aligning.

- **Small:** two models of 1.84 million parameters, 2.3 MB each after 8-bit quantisation. The second one only checks the first.
- **Fast:** on a OnePlus 15, a four-minute song takes 1.3 s from opening the audio to word times (one thread).
- **Works without line times:** plain lyrics are aligned to the whole song at once.
- **Knows when it does not know:** lines it is not sure about are not shown word by word.

## Results

20 English songs of JamendoLyrics, original mix, no line times, word onsets, averaged per song:

| | Mean error | Median error | Within 0.3 s |
|---|---|---|---|
| First model alone, all 20 songs | 0.246 s | 0.045 s | 94.7 % |
| First model alone, the 14 songs not used to tune it | 0.317 s | 0.046 s | 93.3 % |

The other 6 songs were used for tuning. The 14 songs were looked at in many experiments, and were used for tuning themselves after this was measured, so they are not an untouched test set.

With the rules of the app, on 8,502 lines (first model alone → both models, see [docs/experiments.md](docs/experiments.md)):

| Lyrics | Lines correctly word-timed | Wrong lines shown | Words within 0.3 s |
|---|---|---|---|
| With rough line times | 88.5 % → 89.8 % | 93 → 75 | 86.6 % → 87.8 % |
| No times at all | 77.1 % → 77.0 % | 508 → 290 | 83.9 % → 85.4 % |

## Align a song

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[run]"
mkdir -p release && cd release
for f in nla-t-v3.pte nla-c-v3.pte nla-pron-v3.bin; do
  curl -LO https://github.com/cwuom/NeriPlayer/releases/download/lyric-alignment-v3/$f
done
cd ..
python scripts/align_song.py song.flac lyrics.lrc -o song.ttml
```

`lyrics.lrc` may have times that are only roughly right, or be plain text without any. The output is TTML, LRC with a time before every word, or JSON with confidences. Python 3.11 or newer is needed. The C++ code is compiled on first use and needs a C++17 compiler (`CXX` selects it; on Windows use clang or MinGW, MSVC is not supported by the Python side).

## How it works

```
audio ─ 16 kHz mono ─ 80-band log mel, 100 frames/s ─┬─ model 1 ─┐   20 s windows, 50 frames/s out:
                                                     └─ model 2 ─┤   127 IPA symbols + "someone is singing"
lyrics ─ language per line ─ pronunciation table ─ symbols ──────┴─ C++ aligner ─ word times + confidence
```

1. **Model** ([nla/model.py](nla/model.py)): a small convolution + attention encoder trained directly on mixes. It outputs IPA symbols, so one model serves every language.
2. **Training targets**: [ZIPA](https://github.com/lingjzhu/zipa), a 64-million-parameter phone recogniser, listens to the isolated vocals; the small model has to say the same while hearing the whole mix. Singing data with manual phone times is added, put on top of other songs' accompaniments while training.
3. **Pronunciation** ([native/lyricalign/neri_lyricalign_pron.cpp](native/lyricalign/neri_lyricalign_pron.cpp)): a 4 MB table for Mandarin, Cantonese, English and Japanese, including readings written in brackets and numbers.
4. **Alignment** ([native/lyricalign/neri_lyricalign_song.cpp](native/lyricalign/neri_lyricalign_song.cpp)): finds the global offset of the line times, places all lines at once, lets lines be skipped that are not in the audio, decides per line whether it can be trusted, and finds where the last sound of each word stops.
5. **Second opinion**: without line times, a line is only shown word by word where both models put it in the same place.

## Reproduce the training

```bash
pip install -e ".[data,export,test]"
python -m pytest                                     # needs no data
# download the data and separate the vocals first: docs/data.md
python scripts/data/prepare.py pack1                 # packed training data, one folder per stage
python scripts/train/recipes.py t3
python scripts/data/prepare.py pack2
python scripts/train/recipes.py t6
python scripts/train/recipes.py t8                   # the first released model
python scripts/train/recipes.py t9
python scripts/data/prepare.py pack3
python scripts/train/recipes.py t13                  # the second one
python scripts/export/export.py runs/t8/last.pt --out export/nla-t.pte
python scripts/eval/run_exams.py runs/t8/last.pt exams/t8 && python scripts/eval/run_exams.py runs/t13/last.pt exams/t13
python scripts/eval/judge.py exams/t8 exams/t13      # the second table above
```

| Document | Content |
|---|---|
| [docs/data.md](docs/data.md) | Every data source with size, licence, command and target folder; how to separate vocals; the packed format |
| [docs/training.md](docs/training.md) | The recipes, what each option does, time and memory, export, pronunciation table |
| [docs/experiments.md](docs/experiments.md) | How results are measured, what was tried, what did not work, known weaknesses |
| [THIRD_PARTY.md](THIRD_PARTY.md) | Licences of code, data and models |

| Folder | Content |
|---|---|
| `nla/` | The package: model, phones and pronunciations, synthesis of training samples, losses, Python aligners, binding of the C++ code |
| `scripts/data/`, `scripts/train/`, `scripts/eval/`, `scripts/export/` | Command-line programs; every file starts with its usage |
| `native/` | The C++ code of the app, unchanged except for English comments, plus a small C interface |
| `tests/` | Checks that run without data |

## What to expect

- The exports of the released checkpoints made with this code are byte-for-byte the published `.pte` files, and the evaluation scripts give the published numbers on the stored model outputs. Forty training steps of t3, t8 and t13 with this code differ from the original code by no more than two runs of the original code differ from each other. The whole training has **not** been repeated from scratch with this tidied version.
- Retraining gives a model of about the same quality, not the same numbers: sampling order depends on the timing of the data processes.
- No training data, separated vocals or checkpoints are included. Most sources have to be requested or downloaded from their owners.
- Training was done on one Windows PC with an RTX 5070 Ti (16 GB), inference and export on macOS. Linux has not been tried.
- Cantonese was tested on speech turned into singing, not on real songs. Korean is not supported.

## Use of AI tools

Most of the code, the experiment scripts, the analysis of the results and the documentation were written by Claude (Anthropic), used through Claude Code and directed by cwuom, who set the goals and limits, decided which data may be used, tried the models on a phone with real songs, reported where they failed, and decided what was released.

GPT-6.3 Astra (OpenAI) gave advice on the algorithm and the training, judged short clips in blind listening checks, gave word times for Japanese songs as a cross-check, and wrote the lyrics of the 722 generated training songs. Advice was measured before it was used.

Nobody outside the project has repeated the results yet.

## Cite

See [CITATION.cff](CITATION.cff), or "Cite this repository" on GitHub.

## Licence

The code is licensed under [GPL-3.0](LICENSE). The files in `native/` come from NeriPlayer, where they are also offered under the NeriPlayer Native Attribution License; see `modules/native/src/main/cpp/README.md` in that repository.

The released models are CC BY-NC-SA 4.0 because of their training data and may not be used commercially. The same applies to models you train with these recipes. If you publish one, credit the sources in [THIRD_PARTY.md](THIRD_PARTY.md).
