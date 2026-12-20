# Experiments

A digest of the work between 17 and 21 December 2026. Numbers such as E47 are the numbers of the original log; comments in the code refer to them. Every figure below was measured by us unless it says otherwise.

## How results are measured

Two different questions need two kinds of numbers.

- **How good is the model?** `eval_model.py`, `jam20.py`: align a song and compare word starts with times made by hand.
- **How good is what the user sees?** `judge.py`: run the app's C++ code and count three things.
  - *Right lines*: lines shown word by word that start within one second of the truth.
  - *Wrong lines shown*: lines shown although they are more than a second off or not in the audio. This is the worst error, because the user trusts it.
  - *Words within 0.3 s*: all words whose position is known, shown or not.

| Exam | Songs | What it is |
|---|---|---|
| `fresh` | 58 | 14 JamendoLyrics songs and 44 a-cappella recordings of held-out singers and songs, put on accompaniments 2 dB louder than the voice |
| `mix8`, `mix11` | 44 | The a-cappella songs again with the accompaniment 8 and 11 dB louder |
| `slur` | 37 | Simulated strongly slurred singing |
| `mus`, `mus3`, `mus6`, `mus9` | 45 | MUSDB18 test songs with word onsets made by hand; unchanged and with the accompaniment 3, 6, 9 dB louder |
| `languages` | 91 | 26 Cantonese pieces (speech turned into singing), 45 Mandarin pieces of real singers, 20 held-out RWC songs |
| `ends` | | Times at which words stop |

The plain sets of the first four rows have 8,502 lines. The same songs occur several times in them. `judge.py` also damages songs: a piece cut out of the audio, lines of another song mixed in, the lyrics of another song. That gives another 40,594 lines.

The figures on the public release page count 8,629 and 41,935 lines, because `slur` then had three more songs. They are commercial recordings that cannot be shared, so they are left out here. The other sets are the same. `ends` and `jam` never contained them.

None of these songs was trained on. Some were used to choose thresholds, and all were looked at several times, so the results are somewhat optimistic. Acceptance rules for a new model were written down before its training started.

## Released models

First model alone → both models, same C++ code (E86).

| Exam | With line times: right lines | Wrong | Words | Without: right lines | Wrong | Words |
|---|---|---|---|---|---|---|
| fresh | 96.0 → 97.0 | 10 → 11 | 94.0 → 94.5 | 90.9 → 90.6 | 35 → 27 | 92.9 → 93.4 |
| mix8 | 91.5 → 92.2 | 9 → 8 | 84.4 → 85.0 | 81.8 → 79.1 | 50 → 29 | 82.1 → 82.7 |
| mix11 | 82.4 → 83.4 | 19 → 8 | 75.9 → 77.0 | 71.1 → 67.2 | 75 → 31 | 72.5 → 73.7 |
| slur | 94.3 → 94.5 | 10 → 8 | 91.3 → 91.3 | 89.7 → 88.4 | 30 → 24 | 89.9 → 90.4 |
| mus | 94.3 → 94.7 | 5 → 5 | 94.7 → 95.0 | 84.1 → 84.6 | 60 → 46 | 92.5 → 93.6 |
| mus3 | 92.8 → 93.0 | 6 → 13 | 92.0 → 92.6 | 78.9 → 80.5 | 85 → 53 | 89.5 → 90.7 |
| mus6 | 86.2 → 89.0 | 13 → 13 | 86.0 → 87.8 | 68.0 → 69.0 | 81 → 39 | 81.8 → 84.1 |
| mus9 | 68.0 → 71.8 | 21 → 9 | 72.5 → 76.8 | 48.1 → 51.9 | 92 → 41 | 67.7 → 72.3 |
| Cantonese | 97.4 → 99.8 | 1 → 1 | 92.2 → 96.3 | 90.8 → 92.0 | 20 → 3 | 90.5 → 95.5 |
| Mandarin | 99.6 → 99.9 | 2 → 1 | 98.2 → 98.4 | 97.3 → 96.9 | 14 → 8 | 97.8 → 98.0 |

Right lines and words are per cent, wrong lines are counts.

### Compared with published work (E63)

JamendoLyrics, 20 English songs, original mix, no line times, word onsets, averaged per song:

| | Mean error | Median error | Within 0.3 s | Separates vocals first |
|---|---|---|---|---|
| Spotify 2023, characters / phonemes ([paper](https://arxiv.org/abs/2306.07744)) | 0.15 / 0.16 s | | 92 / 93 % | no |
| AIST 2025 | 0.216 s | 0.041 s | 95.2 % | yes |
| This work, first model | 0.246 s | 0.045 s | 94.7 % | no |
| This work, the 14 songs not used to tune this model | 0.317 s | 0.046 s | 93.3 % | no |
| Qwen3-ForcedAligner-0.6B, run by us (E1) | 23.6 s | 20.1 s | 13.2 % | no |

The figures of others are from their papers and may use another version of the annotations. Our mean error is dominated by one song of repeated "aw ah aw"; without it the mean is 0.142 s. The Qwen model is made for speech with known segment times, so the last row only shows that such a model cannot be used directly for a whole song.

### Speed (E38, E87)

OnePlus 15, one thread, three songs converted to four minutes, medians: 0.89 s with one model and 1.31 s with two, from opening the audio to word times. Decoding and the spectrogram take 0.47 s of it, one 16-second step of one model 22 ms. Peak extra memory was 22 and 28 MB. Only this phone was measured.

Replacing `matmul` and `chunk` by `bmm` and slicing in the model let XNNPACK take the whole graph in one piece instead of 83: 18 % less time and 45 % less memory on a Mac, with identical output.

## What helped

| Change | Effect |
|---|---|
| Training on real songs with a phone recogniser as teacher instead of on labelled a-cappella singing alone (E9, E13) | 14 Jamendo songs: words within 0.3 s from 63.6 to 92.5 % |
| Half the model size, more singers (E22) | Same accuracy with 1.84 instead of 5 million parameters |
| Line times as a soft penalty instead of a fixed window; lines not in the audio can be skipped (E42) | With line times: right lines 93.1 → 96.4 %, wrong 1.91 → 0.62 % |
| Samples with slurred singing and vocal effects, and agreement with older models on the clean version (E41) | Better on slurred songs without losing clear ones |
| Using the output "someone is singing" to find the end of words (E47) | 14 Jamendo songs: line ends within 0.3 s from 76.4 to 88.0 %; pauses found from 59 to 86 % |
| Speech turned into singing for Cantonese (E49) | Words within 0.3 s from 88.6 to 94.9 % in the first model trained on it |
| A second model that has to agree on the position of a line (E77, E80) | Without line times: 43 % fewer wrong lines |
| Choosing the time of a word by summing over all paths inside its line (E80) | Words within 0.1 s better in every exam |
| Furigana in brackets and numbers read in Japanese lyrics (E82, E83) | Only songs that have them change; those clearly improve |

### Pronunciations do not have to be perfect (E18)

With 10 % of the characters replaced by a wrong reading, the other characters hardly suffer (94.3 → 93.4 % within 0.3 s) and the wrong ones are still right in 81 % of the cases. No reading at all is worst. Therefore Mandarin uses only the most common reading of each character, and an unknown word is guessed instead of skipped. Japanese needs a dictionary, and a table of 190,000 short entries is enough.

### Why two models

A single model is also confident where it is wrong, and no change of training or of the confidence measure fixed that (E67–E73). Two models trained on different data agree where they are right and fail in different places. The second model was never good enough to replace the first, but it is a good check. The price is listening twice and, without line times, a few right lines that are no longer shown.

## What did not help

| Attempt | Result |
|---|---|
| Using the teacher's output as hard labels per frame (E6) | Not accurate enough in time |
| Making the voice louder with signal processing before the model: centre extraction, removing drums (E58) | On 94 songs with true stems the voice gained 0.0 dB (median) and results got slightly worse. The model already hears the mono sum, in which side signals cancel |
| Averaging the weights of two models (E44, E73) | Within the noise; the second attempt failed the acceptance rules |
| A better teacher made of ZIPA and the older model on isolated vocals (E43) | The teacher was better, the student was not. This run is t9, still useful as a teacher |
| The larger tier S, 5 million parameters (E43) | At most one point better |
| Training under very loud accompaniment, next generation as a replacement (E61, E64) | More words right everywhere, but also more wrong lines shown |
| Marking "someone sings" without ever marking silence (E62) | The model forgot when words end: line ends within 0.3 s fell from 88 to 60 %. Fixed by `both_sides` in `nla/losses.py` and `--keep-voice` |
| Penalising high scores for wrong places (`--misplace`), repeated humming (`--hum`), training on the total score of a line (`--whole`) (E67–E70) | Helped on tuning songs, not on the acceptance exams |
| 8-bit storage of probabilities in the aligner (E38) | Saved 1.5 MB and cost 0.1 to 0.3 points |

## Known weaknesses

- No exam is untouched. All of them were looked at several times when models and rules were accepted or rejected, and the rule that uses two models with line times was changed after looking at mistakes in three of them. The 14 JamendoLyrics songs were used for tuning after the figures above were measured. Of the 44 a-cappella recordings in `fresh`, 15 are other versions of songs in the tuning set.
- Very loud accompaniment, especially distorted guitars in the same range as the voice.
- Long repeated humming and repeated words: they can be placed in another repetition.
- In one English song with line times, two lines start about five seconds early in both models.
- Without line times, and with loud accompaniment, the check by the second model hides some lines that were right.
- Cantonese was only tested on speech turned into singing. For Japanese there are 16 held-out RWC songs without word times, so only line starts and ends are known: the second model alone puts 95.4 % of the starts and 95.6 % of the ends within 0.3 s on 420 lines. Real Mandarin songs with hand-made word times were not available either.
- All exams are known to us by now. A fair comparison of a next model needs new songs with times made by hand.
