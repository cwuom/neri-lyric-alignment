# Data

Everything here has to be downloaded by you. Read the terms of each source first; [THIRD_PARTY.md](../THIRD_PARTY.md) lists them.

All paths are relative to the root of the repository. `data/` may be a link to another disk. Set `PYTHONUTF8=1` on Windows.

| Folder | Content |
|---|---|
| `data/fma`, `data/gtsinger`, `data/m4singer.zip`, `data/musdb18hq`, `data/raw/<source>` | Downloads |
| `data/fma/vocals`, `data/rwc/vocals`, `data/ace/vocals` | Vocals you separated |
| `data/pack1`, `data/pack2`, `data/pack3` | Packed training data, 23, 66 and 84 GB. Files that are the same in two of them are hard links |
| `models/zipa-small` | The teacher |

You do not need everything. `pack1` already gives a model that works; with `pack2` you get the first released model. `pack3` adds Cantonese and more Japanese and is only used by the second model.

## Sources

| Source | Needed for | Size | Used |
|---|---|---|---|
| FMA, 30-second clips | pack1 | about 8 GB out of a 100 GB archive | 8,289 tracks, 67 h |
| GTSinger | pack1 | 22 GB | 36 h, Chinese, English, Japanese |
| M4Singer | pack1 | 8.8 GB | 30 h, Mandarin |
| FMA, whole songs | pack2 | part of a 944 GB archive | 4,182 of the same tracks, the parts with vocals, 164 h |
| GTSinger, spoken versions | pack2 | included above | fast vocals, 35 h with time-stretched singing |
| Common Voice, zoengjyutgaai, words.hk | pack3 | 9.7 GB | 45 h, Cantonese speech |
| くるみ, おふとんP | pack3 | 2.2 GB | 2 h, Japanese singing |
| RWC Popular Music | pack3 | 4.1 GB | 100 songs, 6.7 h |
| CSD, English part | pack3 | 1.9 GB | 2.1 h |
| Lem, English part | pack3 | 3 GB | 2.7 h |
| MUSDB18-HQ, training part, with lyrics | pack3 | 23 GB | 88 songs, 5.2 h |
| Songs generated with ACE-Step 1.5 | pack3 | 6.3 GB of models, 11 GB of songs | 722 songs, 28 h |
| JamendoLyrics, English; MUSDB18 test part | evaluation | 0.1 GB | 20 and 45 songs |

## Downloads

### Teacher

```bash
python scripts/data/get_hf.py anyspeech/zipa-small-crctc-500k models/zipa-small --ends model.fp16.onnx tokens.txt
```

### FMA

Only tracks whose licence is CC0, public domain or CC BY are taken, and only those files are pulled out of the remote archives.

```bash
python scripts/data/fetch.py get https://os.unil.cloud.switch.ch/fma/fma_metadata.zip data/fma/fma_metadata.zip
python -m zipfile -e data/fma/fma_metadata.zip data/fma      # unzip tools of the system may not support its compression
python scripts/data/select_fma.py --zip fma_large --name clips
python scripts/data/fetch.py zip-get https://os.unil.cloud.switch.ch/fma/fma_large.zip --members data/fma/clips_members.txt --out data/fma/clips --strip 1
python scripts/data/select_fma.py --zip fma_full --name full
python scripts/data/fetch.py zip-get https://os.unil.cloud.switch.ch/fma/fma_full.zip --members data/fma/full_members.txt --out data/fma/full --strip 1
```

Now separate the vocals (next section), then write the manifests:

```bash
python scripts/data/collect_vocals.py clips
python scripts/data/collect_vocals.py full
```

`select_fma.py` finds 8,352 clips and 8,223 whole songs. The released models used fewer, 8,289 and 4,182, because not all were downloaded and separated. The list is `nla-v3-training-data.csv` in the [public release](https://github.com/cwuom/NeriPlayer/releases/tag/lyric-alignment-v3).

### GTSinger and M4Singer

```bash
python scripts/data/get_hf.py datasets/GTSinger/GTSinger data/gtsinger --path processed --ends .json
python scripts/data/get_gts.py
python scripts/data/get_gts.py --verify 200
python scripts/data/get_speech.py
python scripts/data/get_m4singer.py
```

### Cantonese, Japanese and RWC

```bash
python scripts/data/get_ja_yue.py                    # all into data/raw; add "data/raw rwc rime" to fetch only some
```

### CSD, Lem, MUSDB18

```bash
python scripts/data/get_parts.py https://zenodo.org/records/4916302/files/CSD.zip data/raw/csd/CSD.zip 1851131390 74d121dd8706fded26a15526a379f7a2
python scripts/data/get_hf.py datasets/wik-wav/lem-singing-corpus data/raw/lem --path utau
```

Put [MUSDB18-HQ](https://doi.org/10.5281/zenodo.3338373) in `data/musdb18hq` with its folders `train` and `test`. For the lyrics make one folder with

- `word/`: the `*_align.csv` files with word onsets, [Zenodo 15547046](https://zenodo.org/records/15547046),
- `x/`: the `*.txt` files with sections and lyrics, [Zenodo 3989267](https://zenodo.org/records/3989267),
- `tracklist.csv`: the genres, from the [SigSep website](https://raw.githubusercontent.com/sigsep/website/master/content/datasets/assets/tracklist.csv),

and run `python scripts/data/make_musdb.py <that folder>`.

### Generated songs

[assets/ace_songs.jsonl](../assets/ace_songs.jsonl) is the list that was used: 748 songs with style, lyrics, length and random seed, in Mandarin, Cantonese, Japanese and English. The 336 different lyrics were written by a language model for this purpose. 722 of the songs went into the training data.

```bash
pip install -e ".[ace]"
python scripts/data/get_hf.py ACE-Step/Ace-Step1.5 data/raw/ace
python scripts/data/gen_ace.py assets/ace_songs.jsonl
```

`ace_list.py` builds such a list from your own lyrics.

### Evaluation

```bash
python scripts/data/get_hf.py datasets/jamendolyrics/jamendolyrics data/jamendo --path subsets/en
python scripts/data/make_testset.py
```

## Separating vocals

The models listen to the mix, but the teacher needs the vocals alone. Any separation model can be used; this repository does not contain one. The scripts only expect files of this form: FLAC, 44.1 kHz, the same length as the song.

| List of songs | Input | Vocals go to |
|---|---|---|
| `data/fma/clips_sources.jsonl`, `data/fma/full_sources.jsonl` | `src`, relative to `data/fma` | `data/fma/vocals/<id>.vocals.flac` |
| `data/rwc/sources.jsonl` (written by `pack_rwc.py list`) | `src`, relative to `data/rwc` | `data/rwc/vocals/<id>.vocals.flac` |
| `data/ace/list.jsonl` | `data/ace/<name>.flac` | `data/ace/vocals/<name>.vocals.flac` |
| `data/testset.json`, for the `slur` exam only, the 6 songs with `"split": "dev"` | `audio`, relative to `data` | `data/vocals/<id>.vocals.flac` |

An id such as `fma/000002` contains a folder. FMA and RWC were separated with [Mel-Band RoFormer Duality](https://huggingface.co/Aname-Tommy/Mel-Band-Roformer_Duality), run with [Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training); the generated songs with a smaller model derived from it. MUSDB18 comes with true stems, and the a-cappella sources need nothing.

## Packing

```bash
python scripts/data/prepare.py pack1 --dry-run       # show the steps
python scripts/data/prepare.py pack1
python scripts/data/prepare.py pack2
python scripts/data/prepare.py pack3                 # needs runs/t8/last.pt; stops at RWC and ACE until their vocals are there
```

Finished steps are skipped, so a run can be repeated after an interruption. The teacher runs on the GPU for the larger sources and needs `onnxruntime-gpu`. Its CUDA version often differs from the one of PyTorch; if so, install it in an environment of its own together with `numpy`, `numba`, `soundfile`, `soxr`, `kaldi-native-fbank` and PyTorch for the CPU, and point `NLA_ORT_PYTHON` at that interpreter.

Before training, look at a batch:

```bash
NLA_PACK=data/pack1 python scripts/data/check_pack.py
python scripts/data/check_sampler.py data/pack1
```

### Format

For every source `<s>`:

| File | Content |
|---|---|
| `<s>.i16` | All audio one after another, 16 kHz mono, 16 bit. Real songs have two files, `<s>_voc.i16` and `<s>_inst.i16` |
| `<s>.json` | One entry per segment: `off` and `n` in samples, singer, song, language, split, and where known `ph` (phone, start, end) and `words` |
| `<s>_t.u8`, `<s>_t.npz` | Teacher output, 50 frames per second: the four most likely symbols and their probabilities, 8 bytes per frame |
| `<s>_ok.npy` | Which segments have labels the teacher agrees with |
| `<s>.npz` | Index for quick sampling, made by the first run |

Training reads these files memory-mapped. Samples are mixed on the fly in separate processes: singing is arranged into lines, put on a random accompaniment at a random level, and processed with effects.

## Problems found in the data

These are handled by the scripts and explain some of their steps.

- **GTSinger, Japanese:** long notes are often cut after a fraction of a second and the rest is marked as breath. `fix_held.py` extends the phone as long as there is pitch.
- **GTSinger, Japanese:** about a third of the segments do not match what is sung. `clean_labels.py` drops their labels and keeps the audio for learning from the teacher.
- **Separated vocals** can lack quiet breaths. Silence in them is therefore not taught as "nobody sings". A sample that has no such mark at all also does not teach "someone sings"; otherwise the model forgets when words end.
- **Generated songs** skip, repeat and change lyrics. Only lines that fit what the teacher hears are used as lyrics.
- **RWC** has no word times. Its lyrics only guide the teacher where they fit; its marks for "someone is singing" were made by people and are used as they are.
- **CSD** does not document its phone symbols. They were worked out from lines in which syllables and words match one to one: `ao` is the vowel of *one* and *up*, `oo` that of *for* and *dog*, `eo` the weak vowel of *the*, `er` that of *her*.
