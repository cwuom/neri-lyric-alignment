# Training and export

## Recipes

Every released model is 1.84 million parameters (`--tier T`). The exact commands are in [scripts/train/recipes.py](../scripts/train/recipes.py); `recipes.py t13 --print` shows one without running it.

| Run | Data | Steps | Starts from | Learns from | Hours | Result |
|---|---|---|---|---|---|---|
| t3 | pack1 | 40,000 | nothing | labels, ZIPA | 0.8 | |
| t6 | pack2 | 40,000 | nothing | labels, ZIPA | 1.9 | |
| t8 | pack2 | 16,000 | t3 | labels, ZIPA, t3 and t6 | 1.1 | `nla-t-v3.pte` |
| t9 | pack2 | 24,000 | t8 | labels, ZIPA, t8 | 1.8 | |
| t13 | pack3 | 36,000 | t8 | labels, ZIPA, t8 and t9 | 2.6 | `nla-c-v3.pte` |

Hours are from the training logs on an RTX 5070 Ti (16 GB), sometimes shared with other jobs. The batch is 64 windows of 20 seconds and needs 2 to 3 GB of GPU memory. The processor is the limit, not the GPU: every data process mixes songs, and 9 to 11 of them were used. With `pack3` each needs noticeably more memory; 6 were used on 32 GB.

Extra arguments override the recipe, for example for a quick trial:

```bash
python scripts/train/recipes.py t3 --steps 200 --workers 2
```

A run writes `runs/<name>/args.json`, `log.jsonl` and `last.pt`. It is not resumable; `--init` starts a new run from existing weights.

## What the model learns

The encoder has three outputs. Only the second and one column of the third are exported.

1. Phone and start of every unit, from sources with manual times.
2. 127 IPA symbols as ZIPA defines them, from ZIPA's output on the isolated vocals. This is what alignment uses.
3. Whether someone is singing, taken from the first output. It finds the end of words.

| Option | Meaning |
|---|---|
| `--real` | Share of samples from real songs; the others put a-cappella singing on accompaniments |
| `--kd` | Weight of learning from ZIPA |
| `--init`, `--keep`, `--keep-weight` | Start from older weights; also agree with older models that hear the clean version of the sample |
| `--keep-vocals`, `--keep-zipa`, `--keep-voice` | The older models also hear the isolated vocals; share of ZIPA in the combined opinion; learn "someone is singing" from them where there are no labels |
| `--new-weight` | Extra weight for sources the older models do not know, such as Cantonese |
| `--effects`, `--club`, `--slur`, `--harsh` | Share of samples with processed vocals; effects of rap and electronic music; slurred singing; shouted singing |
| `--loud`, `--rock` | Share of samples with accompaniment 4 to 12 dB louder than the vocals; share of rock and metal among random accompaniments |
| `--spectrum` | An extra output guesses the spectrogram of the isolated vocals. It is used in training only |
| `--hum`, `--misplace`, `--whole`, `--rest` | Tried and not used in the released models, see [experiments.md](experiments.md) |

Log values: `ce` phones, `onset` starts, `kd` distance to ZIPA, `keep` distance to the older models, `spec` spectrogram, `voice` singing or not. `val_hit` is the share of sung frames where the first symbol equals ZIPA's; `_loud` is the same under loud accompaniment. `wait` is the share of time spent waiting for data: above about 0.3, add data processes.

## Evaluation

```bash
python scripts/eval/eval_model.py runs/t8/last.pt --split test --head ctc --star 1   # 14 songs, Python aligner
python scripts/eval/run_exams.py runs/t8/last.pt exams/t8           # all exams, model outputs only
python scripts/eval/run_exams.py runs/t13/last.pt exams/t13
python scripts/eval/judge.py exams/t8 exams/t13                     # app rules: lines shown, lines wrong, words
python scripts/eval/jam20.py exams/t8/jam                           # 20 English songs without line times
python scripts/eval/word_ends.py exams/t8/ends                      # when words end
```

`run_exams.py` needs `data/pack1` and `data/pack3`, because the exams use singers held out of them. `judge.py` uses the same C++ code as the app.

## Export

```bash
pip install -e ".[export]"
python scripts/export/export.py runs/t8/last.pt --out export/nla-t.pte
```

The result is an [ExecuTorch](https://github.com/pytorch/executorch) program for XNNPACK: input `[1, 80, 2000]`, the log mel spectrogram of 20 seconds; output `[1, 1000, 128]`, 50 frames per second. Linear layers are 8 bit. Exported with executorch 1.6.0 and torchao 0.18.0, the file runs on runtime 1.5.1 on the phone. With these versions, the released checkpoints give exactly the published files.

`scripts/align_song.py` accepts the exported files and also `.pt` checkpoints.

## Pronunciation table

The phone looks up pronunciations in one file. To build it:

```bash
pip install -e ".[data]"
python -c "import unidic_lite; print(unidic_lite.DICDIR)"           # sys.dic is in this folder
python scripts/export/dump_pron.py build/pron_src.json
python scripts/export/pack_pron.py build/pron_src.json <sys.dic> export/lyric_pron.bin
python scripts/data/get_ja_yue.py data/raw rime
python scripts/export/yue_table.py build/yue.json
python scripts/export/yue_table.py join export/lyric_pron.bin build/yue.json export/nla-pron.bin
```

This gives exactly the published `nla-pron-v3.bin` with the package versions of December 2026: pypinyin, cmudict, unidic-lite and ToJyutping. `check_pron.py` compares the C++ lookup with a Python version of the same rules. Lines with digits in Japanese lyrics differ on purpose: only the C++ code reads numbers.

## Using the C++ code in another app

```bash
cmake -S native -B build/native && cmake --build build/native
```

`native/lyricalign/` has no dependency besides the FFT next to it. `native/shim.cc` is the small C interface the Python code uses and shows the order of the calls. Feed the model with the spectrogram of `neri_lyricalign_mel.cpp`, not with one from another library: windows, filters and scaling have to match the training.
