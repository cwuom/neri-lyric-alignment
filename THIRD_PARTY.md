# Third-party code, data and models

Nothing listed here is included in the repository. Read the original terms before using a source; the notes below are a summary, not legal advice.

## Data used to train the released models

| Source | Used for | Licence or terms |
|---|---|---|
| [GTSinger](https://github.com/AaronZ345/GTSinger) | Labelled singing in Chinese, English, Japanese; spoken versions | CC BY-NC-SA 4.0 |
| [M4Singer](https://github.com/M4Singer/M4Singer) | Labelled Mandarin singing | CC BY-NC-SA 4.0 |
| [Free Music Archive dataset](https://github.com/mdeff/fma) | Real songs | Per track. `select_fma.py` only keeps CC0, public domain and CC BY |
| [RWC Popular Music](https://zenodo.org/records/18656623) and its [annotations](https://github.com/rwc-music/rwc-annotations-archive) | Real Japanese and English songs | CC BY-NC 4.0 |
| [御丹宮くるみ歌声データベース](https://onikuru.info/db-download/) | Japanese singing | Own terms |
| [おふとんP 歌声DB](https://sites.google.com/view/oftn-utagoedb/) | Japanese singing | Own terms. Its author asks to be contacted before a voice model made from it is published; the models here cannot produce sound |
| [Common Voice](https://commonvoice.mozilla.org/), Cantonese | Cantonese speech | CC0 1.0 |
| [The Zoeng Jyut Gaai Story-telling Speech Dataset](https://huggingface.co/datasets/CanCLID/zoengjyutgaai) | Cantonese speech | CC0 1.0 |
| [words.hk speech](https://huggingface.co/datasets/AlienKevin/wordshk_cantonese_speech) | Cantonese speech | CC BY 4.0 |
| [CSD](https://doi.org/10.5281/zenodo.4916302), English part | Labelled singing | CC BY-NC-SA 4.0 |
| [Lem singing corpus](https://huggingface.co/datasets/wik-wav/lem-singing-corpus) by wik_wav, English part | Labelled singing | CC BY 4.0. Do not present a model as the character Lem |
| [MUSDB18-HQ](https://doi.org/10.5281/zenodo.3338373), training part | Real songs with true stems | Non-commercial, educational use |
| [Lyrics for MUSDB18](https://zenodo.org/records/3989267) | Section times of those songs | CC BY-NC-SA 4.0, research |
| Songs generated with [ACE-Step 1.5](https://github.com/ace-step/ACE-Step-1.5) | Whole songs with known lyrics | MIT (model). The lyrics were written by a language model |

One source that had been used in earlier experiments, SONICS, was removed before the second model was trained, because its terms do not allow training other models with it. Its loader is not part of this repository.

## Data used for evaluation only

| Source | Licence |
|---|---|
| [JamendoLyrics](https://huggingface.co/datasets/jamendolyrics/jamendolyrics), English | Per song, all Creative Commons |
| [Word onsets for the MUSDB18 test set](https://zenodo.org/records/15547046) | MIT |

## Models

| Model | Used for | Licence |
|---|---|---|
| [ZIPA-CR small, 500k steps](https://huggingface.co/anyspeech/zipa-small-crctc-500k) | Teacher | CC BY 4.0 |
| [Mel-Band RoFormer Duality](https://huggingface.co/Aname-Tommy/Mel-Band-Roformer_Duality) | Separating vocals of the training songs | Apache-2.0 |
| [ACE-Step 1.5](https://huggingface.co/ACE-Step/Ace-Step1.5) | Generating training songs | MIT |

## Sources of the pronunciation table

[pypinyin](https://github.com/mozillazg/python-pinyin) and pinyin-data (MIT), [CMUdict](https://github.com/cmusphinx/cmudict) (BSD-style), [UniDic](https://clrd.ninjal.ac.jp/unidic/) through unidic-lite (BSD-3-Clause), [ToJyutping](https://github.com/CanCLID/ToJyutping) (BSD-2-Clause), the word list of [rime-cantonese](https://github.com/rime/rime-cantonese) (CC BY 4.0, shortened and converted). When you distribute a table, include their notices; `nla-NOTICE.txt` in the [public release](https://github.com/cwuom/NeriPlayer/releases/tag/lyric-alignment-v3) has the full texts.

## Publishing a model trained with this code

- GTSinger, M4Singer, CSD and the MUSDB18 lyrics make the weights CC BY-NC-SA 4.0: share alike, no commercial use.
- List the FMA and MUSDB18 tracks used with artist, title and licence. `nla-v3-training-data.csv` in the public release shows the form.
- Do not redistribute audio, separated vocals or labels made from restricted sources.
