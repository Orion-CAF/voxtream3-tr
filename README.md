# voxtream3-tr

Orion CAF's Turkish fine-tuning recipe for VoXtream3. This repository contains the Colab training notebook and the scripts that prepare Turkish Common Voice clips, build the training stores, and launch the fine-tuning run. The checkpoint and NVIDIA GPU inference instructions are on [Hugging Face](https://huggingface.co/OrionCAF/voxtream3-tr-release).

[Open the training notebook in Colab](https://colab.research.google.com/github/Orion-CAF/voxtream3-tr/blob/main/train-common-voice-tr.ipynb)

## Training setup

| Setting | Released checkpoint |
|---|---|
| Hardware | One NVIDIA Tesla T4 |
| Base checkpoint | `herimor/voxtream3` at `85b52c66842b2b6547455be1c258a25d306b09b4` |
| VoXtream source | `17e65c9e44952b86c2cc0050dcc3b596f256bedd` |
| Word and phoneme alignment tools | `PalabraAI/forced-aligners-bench` at `53eebdf3ecaa4987fe05635ea4bb81a2080e1126` |
| Training | 1,200 steps, batch size 1, learning rate 5 × 10⁻⁵, FP32 on the T4 |
| Updated parameters | About 286 million, with selected acoustic layers frozen |
| Prepared audio | 12.96 hours scripted and 0.09 hours spontaneous |
| Export | BF16 Safetensors, model configuration and phoneme vocabulary |

The notebook pins the model, upstream code and core runtime dependencies. Turkish is set as the training language, with 10% language dropout. The training configuration masks acoustic prompts, and the trainer disables speaker embeddings. The recipe fine-tunes the selected base weights directly.

## Reproduce the run

1. Open [the notebook](https://github.com/Orion-CAF/voxtream3-tr/blob/main/train-common-voice-tr.ipynb) in Colab or open it in VS Code and select a T4 kernel through the Google Colab extension. The notebook installs its runtime dependencies in Colab.
2. Sign in to Mozilla Data Collective and accept the terms on the [Scripted 28.0 Turkish](https://mozilladatacollective.com/datasets/cmxnvw4ra00cp06mnuu2euox1) and [Spontaneous 6.0 Turkish](https://mozilladatacollective.com/datasets/cmxnwepgw00dh07o027i9mae9) release pages.
3. Add your MDC API key as `MDC_API_KEY` in Colab Secrets. For separate keys, use `MDC_SCRIPTED_API_KEY` and `MDC_SPONTANEOUS_API_KEY`. When a key is missing, the download cell offers a masked entry.
4. Run the numbered notebook sections in order. `MODE = "full"` uses up to 18,000 scripted clips and 1,200 training steps. `MODE = "smoke"` uses up to 512 scripted clips and 12 steps.
5. Download `model.safetensors`, `config.json`, and `phoneme_vocab.json` from the exported model folder. The notebook writes each run to a timestamped directory under `/content/voxtream-common-voice/`. Its last section generates three 24 kHz Turkish synthesis samples using held-out text.

## Data preparation

1. [Select clips and create a local manifest](scripts/prepare_common_voice.py). Shuffle validated scripted clips with seed 42 after excluding official development and test speakers and matching transcripts. Keep spontaneous clips with an approved transcript, outside its development and test splits.
2. Extract only the selected MP3s from the archives. The manifest keeps clip paths, Turkish text and the fields the training pipeline needs.
3. Run VoXtream's utterance pipeline to align words and Turkish phonemes and encode the audio with Mimi. Merge the processed shards after each source.
4. Apply transcript and alignment filters. [Register the two sources](scripts/register_common_voice_sources.py) with the upstream multilingual pipeline, build the stores with the base phoneme vocabulary, and estimate silence tokens.
5. [Run the Turkish training recipe](scripts/train_turkish.py). Verify the TensorBoard loss series and export the latest checkpoint.

Download Common Voice through Mozilla Data Collective. The source archives, recordings, transcripts and derived stores stay in your runtime. For synthesis, use a voice reference you have permission to use and follow the [MDC dataset terms](https://mozilladatacollective.com/terms/consumers).

## Evaluation

In a paired test of 48 original Turkish sentences and two reference voices, both checkpoints scored **9.79% WER**. CER was **1.47%** for the base checkpoint and **1.29%** after fine-tuning. Whisper large-v3-turbo produced the transcriptions. The paired 95% bootstrap interval for the CER change included zero.

## Credits

VoXtream3 was developed by Nikita Torgashov, Gustav Eje Henter, and Gabriel Skantze. This checkpoint adapts their [base model](https://huggingface.co/herimor/voxtream3) using [VoXtream's training code](https://github.com/herimor/voxtream). The checkpoint is available under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
