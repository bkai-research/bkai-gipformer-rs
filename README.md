# bkai-gipformer-rs

[![Licence](https://img.shields.io/badge/licence-CC_BY--NC_4.0-lightgrey)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-2024-b7410e?logo=rust)](Cargo.toml)
[![Hardware](https://img.shields.io/badge/runs_on-CPU_%7C_GPU_%7C_NPU-2e7d32)](#speed)
[![Language](https://img.shields.io/badge/language-Vietnamese-c62828)](#accuracy)

![bkai-gipformer-rs: Vietnamese speech recognition on CPU, GPU and NPU](.github/assets/banner.png)

Runs a 70M-parameter Vietnamese Zipformer transducer on CPU, NVIDIA GPU and Qualcomm NPU. Written in Rust, with an HTTP server.

- **Accuracy:** 12.25% average WER on ten Vietnamese test sets outside VLSP, the lowest of the eight models we compared ([details](#accuracy)).
- **Training data:** about 11,100 hours of Vietnamese speech, most of it public speech that we labelled again with three ASR systems ([details](#training-data)).

- **NPU:** the encoder runs entirely on the Hexagon NPU of a QCS6490; the CPU only computes features and decodes.
- **Long audio** is cut at quiet points. On CPU and GPU, pieces of up to 25 s are transcribed separately and their text is joined. The NPU server cuts with context on both sides, joins the encoder outputs and decodes once.
- **Voice activity detection** (optional, NPU server) skips silence in long recordings.

Input: 16 kHz WAV. Output: lower-case text without punctuation.

**Contents:** [Model](#model) · [Speed](#speed) · [Accuracy](#accuracy) · [Training data](#training-data) · [Training](#training) · [Rust implementation](#rust-implementation) · [Model folder](#model-folder) · [Build and run](#build-and-run) · [NPU](#npu) · [Limitations](#limitations) · [Citation](#citation)

## Model

| | |
|---|---|
| Architecture | Zipformer encoder, stateless decoder and joiner ([transducer](https://arxiv.org/abs/1211.3711), [Zipformer](https://arxiv.org/abs/2310.11230)) |
| Parameters | 66.6M in the released weights, rounded to 70M in the tables below |
| Base model | [GipFormer 1.5](https://huggingface.co/g-group-ai-lab/gipformer1.5-68M-rnnt) by G-Group AI Lab |
| Language | Vietnamese |
| Input | 16 kHz mono audio, 80-bin filter-bank features |
| Output | lower-case text without punctuation |
| Decoding | beam search, beam 4, no language model |
| Weights | [bkai-foundation-models/bkai-gipformer-rs](https://huggingface.co/bkai-foundation-models/bkai-gipformer-rs) |

## Speed

One 6-second utterance, beam 4:

| Hardware | Runtime | Precision | Time |
|---|---|---|---|
| GPU | Candle, CUDA beam search | fp16 | 22 ms |
| Apple M1 Pro, 1 thread | Candle + Accelerate | fp32 | 51 ms |
| Apple M1 Pro, 4 threads | ONNX Runtime | int8 | 61 ms |
| QCS6490 NPU | QNN, 6.6 s window | 8-bit weights, 16-bit activations | 145 ms * |
| QCS6490 CPU, 4 threads | ONNX Runtime | int8 | 175 ms * |

\* Median of 34 utterances of 5.5 to 6.5 s, without feature extraction. The other rows time everything for one utterance.

Throughput on 150 short utterances (18.6 minutes of audio), including model loading on the M1 Pro:

| Hardware | Configuration | Time |
|---|---|---:|
| GPU | Candle, fp16 | 0.47 s |
| Apple M1 Pro | Candle, fp32, 4 workers | 3.6 s |
| Apple M1 Pro | ONNX Runtime, int8, 4 workers | 7.0 s |
| Ryzen 9 3950X | Candle, fp32, 16 workers | 5.9 s |

Memory on the Apple M1 Pro. Candle workers share one copy of the weights, so memory grows slowly with concurrency:

| Configuration | One utterance | Batch, 4 workers |
|---|---:|---:|
| Candle, fp32 | 319 MB | 589 MB |
| ONNX Runtime, int8 | 271 MB | 1,558 MB |

## Accuracy

WER (%), lower is better. All models were run on the same audio and scored with the same text normalization. The lowest value in each row is in bold, the second lowest is underlined and in italics; "-" means not evaluated.

| Test set | Utterances | **[bkai-gipformer (Ours), 70M](https://huggingface.co/bkai-foundation-models/bkai-gipformer-rs)** | [GipFormer 1.5](https://huggingface.co/g-group-ai-lab/gipformer1.5-68M-rnnt) | [hynt 150M](https://huggingface.co/hynt/ZipFormer-150M-CR-CTC-RNNT-6000h) | [hynt 30M](https://huggingface.co/hynt/Zipformer-30M-RNNT-6000h) | [Eliana 2.0](https://huggingface.co/nhathoangdev/Eliana-ASR-2.0-vi) | [VietNote 78M](https://huggingface.co/Kaisye/VietNote-Zipformer-78M-Streaming) | [Moonshine base](https://github.com/moonshine-ai/moonshine) | [ChunkFormer large](https://huggingface.co/khanhld/chunkformer-rnnt-large-vie) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [VIVOS](https://huggingface.co/datasets/AILAB-VNUHCM/vivos) † | 760 | <ins>*3.61*</ins> | 4.26 | 3.90 | 4.52 | 4.00 | 5.57 | 5.69 | **3.24** |
| [Common Voice 17](https://huggingface.co/datasets/mozilla-foundation/common_voice_17_0) † | 1,274 | <ins>*4.79*</ins> | 6.30 | 5.70 | **4.15** | 4.83 | 7.83 | 8.83 | 5.99 |
| [ViMD](https://huggingface.co/datasets/nguyendv02/ViMD_Dataset) † | 2,026 | **6.53** | 7.04 | 7.45 | 7.22 | <ins>*6.90*</ins> | 8.36 | 9.10 | 10.80 |
| [GigaSpeech 2 (vi)](https://huggingface.co/datasets/speechcolab/gigaspeech2) † | 4,422 | **5.98** | <ins>*6.34*</ins> | 7.18 | 7.37 | 6.59 | 9.61 | 8.32 | 9.69 |
| [FLEURS (vi)](https://huggingface.co/datasets/google/fleurs) | 857 | **4.97** | 5.76 | 5.27 | 6.15 | <ins>*5.06*</ins> | 5.72 | 6.84 | 8.23 |
| [G-Group Tech](https://huggingface.co/datasets/g-group-ai-lab/vi-asr-tech-test) | 508 | <ins>*26.46*</ins> | 27.36 | 27.38 | 29.84 | 29.27 | **26.36** | 32.54 | 34.33 |
| [G-Group Education](https://huggingface.co/datasets/g-group-ai-lab/vi-asr-edu-test) | 495 | **22.12** | <ins>*23.40*</ins> | 24.19 | 26.12 | 25.28 | 26.12 | 30.23 | 31.41 |
| [G-Group Public administration](https://huggingface.co/datasets/g-group-ai-lab/vi-asr-pubadmin-test) | 515 | <ins>*15.72*</ins> | **14.80** | 18.44 | 17.86 | 18.44 | 26.05 | 27.27 | 28.74 |
| [G-Group Finance](https://huggingface.co/datasets/g-group-ai-lab/vi-asr-finance-test) | 529 | <ins>*22.33*</ins> | **22.26** | 24.96 | 25.73 | 25.78 | 26.63 | 29.43 | 32.25 |
| [Zalo AI Challenge (public test)](https://challenge.zalo.ai/portal/lifemate) | 5,036 | <ins>*9.99*</ins> | 12.69 | 11.72 | 15.07 | 16.39 | **3.53** \* | 22.73 | 17.15 |
| [VLSP2020 Test 1](https://vlsp.org.vn/vlsp2020/eval/asr) | 7,500 | 13.00 | 13.50 | 13.59 | **11.63** | <ins>*12.71*</ins> | - | 14.85 | 14.16 |
| [VLSP2023 Public](https://vlsp.org.vn/vlsp2023/eval/asr) † | 2,111 | 10.74 | 12.47 | **6.59** | <ins>*10.38*</ins> | 12.21 | 16.34 | 16.74 | 14.48 |
| [VLSP2025 Public](https://vlsp.org.vn/vlsp2025/eval/asr-ser) † | 2,344 | 10.60 | 11.65 | **6.84** | <ins>*7.81*</ins> | 11.56 | 16.98 | 16.39 | 14.65 |
| **Average, 10 sets outside VLSP** |  | **12.25** | <ins>*13.02*</ins> | 13.62 | 14.40 | 14.25 | 14.58 | 18.10 | 18.18 |

\* This set may overlap with the data [VietNote](https://huggingface.co/Kaisye/VietNote-Zipformer-78M-Streaming) was trained on, so this number may not be directly comparable.

**† Used for model selection.** Results of this model on these sets are optimistic. The other sets in the table were not used for selection.

Compared models:

| Column | Model | Decoding |
|---|---|---|
| bkai-gipformer (Ours) | [bkai-foundation-models/bkai-gipformer-rs](https://huggingface.co/bkai-foundation-models/bkai-gipformer-rs) | beam 4 |
| GipFormer 1.5 | [g-group-ai-lab/gipformer1.5-68M-rnnt](https://huggingface.co/g-group-ai-lab/gipformer1.5-68M-rnnt) | beam 4 |
| hynt 150M | [hynt/ZipFormer-150M-CR-CTC-RNNT-6000h](https://huggingface.co/hynt/ZipFormer-150M-CR-CTC-RNNT-6000h) | beam 4 |
| hynt 30M | [hynt/Zipformer-30M-RNNT-6000h](https://huggingface.co/hynt/Zipformer-30M-RNNT-6000h) | beam 4 |
| Eliana 2.0 | [nhathoangdev/Eliana-ASR-2.0-vi](https://huggingface.co/nhathoangdev/Eliana-ASR-2.0-vi) | CTC greedy, the authors' default |
| VietNote 78M | [Kaisye/VietNote-Zipformer-78M-Streaming](https://huggingface.co/Kaisye/VietNote-Zipformer-78M-Streaming), decoded offline | beam 4 |
| Moonshine base | [Moonshine base](https://github.com/moonshine-ai/moonshine), fine-tuned for Vietnamese by us | beam 4 |
| ChunkFormer large | [khanhld/chunkformer-rnnt-large-vie](https://huggingface.co/khanhld/chunkformer-rnnt-large-vie) | greedy, the authors' default |

No model used a language model.

## Accuracy after quantization

WER (%) on full test sets.

| Test set | Utterances | fp32 | int8 (CPU) | NPU |
|---|---|---|---|---|
| [VIVOS](https://huggingface.co/datasets/AILAB-VNUHCM/vivos) | 760 | 3.61 | 3.73 | 3.77 |
| [Common Voice 17](https://huggingface.co/datasets/mozilla-foundation/common_voice_17_0) | 1,274 | 4.79 | 4.83 | 4.98 |
| [ViMD](https://huggingface.co/datasets/nguyendv02/ViMD_Dataset) | 2,026 | 6.53 | 6.57 | 6.68 |
| [GigaSpeech 2 (vi)](https://huggingface.co/datasets/speechcolab/gigaspeech2) | 4,422 | 5.98 | 5.98 | 6.18 |
| [VLSP2020 Test 1](https://vlsp.org.vn/vlsp2020/eval/asr) | 7,500 | 13.00 | 13.00 | 13.08 |
| [VLSP2020 Test 2](https://vlsp.org.vn/vlsp2020/eval/asr) | 18,401 | 21.01 | 21.25 | 21.99 |
| **Average** | | **9.15** | **9.23** | **9.45** |

## Training data

About 11,100 hours of Vietnamese speech in four groups:

| Group | Hours | Transcripts and origin |
|---|---:|---|
| Relabelled public speech | 10,358 | Made again by us from three ASR systems, see [How the labels were made](#how-the-labels-were-made) |
| Human-transcribed speech | 165 | Original |
| Vietnamese-English code-switched speech | 115 | Collected from YouTube |
| Synthetic speech (text-to-speech) | 508 | An utterance is kept only if it passes an automatic consistency check against the same three ASR systems |

### Relabelled public speech

These corpora follow different transcription conventions, and some have noisy transcripts or none, so all of them were transcribed again.

| Source | Hours used | Licence on the source page | Paper |
|---|---:|---|---|
| [GigaSpeech 2](https://huggingface.co/datasets/speechcolab/gigaspeech2), Vietnamese training part | 5,595 | Apache-2.0; access terms: non-commercial research and education | [ACL 2025](https://aclanthology.org/2025.acl-long.135/) |
| [PhoAudiobook](https://huggingface.co/datasets/thivux/phoaudiobook) | 1,487 | Research and education only, no redistribution | [ACL 2025](https://aclanthology.org/2025.acl-short.81/) |
| [VietSpeech](https://huggingface.co/datasets/NhutP/VietSpeech) | 1,050 | Apache-2.0 | |
| [Bud500](https://huggingface.co/datasets/linhtran92/viet_bud500) | 451 | CC BY-NC-SA 4.0 | |
| [InfoRe audiobooks](https://huggingface.co/datasets/doof-ferb/infore2_audiobooks) (unofficial mirror) | 416 | CC BY 4.0 | |
| [VLSP](https://vlsp.org.vn/resources) training releases | 403 | On request from VLSP | |
| [VietMed](https://huggingface.co/datasets/leduckhai/VietMed), unlabelled part | 381 | MIT | [LREC-COLING 2024](https://arxiv.org/abs/2404.05659) |
| [Vietnam-Celeb](https://huggingface.co/datasets/hustep-lab/Vietnam-Celeb) | 182 | CC BY-NC 4.0 | [Interspeech 2023](https://www.isca-archive.org/interspeech_2023/pham23b_interspeech.html) |
| [VNAVC](https://huggingface.co/datasets/qhuy242/VNAVC) | 128 | CC BY 4.0 | |
| [LSVSC](https://huggingface.co/datasets/doof-ferb/LSVSC) (unofficial mirror) | 101 | CC BY 4.0 | [Electronics 2024](https://www.mdpi.com/2079-9292/13/5/977) |
| Several smaller corpora | 165 | | |

### Human-transcribed speech

| Source | Split | Hours used | Licence on the source page | Paper |
|---|---|---:|---|---|
| [ViMD](https://huggingface.co/datasets/nguyendv02/ViMD_Dataset) | train + validation | 91.6 | CC BY-NC-ND 4.0 | [EMNLP 2024](https://aclanthology.org/2024.emnlp-main.426) |
| [VLSP 2022 Task 1](https://vlsp.org.vn/vlsp2022/eval/asr) | train | 50.0 | On request from VLSP | |
| [VIVOS](https://huggingface.co/datasets/AILAB-VNUHCM/vivos) | train | 14.5 | CC BY-NC-SA 4.0 | [WLSI 2016](https://aclanthology.org/W16-5207) |
| [FLEURS](https://huggingface.co/datasets/google/fleurs) | train | 9.1 | CC BY 4.0 | [arXiv](https://arxiv.org/abs/2205.12446) |

Hours are what remained for training and can be lower than the size of the corpus. Licences were read on 29 December 2026; [GigaSpeech 2](https://huggingface.co/datasets/speechcolab/gigaspeech2), [PhoAudiobook](https://huggingface.co/datasets/thivux/phoaudiobook), [VietSpeech](https://huggingface.co/datasets/NhutP/VietSpeech), [Bud500](https://huggingface.co/datasets/linhtran92/viet_bud500) and [Vietnam-Celeb](https://huggingface.co/datasets/hustep-lab/Vietnam-Celeb) ask you to log in and accept their terms first. Check the terms of each source before using it. This repository contains no training data.

### How the labels were made

1. **Transcribe.** Three independent ASR systems decode every utterance.
2. **Align.** Their outputs are normalized and aligned word by word, together with the original transcript when there is one.
3. **Decide.** The amount of agreement sets the label:

   | Case | Label | Hours | Share |
   |---|---|---:|---:|
   | The three systems agree exactly | Their common transcript | 4,695 | 45.3% |
   | A word-level majority vote settles every difference | The voted transcript | 3,541 | 34.2% |
   | Anything else | Written by a language model that reads all candidates | 2,122 | 20.5% |

4. **Clean.** Near-duplicate utterances and hallucinated transcripts are removed.

## Training

The model is fine-tuned from [GipFormer 1.5](https://huggingface.co/g-group-ai-lab/gipformer1.5-68M-rnnt), a pretrained Vietnamese Zipformer (see [NOTICE](NOTICE)), in two stages.

| | Stage 1: supervised fine-tuning | Stage 2: reinforcement learning on word errors |
|---|---|---|
| Goal | Learn from all the data | Lower the word error rate directly |
| Data | Human-labelled, pseudo-labelled and synthetic speech | Clean labels only, with emphasis on utterances and words the model finds difficult |
| Objective | Pruned transducer loss + auxiliary CTC loss | Word-error reward + transducer loss on the reference |
| For robustness | SpecAugment, speed perturbation | Bounded reward |

1. **Supervised fine-tuning.** SpecAugment and speed perturbation make the model more robust to fast speech. An exponential moving average of the weights is kept for evaluation.
2. **Reinforcement learning on word errors.** The model samples several transcripts for each utterance and is rewarded for those closer to the reference. The reward is bounded and penalizes both dropped and inserted words, so the model cannot gain by saying less or more. The transducer loss on the reference keeps training stable.

**Final weights.** The released weights average several checkpoints from this process.

**Model selection.** The test sets marked † in [Accuracy](#accuracy) were used for model selection, so results on those sets are optimistic. [FLEURS](https://huggingface.co/datasets/google/fleurs), the four [G-Group](https://huggingface.co/g-group-ai-lab/datasets) sets, the [Zalo](https://challenge.zalo.ai/portal/lifemate) set and [VLSP2020 Test 1](https://vlsp.org.vn/vlsp2020/eval/asr) were not used for selection.

The training code is not part of this repository, which covers inference, export and quantization.

## Rust implementation

The whole path from WAV to text is written in Rust. Python is only used to export and quantize models.

| Crate | What it does |
|---|---|
| `core/` | WAV reading, 80-bin filter-bank features, long-audio cutting, tokens and beam search. Shared by every runtime |
| `candle/` | Zipformer encoder, decoder and joiner written on Candle, for CPU and NVIDIA GPU. Also the NPU backend and the HTTP server |
| `ort/` | Runs the ONNX models, fp32 or int8, through ONNX Runtime |
| `capi/` | The beam search behind a C interface |

**Written for this project**

- **CPU kernels in Rust:** Swoosh activations, softmax, normalization, relative-position scores and depthwise convolution. The compiler vectorizes them for NEON and AVX2; AVX2 is detected at run time.
- **GPU kernels in CUDA C++**, compiled at build time and called from Rust: masked attention, convolutions, normalization and a batched beam search. fp32 and fp16.
- **Beam search in Rust** for the CPU and NPU paths.
- **HTTP server:** one loaded model, a bounded request queue, size limits and WAV validation.

**Libraries used**

| Library | Used for |
|---|---|
| [Candle](https://github.com/huggingface/candle) | Tensors, safetensors loading, matrix products, CUDA access |
| Apple Accelerate (optional) | Matrix products on macOS |
| [`ort`](https://github.com/pykeio/ort) | Rust bindings to ONNX Runtime, which runs the int8 model and, through QNN, the NPU encoder |
| `realfft`, `hound` | FFT and WAV reading |
| `axum`, `tokio` | HTTP server |

## Model folder

| File | Needed by |
|---|---|
| `tokens.txt` | everything |
| `model.safetensors` | Candle (CPU, GPU) |
| `encoder.onnx`, `decoder.onnx`, `joiner.onnx` | ONNX Runtime; the NPU server needs only the last two |
| `npu/*_ctx.onnx` and their `.bin` | NPU server |
| `vad.onnx` | NPU server, optional: [Silero VAD](https://github.com/snakers4/silero-vad) v6 |

The weights are on Hugging Face: [bkai-gipformer-rs](https://huggingface.co/bkai-foundation-models/bkai-gipformer-rs).

| Folder on Hugging Face | For | Size |
|---|---|---|
| `safetensors/` | Candle, CPU and GPU | 266 MB |
| `onnx/` | ONNX Runtime, fp32 | 272 MB |
| `onnx-int8/` | ONNX Runtime on CPU, int8 | 79 MB |
| `qnn-v68/` | QCS6490 NPU, windows of 3, 5, 6.6 and 10 s | about 325 MB |

```bash
hf download bkai-foundation-models/bkai-gipformer-rs --include "safetensors/*" "config.json" --local-dir weights
```

Then use `weights/safetensors` as the model folder below.

## Build and run

Build one package at a time (`-p`), because the packages need different ONNX Runtime versions.

```bash
# CPU. Leave out --features accelerate outside macOS.
cargo run --release --features accelerate -- run model a.wav b.wav

# NVIDIA GPU. F16=1 selects fp16, as in the speed table; the default is fp32.
F16=1 cargo run --release --features cuda -- gpu model a.wav b.wav

# ONNX Runtime, fp32 or int8. Needs libonnxruntime 1.28 or newer.
ORT_DYLIB_PATH=/path/to/libonnxruntime.so cargo run --release -p gipformer-ort -- model-int8 a.wav

# HTTP server: serve (CPU), serve-gpu (features server,cuda) or serve-npu (feature npu)
cargo run --release --features server,accelerate -- serve model
curl --data-binary @a.wav http://127.0.0.1:8080/transcribe
```

Server variables: `ADDR` (127.0.0.1:8080), `QUEUE` (32), `MAX_MB` (20), `WORKERS`, `BEAM` (4). The server has no authentication or TLS: put it behind a proxy.

Make the int8 model with `ort/quantize_int8.py model model-int8`.

`capi/` builds `libgipdec`, the beam search alone behind a C interface, for use with any encoder runtime.

## NPU

1. On a PC, export fixed-length encoders. The lengths are in 10 ms frames: 3, 5, 6.6 and 10 s.

   ```bash
   cargo run --release -- fbank calib speech/*.wav
   python npu/export.py model/encoder.onnx calib out 311 503 663 999
   ```

2. On the device, with `onnxruntime-qnn` installed, compile them:

   ```bash
   python npu/compile.py out/encoder_*.onnx model/npu
   ```

3. Build with `--features npu` and start the server. `QNN_DIR` holds `libonnxruntime_providers_qnn.so` and `libQnnHtp.so`, both from the `onnxruntime-qnn` package.

   ```bash
   ORT_DYLIB_PATH=/path/to/libonnxruntime.so QNN_DIR=/path/to/onnxruntime_qnn LD_LIBRARY_PATH=/path/to/onnxruntime_qnn gipformer-candle serve-npu model
   ```

   The DSP must also find its libraries: set `ADSP_LIBRARY_PATH` to `QNN_DIR` plus the DSP folders of your board.

Tested only on a QCS6490 (Hexagon V68) with ONNX Runtime 1.24.2 and onnxruntime-qnn 2.3.0. For another chip, set `HTP_ARCH` and `SOC_MODEL` for both `compile.py` and the server.

Requests are served in order, so a long file delays the short ones behind it.

## Tests

```bash
cargo test --release -p gipformer-core -p gipformer-candle --features gipformer-candle/npu
cargo test --release -p gipdec
```

## Limitations

- The output has no punctuation or capital letters. Add a separate step if you need them.
- WER is much higher on the [G-Group](https://huggingface.co/g-group-ai-lab/datasets) domain sets (15.72% to 26.46%) than on read speech such as [VIVOS](https://huggingface.co/datasets/AILAB-VNUHCM/vivos) or [FLEURS](https://huggingface.co/datasets/google/fleurs) (under 5%). Test on your own audio first.
- On the [VLSP2020](https://vlsp.org.vn/vlsp2020/eval/asr), [VLSP2023](https://vlsp.org.vn/vlsp2023/eval/asr) and [VLSP2025](https://vlsp.org.vn/vlsp2025/eval/asr-ser) sets the model ranks third among the compared models.
- Most training labels are pseudo-labels and can carry errors shared by the ASR systems that made them.

## Citation

Please cite our manuscript if this model is used for your work:

```bibtex
@article{duc2024towards,
  title={Towards Comprehensive Vietnamese Retrieval-Augmented Generation and Large Language Models},
  author={Nguyen Quang Duc and Le Hai Son and Nguyen Duc Nhan and Nguyen Dich Nhat Minh and Nguyen Binh An and Le Thanh Huong and Dinh Viet Sang},
  journal={arXiv preprint arXiv:2403.01616},
  year={2024}
}
```

Please also cite the datasets you use; their papers are linked in [Training data](#training-data).

## Credits

Made by [anbinh93](https://github.com/anbinh93), [NDNM1408](https://github.com/NDNM1408) and [sangdv](https://github.com/sangdv) ([Hugging Face](https://huggingface.co/sangdv)).

## Licence

Code and weights: [CC BY-NC 4.0](LICENSE), non-commercial use only. Third-party parts: see [NOTICE](NOTICE).

