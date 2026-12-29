# bkai-gipformer-rs

[![Licence](https://img.shields.io/badge/licence-CC_BY--NC_4.0-lightgrey)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-2024-b7410e?logo=rust)](Cargo.toml)
[![Hardware](https://img.shields.io/badge/runs_on-CPU_%7C_GPU_%7C_NPU-2e7d32)](#speed)
[![Language](https://img.shields.io/badge/language-Vietnamese-c62828)](#accuracy)

![bkai-gipformer-rs: Vietnamese speech recognition on CPU, GPU and NPU](.github/assets/banner.png)

Runs a 70M-parameter Vietnamese Zipformer transducer on CPU, NVIDIA GPU and Qualcomm NPU. Written in Rust, with an HTTP server.

- **NPU:** the encoder runs entirely on the Hexagon NPU of a QCS6490; the CPU only computes features and decodes.
- **Long audio** is cut at quiet points. On CPU and GPU, pieces of up to 25 s are transcribed separately and their text is joined. The NPU server cuts with context on both sides, joins the encoder outputs and decodes once.
- **Voice activity detection** (optional, NPU server) skips silence in long recordings.

Input: 16 kHz WAV. Output: lower-case text without punctuation.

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

## Accuracy

WER (%), lower is better. All models were run on the same audio and scored with the same text normalization. The lowest value in each row is in bold, the second lowest is underlined and in italics; "-" means not evaluated.

| Test set | Utterances | **bkai-gipformer (Ours), 70M** | GipFormer 1.5 | hynt 150M | hynt 30M | Eliana 2.0 | VietNote 78M | Moonshine base | ChunkFormer large |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| VIVOS † | 760 | <ins>*3.61*</ins> | 4.26 | 3.90 | 4.52 | 4.00 | 5.57 | 5.69 | **3.24** |
| Common Voice 17 † | 1,274 | <ins>*4.79*</ins> | 6.30 | 5.70 | **4.15** | 4.83 | 7.83 | 8.83 | 5.99 |
| ViMD † | 2,026 | **6.53** | 7.04 | 7.45 | 7.22 | <ins>*6.90*</ins> | 8.36 | 9.10 | 10.80 |
| GigaSpeech 2 (vi) † | 4,422 | **5.98** | <ins>*6.34*</ins> | 7.18 | 7.37 | 6.59 | 9.61 | 8.32 | 9.69 |
| FLEURS (vi) | 857 | **4.97** | 5.76 | 5.27 | 6.15 | <ins>*5.06*</ins> | 5.72 | 6.84 | 8.23 |
| G-Group Tech | 508 | <ins>*26.46*</ins> | 27.36 | 27.38 | 29.84 | 29.27 | **26.36** | 32.54 | 34.33 |
| G-Group Education | 495 | **22.12** | <ins>*23.40*</ins> | 24.19 | 26.12 | 25.28 | 26.12 | 30.23 | 31.41 |
| G-Group Public administration | 515 | <ins>*15.72*</ins> | **14.80** | 18.44 | 17.86 | 18.44 | 26.05 | 27.27 | 28.74 |
| G-Group Finance | 529 | <ins>*22.33*</ins> | **22.26** | 24.96 | 25.73 | 25.78 | 26.63 | 29.43 | 32.25 |
| Zalo AI Challenge (public test) | 5,036 | <ins>*9.99*</ins> | 12.69 | 11.72 | 15.07 | 16.39 | **3.53** \* | 22.73 | 17.15 |
| VLSP2020 Test 1 | 7,500 | 13.00 | 13.50 | 13.59 | **11.63** | <ins>*12.71*</ins> | - | 14.85 | 14.16 |
| VLSP2023 Public † | 2,111 | 10.74 | 12.47 | **6.59** | <ins>*10.38*</ins> | 12.21 | 16.34 | 16.74 | 14.48 |
| VLSP2025 Public † | 2,344 | 10.60 | 11.65 | **6.84** | <ins>*7.81*</ins> | 11.56 | 16.98 | 16.39 | 14.65 |
| **Average, 10 sets outside VLSP** |  | **12.25** | <ins>*13.02*</ins> | 13.62 | 14.40 | 14.25 | 14.58 | 18.10 | 18.18 |

\* This set may overlap with the data VietNote was trained on, so this number may not be directly comparable.

**† Used for model selection.** Results of this model on these sets are optimistic. The other sets in the table were not used for selection.

Compared models:

| Column | Model | Decoding |
|---|---|---|
| bkai-gipformer (Ours) | this repository | beam 4 |
| GipFormer 1.5 | [g-group-ai-lab/gipformer1.5-68M-rnnt](https://huggingface.co/g-group-ai-lab/gipformer1.5-68M-rnnt) | beam 4 |
| hynt 150M | [hynt/ZipFormer-150M-CR-CTC-RNNT-6000h](https://huggingface.co/hynt/ZipFormer-150M-CR-CTC-RNNT-6000h) | beam 4 |
| hynt 30M | [hynt/Zipformer-30M-RNNT-6000h](https://huggingface.co/hynt/Zipformer-30M-RNNT-6000h) | beam 4 |
| Eliana 2.0 | [nhathoangdev/Eliana-ASR-2.0-vi](https://huggingface.co/nhathoangdev/Eliana-ASR-2.0-vi) | CTC greedy, the authors' default |
| VietNote 78M | [Kaisye/VietNote-Zipformer-78M-Streaming](https://huggingface.co/Kaisye/VietNote-Zipformer-78M-Streaming), decoded offline | beam 4 |
| Moonshine base | Moonshine base, fine-tuned for Vietnamese by us | beam 4 |
| ChunkFormer large | [khanhld/chunkformer-rnnt-large-vie](https://huggingface.co/khanhld/chunkformer-rnnt-large-vie) | greedy, the authors' default |

No model used a language model.

## Accuracy after quantization

WER (%) on full test sets.

| Test set | Utterances | fp32 | int8 (CPU) | NPU |
|---|---|---|---|---|
| VIVOS | 760 | 3.61 | 3.73 | 3.77 |
| Common Voice 17 | 1,274 | 4.79 | 4.83 | 4.98 |
| ViMD | 2,026 | 6.53 | 6.57 | 6.68 |
| GigaSpeech 2 (vi) | 4,422 | 5.98 | 5.98 | 6.18 |
| VLSP2020 Test 1 | 7,500 | 13.00 | 13.00 | 13.08 |
| VLSP2020 Test 2 | 18,401 | 21.01 | 21.25 | 21.99 |
| **Average** | | **9.15** | **9.23** | **9.45** |

## Training

The model is fine-tuned from a pretrained Vietnamese Zipformer (see [NOTICE](NOTICE)) in two stages.

1. **Supervised fine-tuning.** The data mixes human-labelled, pseudo-labelled and synthetic speech. The objective combines the pruned transducer loss with an auxiliary CTC loss. SpecAugment and speed perturbation make the model more robust to fast speech, and an exponential moving average of the weights is kept for evaluation.
2. **Reinforcement learning on word errors.** The model samples several transcripts for each utterance and is rewarded for those closer to the reference. The reward is bounded and penalizes both dropped and inserted words, so the model cannot gain by saying less or more. Only clean labels are used, with emphasis on utterances and words the model finds difficult. A transducer loss on the reference keeps training stable.

The released weights average several checkpoints from this process.

**Pseudo-labels.** Several independent ASR models transcribe the same audio. Their outputs are normalized and compared word by word: segments where the models agree are kept directly, and the remaining disagreements are settled by majority vote or by a language model. Duplicates and suspected hallucinations are removed.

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

```bash
hf download bkai-foundation-models/bkai-gipformer-rs --include "safetensors/*" --local-dir weights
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

## Credits

Made by [anbinh93](https://github.com/anbinh93), [NDNM1408](https://github.com/NDNM1408) and [sangdv](https://github.com/sangdv) ([Hugging Face](https://huggingface.co/sangdv)).

## Licence

Code and weights: [CC BY-NC 4.0](LICENSE), non-commercial use only. Third-party parts: see [NOTICE](NOTICE).

