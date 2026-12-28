# bkai-gipformer-rs

[![Licence](https://img.shields.io/badge/licence-CC_BY--NC_4.0-lightgrey)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-2024-b7410e?logo=rust)](Cargo.toml)
[![Hardware](https://img.shields.io/badge/runs_on-CPU_%7C_GPU_%7C_NPU-2e7d32)](#speed)
[![Language](https://img.shields.io/badge/language-Vietnamese-c62828)](#accuracy)

![bkai-gipformer-rs: Vietnamese speech recognition on CPU, GPU and NPU](.github/assets/banner.png)

Runs a 70M-parameter Vietnamese Zipformer transducer on CPU, NVIDIA GPU and Qualcomm NPU. Written in Rust, with an HTTP server.

- **NPU:** the encoder runs entirely on the Hexagon NPU of a QCS6490; the CPU only computes features and decodes.
- **Long audio** is cut at quiet points with context on both sides. The encoder outputs are joined and decoded once, so no text has to be merged.
- **Voice activity detection** (optional, NPU server) skips silence in long recordings.

Input: 16 kHz WAV. Output: upper-case text without punctuation.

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

WER (%), lower is better, same audio and scoring for all models:

| Average | **bkai-gipformer-rs** | hynt 150M | hynt 30M | Eliana 2.0 | VietNote 78M | Moonshine base | ChunkFormer large |
|---|---:|---:|---:|---:|---:|---:|---:|
| 10 sets outside VLSP | **12.25** | 13.62 | 14.40 | 14.25 | 14.58 | 18.10 | 18.18 |

The [model card](https://huggingface.co/bkai-foundation-models/bkai-gipformer-rs) lists all 13 test sets, the exact models and the sets used for model selection.

## Accuracy after quantization

WER (%) on full test sets. "NPU" was measured with the 3, 5 and 10 s windows, before the 6.6 s window was added.

| Test set | Utterances | fp32 | int8 (CPU) | NPU |
|---|---|---|---|---|
| VIVOS | 760 | 3.61 | 3.73 | 3.77 |
| Common Voice 17 | 1,274 | 4.79 | 4.83 | 4.98 |
| ViMD | 2,026 | 6.53 | 6.57 | 6.68 |
| GigaSpeech 2 (vi) | 4,422 | 5.98 | 5.98 | 6.18 |
| VLSP2020 Test 1 | 7,500 | 13.00 | 13.00 | 13.08 |
| VLSP2020 Test 2 | 18,401 | 21.01 | 21.25 | 21.99 |
| **Average** | | **9.15** | **9.23** | **9.45** |

Use this table to compare formats, not to judge the model: the first four sets were also used as development sets. The NPU loses most on VLSP2020 Test 2, whose utterances last about 1 s.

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

# NVIDIA GPU
cargo run --release --features cuda -- gpu model a.wav b.wav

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

