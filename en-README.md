# BertVITS2pp · ONNX Runtime Inference

[中文文档](README.md) | English

A pure ONNX Runtime inference implementation of the parent project [BertVITS2pp](https://github.com/KdaiP/BertVITS2pp): **no PyTorch / transformers dependency at runtime**, only `numpy`, `onnxruntime`, a lightweight G2P frontend and PyAV for `/v1` audio encoding. A fixed random seed is used by default so identical inputs reproduce sample-for-sample; supports cloning a voice with one or more WAV reference audio clips (uploaded or placed in `references/`, speaker embeddings blended by weight); supports switching between the base model and fine-tuned models under `finetuned/`; the WebUI provides an in-page task queue ("Add to queue", three lists for completed / running / queued, preview / download / delete) with full-length synthesis only; the server provides bounded concurrency and simultaneous-inference scheduling (default concurrency 2, workers 2, resident models 2; excess requests are queued automatically when concurrency exceeds workers), plus a standalone OpenAI-compatible `/v1` speech service (`ttsserver/`).

| Directory | Contents |
|---|---|
| `models/` | Exported ONNX shards and configs (`.onnx` / `.npy` are not in git; see [models/README.md](models/README.md) for a per-file breakdown) |
| `finetuned/` | Fine-tuned model directory: one subfolder per model (ONNX and configs ignored by `.gitignore`, only `README.md` tracked); auto-detected by the CLI and WebUI |
| `ttscore/` | Pure inference core: session management, model registry and validation, ONNX integrity (SHA-256) checks, speaker lookup, reference audio preprocessing and speaker embedding, frontend (G2P + BERT features), `BertVITS2ppCore`, segmentation planning |
| `ttscli/` | Command-line synthesis (handles sentence splitting, per-segment inference, pause stitching and full WAV output) |
| `ttswebui/` | Single-page WebUI + standard-library HTTP server (zero extra web dependencies): full WAV synthesis, in-page task queue (add to queue / three lists / preview, download, delete), concurrency and simultaneous-inference scheduling (`--concurrency` / `--workers` / `--resident-models` / `--auto-schedule` / `--threads`) |
| `ttsserver/` | OpenAI-compatible `/v1` speech service (standard-library HTTP + PyAV encoding, reusing `WebUIModelManager` scheduling and ONNX checks): `GET /v1/models`, `POST /v1/audio/speech` |
| `start_webui.bat` | One-click Windows WebUI launcher (default port `18080`, workers 2, concurrency 2; optional 1st/2nd/3rd arguments override them; `AUTO_SCHEDULE=1` enables auto scheduling) |
| `start_api.bat` | One-click Windows OpenAI-compatible API launcher (default port `18000`; optional 1st/2nd/3rd/4th arguments override port, API key, workers, concurrency; `AUTO_SCHEDULE=1` enables auto scheduling; `REFERENCE_MODE=d\|a\|strict` selects the reference audio mode, default `d`) |
| `tests/` | Pure standard-library `unittest` regression suite (no real ONNX loading, no network): integrity checks, `/v1` protocol, PyAV six-format encoding, scheduling, HTTP integration, reference audio mode, ONNX thread flag; real-model slow checks skipped by default |
| `exporter/` | Export / alignment verification scripts that only run in the legacy torch environment |
| `references/` | Local reference audio directory (WAV only): added audio files are ignored by `.gitignore`, only `README.md` tracked; can be added from the WebUI dropdown |
| `workspace/` | Temporary outputs such as generated audio (not in git) |

## Quick start

### 1. Environment

The repository bundles an embedded Python 3.13.10 (`python-3.13.10-embed-amd64/`, not in git; its `python313._pth` adds `.`, `..` and `Lib\site-packages` to the import path and enables `import site`). To reinstall dependencies: `requirements.txt` holds loose constraints, while `requirements.lock.txt` is the exact version lock exported from the working embedded environment (60 runtime packages, excluding pip / setuptools / wheel). Use the lock file for a fully reproducible setup:

```bash
python-3.13.10-embed-amd64/python.exe -m pip install -r requirements.lock.txt
```

> `tokenizers` is pinned to `>=0.21,<1`: version 1.x removed `Encoding.offsets` / `special_tokens_mask`, which token-to-phoneme alignment relies on.

#### Language identification model (`auto` mode)

The full fastText language detection model `lid.176.bin` (~125 MB) exceeds GitHub's 100 MB per-file limit and is **not included in git** (ignored in `.gitignore`, along with the temporary download file `lid.176.bin.part`). `language=auto` expects it at `ttscore/frontend/tokenizer/gpt_sovits_tokenizer/resources/fast_langdetect/lid.176.bin`, with expected SHA-256 `7e69ec5451bc261cc7844e49e4792a85d7f09c06789ec800fc4a44aec362764e` (source `https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin`). **The program never downloads it automatically**; in `language=auto` mode it proceeds as follows:

1. **File exists and SHA-256 matches**: use the full `lid.176.bin` directly;
2. **File missing**: emit a warning (`RuntimeWarning`, mentioning `--download-language-model`) and fall back to the bundled lightweight `lid.176.ftz` (~0.9 MB, slightly less accurate); the CLI continues synthesis normally and creates no download files;
3. **SHA-256 mismatch**: emit a warning (also mentioning the download flag), do not use the file by default and fall back to `lid.176.ftz`; if you trust the file, pass `--allow-unverified-language-model` to the CLI to force using it (a `RuntimeWarning` is still printed before continuing).
4. Explicit language modes such as `chinese` / `english` / `japanese` / `korean` do not need this model and trigger neither fallback nor warnings.

The WebUI server also checks the file at startup: if it is missing or has a SHA-256 mismatch, a **red warning** is printed in the startup terminal and a **red error banner** (with the file path and `--download-language-model` hint) appears at the top of the page, but startup is not blocked and `language=auto` falls back to the lightweight model as above.

Downloading can only be triggered by an explicit command (it never happens during synthesis):

```bash
python-3.13.10-embed-amd64/python.exe ttscli/main.py --download-language-model
```

It first checks the existing file: if present and valid, it reports success and exits; otherwise it downloads to `lid.176.bin.part`, atomically replaces the default path after SHA-256 verification, and on download or checksum failure reports an error and removes the temporary file. You can also manually download `lid.176.bin` into the path above.

### 2. Model files

`models/*.onnx` and `models/*.npy` are ignored by `.gitignore`; after cloning, re-export them in the parent project (which has torch); for the purpose, I/O signatures and verification rules of all 13 files, see [models/README.md](models/README.md):

```bash
# Run in the parent project root (the BertVITS2pp directory containing models/, wrappers/, tokenizer/)
runtime/python/python.exe bertVITS2pponnx/exporter/export_all.py
runtime/python/python.exe bertVITS2pponnx/exporter/export_bert.py
runtime/python/python.exe bertVITS2pponnx/exporter/export_reference.py
```

Outputs: `enc_p.onnx`, `dp.onnx`, `flow.onnx`, `dec.onnx`, `bert.onnx`, `reference_encoder.onnx`, plus `model_config.json`, `audio_config.json`, `speakers.json`, `speaker_embeddings.npy`, `bert_config.json`, `bert_tokenizer.json`, `reference_config.json`.

#### ONNX shards and config files (mapped to the parent project)

| File | Parent source | Role |
|---|---|---|
| `enc_p.onnx` | `TextEncoder` (`models/text_encoder.py`) | Fuses phoneme embeddings and BERT features through 12 Transformer layers with speaker conditioning `g`, outputs the prior `x, m_p, logs_p, x_mask` (192-dim latent mean / log-variance) |
| `dp.onnx` | `MixedDurationPredictor` (`models/duration_predictor.py`) | Blends deterministic and stochastic branches (2-layer flow, noise supplied explicitly) by `sdp_ratio`, outputs frames per phoneme (multiplied by `length_scale` and rounded up) |
| `flow.onnx` | `Flow` (`models/flow.py`) | Inverse of 4 residual coupling flow layers, converting prior `z_p` into latent `z` under speaker AdaLN-Zero conditioning |
| `dec.onnx` | `Generator` / `OobleckDecoder` (`models/generator.py`, `modules/stable_audio.py`) | DAC / Oobleck-style vocoder that upsamples latent `z` into a 44.1 kHz mono waveform |
| `bert.onnx` | `ModernBERT-CJE-large` | Text semantic encoder exporting `hidden_states[-3]` (1024-dim, token-to-phoneme aligned pooling) |
| `reference_encoder.onnx` | `SpeakerEncoder.reference_encoder` (`modules/speaker_encoder.py`) | Reference audio branch: 1025-dim log-magnitude spectrogram → 512-dim speaker embedding `g`, replacing the speaker lookup embedding |
| `model_config.json` | checkpoint `model_config` | Architecture parameters for text encoder / duration predictor / flow / vocoder / speaker encoder |
| `audio_config.json` | checkpoint `audio_config` | 44.1 kHz, `n_fft=2048`, `hop_length=512`, reflect `pad=768`, etc. (also used for reference audio STFT) |
| `speakers.json` | checkpoint `speakers` | Speaker ID → name mapping (may be empty `{}`) |
| `speaker_embeddings.npy` | `speaker_encoder.embedding.weight` | Speaker lookup embeddings `[num_speakers, 512]` (1 for the base model) |
| `bert_config.json` | generated at export | `hidden_size=1024`, `max_position_embeddings=8192`, `hidden_state_index=-3` |
| `bert_tokenizer.json` | `ModernBERT-CJE-large` | BERT fast tokenizer (read directly by `tokenizers`) |
| `reference_config.json` | generated at export | `input_channels=1025`, `output_channels=512` |

> The parent project's `PosteriorEncoder` (`enc_q`) and `aligner` (MAS) are training-only and are not exported to ONNX; inference only needs the shards above.

#### ONNX file hash verification (`ttscore/integrity.py`)

The six base ONNX files under `models/` are checked against SHA-256 digests built into `ttscore/integrity.py` at core startup:

| File | Expected SHA-256 |
|---|---|
| `enc_p.onnx` | `b9d5352a64236c2d8ae938fc4f078a793ba685655336aa3cd22e031b0c682994` |
| `dp.onnx` | `1320d5f67440aea7b7cc5886e0729399be68ca1fc790e3721be732110a464a22` |
| `flow.onnx` | `1e2e8e6938d9e498da8a6d37a95f6383e9e9ac6e8cfeec59156148acd788ee93` |
| `dec.onnx` | `e91a8366b5bc9c1c8d6b55ffa0ca9206d5ae0c24d912e645683bfc14af5db6f0` |
| `bert.onnx` | `58e5d9931c4fa00d228fe007d3e3c7af97b63b99d716d2fcf9921e54cc1d46a8` |
| `reference_encoder.onnx` | `25f33db322caa39edca3f3bede5ef59e1d7561e08fe382e8281a2fdb649dbe5e` |

- **Missing file**: startup is refused. All six ONNX files are required in the base `models/` folder; the CLI prints the missing filenames and exits non-zero, and the WebUI fails to start with the missing filenames printed (missing shards in a fine-tuned folder still fall back to base `models/`).
- **SHA-256 mismatch**: warning only — startup and use are not blocked; **there is no download scheme and no force-start flag**. The CLI prints a red warning to stderr; the WebUI prints a red warning in the startup terminal and shows a red banner at the top of the page (listing filename, expected and actual hashes); `--list-models` and `/api/models` also list them in `warnings`.
- Local shards in a fine-tuned folder come from their own checkpoints and have no fixed digest, so they are not compared with the base hashes; shared files falling back to base `models/` (`bert.onnx`, `reference_encoder.onnx`) are checked against the base hashes.

#### Fine-tuned models (`finetuned/`)

Put each fine-tuned model in its own subfolder, e.g. `finetuned/my_voice/`:

- **Required files**: `model_config.json`, `audio_config.json`, `speakers.json`, `speaker_embeddings.npy`, `enc_p.onnx`, `dp.onnx`, `flow.onnx`, `dec.onnx`; all six base ONNX files must also be present in base `models/` (including `bert.onnx`, `reference_encoder.onnx`).
- **May share base `models/`**: `bert.onnx`, `bert_config.json`, `bert_tokenizer.json`, `reference_encoder.onnx`. If fine-tuning did not update BERT, there is no need to copy the ~873 MB `bert.onnx`; local files take precedence, falling back to the base model only when missing.
- **Optional metadata `finetune.json`**: `display_name` (or `name`), `description`, `base_model`, `source_checkpoint`, etc.; see [`finetuned/README.md`](finetuned/README.md) for the full convention.
- Subfolders starting with `.` or `_` are ignored; each folder is validated for required files, parseable JSON / `.npy`, speaker table, BERT and reference encoder assets, and `bert_channels == BERT hidden_size`. Invalid folders are marked `invalid` with reasons and are never selected by the CLI/WebUI.

```bash
# List the base model and all fine-tuned models (ID, display name, speaker count, reference audio support, status, path)
python-3.13.10-embed-amd64/python.exe ttscli/main.py --list-models
# Use a fine-tuned model (folder name or display_name from finetune.json)
python-3.13.10-embed-amd64/python.exe ttscli/main.py "你好" --model my_voice -o workspace/out.wav
# Explicitly download and verify the full language identification model needed by language=auto (no auto-download)
python-3.13.10-embed-amd64/python.exe ttscli/main.py --download-language-model
```

> Only the folder convention, validation/registration and CLI/WebUI recognition are provided; a script that automatically exports and packages a fine-tuned checkpoint into `finetuned/` is not implemented yet — export the required ONNX/config files into the corresponding subfolder manually.

### 3. WebUI

Double-click `start_webui.bat` (starts with workers 2 and concurrency 2; optional 1st argument is the port, default `18080`; 2nd is workers; 3rd is concurrency; set `AUTO_SCHEDULE=1` to enable automatic scheduling, otherwise arrival-order FIFO is used. If the port is taken, pick another one):

```bat
start_webui.bat
start_webui.bat 18081
start_webui.bat 18080 3
start_webui.bat 18080 4 64
set AUTO_SCHEDULE=1 && start_webui.bat
```

> Avoid `8080` by default: if the browser previously visited another WebUI on `http://127.0.0.1:8080` (e.g. llama.cpp), its Service Worker can intercept that origin from cache, showing an old UI that keeps requesting `/props`, `/tools`, etc. Clear the site data for that origin in browser DevTools ("Application → Storage"), or use the script default `18080`. In addition, 404 responses from this server include `Clear-Site-Data`, so stale Service Workers are cleared and the page reloads on the next request.

Equivalent manual command:

```bash
python-3.13.10-embed-amd64/python.exe ttswebui/server.py --host 127.0.0.1 --port 18080 \
  --concurrency 2 --workers 2 --resident-models 2
# Append --auto-schedule to enable batch-aware automatic model scheduling
# Append --threads 4 to set ONNX Runtime threads (omitted = automatic)
```

> **Security note**: The WebUI listens on `127.0.0.1` only by default and has **no authentication**. Binding to a non-loopback address (`0.0.0.0`, a LAN IP, etc.) via `--host` prints a red warning at startup without blocking it; restrict access yourself with a firewall or an access-controlled reverse proxy.

**Concurrency and inference (startup flags)**

| Flag | Default | Range | Description |
|---|---|---|---|
| `--concurrency` | `2` | `1..255` | Maximum concurrent requests (including running and auto-queued ones); must be ≥ `--workers`; out-of-range or smaller than workers refuses startup; excess requests receive HTTP 429 |
| `--workers` | `2` | `1..8` | Number of simultaneous inference slots; out-of-range refuses startup |
| `--resident-models` | `2` | `1..8` | Maximum models kept in memory at once; out-of-range refuses startup |
| `--auto-schedule` | off | — | Enable batch-aware automatic model scheduling; off by default (arrival-order FIFO dispatch) |
| `--threads` | auto (unset) | positive integer | ONNX Runtime intra-op threads (shared by all loaded shards); ORT decides when omitted. Values above the logical CPU count (`os.cpu_count()`) print bilingual yellow warnings to stderr and start at the logical CPU count; `<=0` refuses startup. `/api/health` exposes `intra_op_threads` (`null` = automatic) and `available_cpu_threads` |

- There is no separate queue-size flag: when concurrency exceeds workers, extra requests are **queued automatically** until an inference slot frees up; e.g. `--workers 1 --concurrency 8` runs 1 request and queues up to 7 more, with the 9th receiving 429.
- Each synthesis request validates the model and enters a bounded waiting queue; when a slot is free it is dispatched in **arrival order (FIFO)** by default. If the head job's model cannot currently be loaded (resident cache full and all resident models in flight), the head is skipped and the next immediately runnable job is dispatched so slots do not idle.
- Requests for the same model can run in parallel across slots (up to `--workers`); each request holds a slot until its response finishes.
- **Automatic scheduling (`--auto-schedule`)**: a non-resident model is considered only once its pending count reaches `max(2, --workers)` or its oldest queued request has waited ≥20 s (avoiding switches for a single request while preventing starvation of small queues). Candidates rank by `pending + aging (+1 per 10 s, capped at +4) + 0.5 resident bonus`, ties breaking by earliest arrival, so a model's queue drains before switching. If no candidate qualifies (e.g. startup warmup or an empty resident cache), dispatch falls back to arrival order so a free slot never stalls. `/api/health` exposes `auto_schedule` to reflect the active mode.
- The resident cache is managed LRU: when a non-resident model must be loaded and the cache is full, only idle models with **no in-flight requests** are evicted (preferring those with no waiting requests), never interrupting running inference; if all resident models are in flight, requests wait in the queue.
- First switch to a model includes ONNX session load time in the queued request's wait; when concurrency is full, `POST /api/synthesize` returns `429 {"error": ...}`.
- **Startup warmup**: before listening, the server runs one full frontend + ONNX inference on a short text (`"你好"`) with the default model, and if supported runs `reference_encoder` on a 0.5 s synthesized tone, loading the default model into the resident cache and initializing all ONNX sessions; startup logs `warmup=<seconds>`. Warmup failure refuses startup (prints a red error).

Open `http://127.0.0.1:18080`: the top bar has branding, theme switching (system / light / dark) and a Chinese/English interface toggle (`中 / EN`, all saved in local `localStorage`); the main area uses a flat two-column layout — left column: synthesis text (with character count, `Add to queue` and `Synthesize` buttons, `Ctrl+Enter` synthesizes directly), reference audio cloning list, result preview card (play button, 56 px slim waveform, progress, metrics, download) and the "Synthesis tasks" card (two columns: "Completed" on the left, "Running" and "Queued" on the right; stacked on narrow screens); right column: model selection (with refresh button), speaker / language, synthesis parameters (with "Reset") and a "Parameter guide" card; bottom status bar shows synthesis status and current server configuration (concurrency / resident models / workers). Colors match the parent WebUI (indigo accent, thin borders, 8 px radius, flat shadowless style), collapsing to a single column on narrow screens.

- **Model selection**: the top dropdown in the right column lists `base` and valid fine-tuned models under `finetuned/` (shown as `Display name (ID)`), with a hint showing description and the count of invalid folders; switching updates available speakers and reference audio hints and takes effect on the next synthesis. The server keeps `--resident-models` models loaded (default 2) and releases old ONNX sessions by the LRU idle-eviction rule above; completed metrics show the model used at the end.
- **Startup checks**: after page load, `/api/health` provides language model status and model ONNX integrity; if `lid.176.bin` is missing or has a SHA-256 mismatch, a red banner appears at the top (file path, fallback explanation and `--download-language-model` command), hidden when status is `ok`; a separate red banner for base `models/` ONNX hash mismatches lists filenames and expected/actual hashes (warning only, no download or force flag), hidden when `ok`.
- **Parameter guide**: below "Synthesis parameters" is a **collapsed by default** "Parameter guide" card (click the title to expand/collapse), explaining the four core parameters and their defaults: `noise_scale` (default 0.6, acoustic prior sampling noise affecting timbre and intonation variation; too high causes distortion), `noise_scale_w` (default 0.8, duration SDP sampling noise affecting rhythm variation), `length_scale` (default 1.0, overall speed scaling; >1 slower, <1 faster), `sdp_ratio` (default 0.5, stochastic duration branch mix from 0 to 1; higher gives more varied rhythm).
- **Full-length synthesis**: both `Synthesize` and `Add to queue` call `POST /api/synthesize`; the server returns the complete WAV after all segments finish, which the page plays and draws the waveform for. Streaming playback and SSE endpoints have been removed.
- **Voice cloning (multiple WAVs)**: click `Add WAV` to select one or more reference clips at once (3–10 s of clear single-speaker speech recommended, max 30 s each, **WAV only**); the browser decodes and resamples to 44.1 kHz mono and sends PCM16 with the request; each clip has an editable weight (default 1, normalized by the total at submission; the server blends speaker embeddings by weight). Without reference clips, the `speaker` ID is used; use `Clear` or per-clip `Remove` to adjust the list.
  - Two sources: `Add WAV` uploads local files, or add existing WAVs from `references/` one by one via the right-hand dropdown (e.g. `Colombia.wav`; duplicates are not added); click `Refresh` after adding/removing files.
  - Weights must be non-negative numbers with a sum greater than 0, otherwise an error is shown before synthesis; non-`.wav` extensions are ignored with a notice.
- After synthesis, the result card and **waveform** are shown: played portion highlighted with a progress cursor; click anywhere on the waveform to seek.
- **Playback controls**: play/pause button, draggable progress bar, `mm:ss.s / mm:ss.s` time labels; resets automatically at the end, pressing play again replays from the start.
- **Synthesis timing and real-time factor**: the button turns to "Synthesizing…" and timing starts; the bottom status bar shows elapsed seconds live; on completion the metrics row shows "synthesis time / audio duration / RTF / relative speed", where `RTF = synthesis time ÷ audio duration` (lower is faster); each completed task keeps its own timing and audio duration, shown when selecting a history result.
- Download the full WAV via `Download WAV` at the bottom right of the result card.

**Synthesis tasks (Add to queue)**

- Next to `Synthesize` is `Add to queue`: it snapshots the text, model, all synthesis parameters and reference clip list at click time and enqueues the task. While `Synthesize` is running its button is disabled ("Synthesizing…"), but `Add to queue` stays enabled so multiple tasks can be added consecutively; later edits to the page do not affect already queued snapshots.
- The "Synthesis tasks" card below has two columns: results on the left, waiting queue on the right:
  - **Completed** (left): finished tasks, newest first, showing audio duration, elapsed time, RTF and model; each row offers `Download` (`synthesis_<task-id>.wav`) and `Delete`; clicking a row shows that task's waveform and play button in the preview card above, with seeking by progress bar or waveform; deleting the currently previewed task switches to the next completed one, and deleting all hides the preview card and releases URLs. Failed tasks also appear here with red error text and can be deleted.
  - **Running** (top right): tasks whose requests have been sent (including foreground `Synthesize` tasks), showing model, status "Synthesizing…" and elapsed time.
  - **Queued** (bottom right): tasks that have not obtained an inference slot, displayed FIFO with "Waiting for a free inference slot"; each row has `Cancel` to remove it without sending a request.
- Simultaneous-inference scheduling: the page reads `workers` from `/api/health` as its own inference limit (shown in `queue-hint`). Background queued tasks issue at most `workers` full-length requests at once, and a foreground `Synthesize` task also occupies one slot (but is always sent immediately, never behind the page queue); with the default `workers=2`, one background task can run alongside a foreground synthesis while the rest appear in "Queued"; background tasks start in order as slots free up.
- Foreground `Synthesize` and background queue tasks both call `/api/synthesize` once to fetch the complete WAV; completed results all enter the "Completed" list. The queue, tasks and results live only in the current page's memory and are cleared on refresh or close.

### 4. CLI

```bash
# Full-length synthesis
python-3.13.10-embed-amd64/python.exe ttscli/main.py "你好，欢迎使用语音合成。" -o workspace/out.wav
# Voice cloning with a single reference WAV (PCM WAV, max 30 s)
python-3.13.10-embed-amd64/python.exe ttscli/main.py "你好，欢迎使用语音合成。" \
  --reference-audio references/Colombia.wav -o workspace/clone.wav
# Blend multiple reference WAVs by weight (70% a.wav + 30% b.wav, WAV only)
python-3.13.10-embed-amd64/python.exe ttscli/main.py "你好，世界。" \
  --reference-audio references/a.wav references/b.wav --reference-weights 7 3 -o workspace/mix.wav
# List available models (base + fine-tuned under finetuned/)
python-3.13.10-embed-amd64/python.exe ttscli/main.py --list-models
# Use a fine-tuned model (folder name or display_name from finetune.json)
python-3.13.10-embed-amd64/python.exe ttscli/main.py "你好" --model my_voice -o workspace/out.wav
```

The output ends with elapsed time, real-time factor and model used, e.g.:

```
Wrote workspace/out.wav: 166528 samples (3.78s audio) in 1.34s, RTF 0.35 (2.82x realtime), model base
```

`RTF = synthesis time ÷ audio duration` (lower is faster); when `--model-dir` points directly at a folder, `model` shows that path.

**Required input (choose one of `text` and `--features`)**

| Argument | Description |
|---|---|
| `text` (positional) | Text to synthesize (non-empty); goes through the text frontend: G2P → split by `--max-chars` → per-segment inference. If omitted, `--features` must be provided |
| `--features <file.npz>` | Load precomputed `phone_ids` and `bert_features`, skipping the text frontend and splitting; takes precedence when both `text` and `--features` are given (`text`, `--language`, `--max-chars`, pause and other text-related options are ignored) |
| Exceptions | `--list-models` and `--download-language-model` need no input and exit after their operation; if none of the three is provided, the CLI reports `Provide text or --features` and exits non-zero |

**Optional flags and defaults**

| Flag | Default | Description |
|---|---|---|
| `-o, --output` | `workspace/output.wav` | Output WAV path; parent directories are created if missing, existing file overwritten |
| `--speaker` | `0` | Speaker ID or name (looked up in `speakers.json` / `speaker_embeddings.npy`); overridden when reference audio is provided |
| `--language` | `chinese` | `chinese` / `english` / `japanese` / `korean` / `auto` |
| `--exclude-languages` | empty | Languages excluded in `--language auto` mode (`nargs="*"`, accepts multiple values) |
| `--dictionary` | — | Optional custom dictionary JSONL; built-in dictionary used when omitted |
| `--list-models` | off | Print status of the base model and all fine-tuned models under `finetuned/` (including invalid folders and reasons), then exit |
| `--download-language-model` | off | Explicitly download and SHA-256-verify the full `lid.176.bin` required by `language=auto`; if already present and valid, report and exit without re-downloading; does not need `text` / `--features` |
| `--allow-unverified-language-model` | off | In `language=auto` mode, force using `lid.176.bin` even if SHA-256 mismatches (prints a warning first); by default a mismatch warns and falls back to `lid.176.ftz` |
| `--model` | `base` | Select a registered model: `base` or a folder name / `display_name` under `finetuned/`; mutually exclusive with `--model-dir` |
| `--model-dir` | — | Directly specify an exported model directory (mutually exclusive with `--model`); when neither is given, base `models/` is used |
| `--finetuned-dir` | `finetuned/` | Parent directory for fine-tuned models (one model per subfolder) |
| `--reference-audio` | — | One or more reference WAV paths (`nargs="+"`, PCM 8/16/24/32-bit WAV only, max 30 s each), for voice cloning / weighted blending; when omitted, synthesize with the `--speaker` embedding |
| `--reference-weights` | equal | Relative weights matching `--reference-audio` order (non-negative finite, sum >0, auto-normalized; equal when omitted); requires `--reference-audio`; a count mismatch or invalid value exits with an error |
| `--noise-scale` | 0.6 | `z_p` sampling noise strength |
| `--noise-scale-w` | 0.8 | Duration SDP sampling noise strength |
| `--length-scale` | 1.0 | Speech speed (larger is slower) |
| `--sdp-ratio` | 0.5 | Stochastic duration branch ratio |
| `--seed` | `20261225` | Random seed, fixed by default for reproducibility; pass an integer to vary it |
| `--max-chars` | `75` | Hard per-segment character limit, valid range `1..75`; out-of-range exits with an error |
| `--sentence-pause` | `0.2` | Pause in seconds between sentences (only inserted between adjacent segments, never after the last; must be finite and non-negative) |
| `--clause-pause` | `0.1` | Pause in seconds between clauses (same; not inserted at hard splits without punctuation) |
| `--threads` | auto (unset) | ONNX Runtime intra-op threads (positive integer); ORT decides when omitted; values above the logical CPU count print bilingual yellow warnings to stderr and run at the logical CPU count |

**Default behavior summary**

1. Model: without `--model` / `--model-dir`, `base` (`models/`) is used; `--model` resolves by folder name or `display_name` in `finetuned/`, invalid models exit with an error; missing base ONNX files refuse startup, and SHA-256 mismatches only print a red warning to stderr and continue (no download scheme, no force flag).
2. Voice: without `--reference-audio`, use the `--speaker` embedding; with reference audio, blend the clip embeddings by weight and override the speaker; omitted `--reference-weights` means equal weights.
3. Text and output: text goes through the frontend in `--language`, split with `--max-chars` as the hard cap (with corresponding pauses at sentence ends / commas); segments are synthesized sequentially and stitched, then written in one shot to `-o` (default `workspace/output.wav`); `--features` mode ignores splitting, pauses and language options.
4. Randomness: `--seed 20261225` is fixed by default, so identical inputs, model and parameters reproduce sample-for-sample.
5. Error handling: missing input, invalid model, bad weight count/values, non-WAV reference audio, out-of-range `--max-chars` or pauses print an error and exit non-zero (argparse syntax errors exit with code 2).
6. Language identification model: only `language=auto` needs the full `lid.176.bin`; if missing it warns (mentioning `--download-language-model`) and falls back to `lid.176.ftz` to continue; a SHA-256 mismatch likewise warns and falls back (or pass `--allow-unverified-language-model` to force use). Nothing is downloaded automatically; run `--download-language-model` explicitly when the full model is needed.

## HTTP API

| Method and path | Description |
|---|---|
| `GET /` | Single-page WebUI |
| `GET /api/health` | Optional `?model=<ID>` to query a specific model (does not load ONNX); returns `{"model", "display_name", "model_dir", "sample_rate", "max_segment_chars", "reference_audio_supported", "reference_dir", "notice", "finetuned_dir", "available_models", "concurrency", "workers", "resident_models", "auto_schedule", "intra_op_threads", "available_cpu_threads", "loaded_models", "language_model": {"path", "status": "ok" \| "missing" \| "mismatch"}, "model_integrity": {"dir", "status": "ok" \| "missing" \| "mismatch", "missing": [...], "mismatches": [{"file", "path", "expected", "actual"}]}}`; unknown or invalid model returns 400 |
| `GET /api/models` | `{"dir", "base_dir", "default", "active", "models": [...]}`: lists the base model and all subfolders under `finetuned/`. Each item has `id`, `display_name`, `description`, `path`, `builtin`, `valid`, `missing`, `errors`, `warnings`, `sample_rate`, `speaker_count`, `speakers` (ID→name), `reference_audio_supported`, `metadata`, `reference_notice`; `active` is the most recently scheduled model (`default` if no request was handled) |
| `GET /api/references` | `{"dir", "files": [{"name", "size"}]}`: lists available reference audio under `references/` (`.wav` only) |
| `GET /api/reference?name=<filename>` | Returns raw bytes of the corresponding `.wav` in `references/`; accepts a bare filename only; non-`.wav`, path traversal or missing file returns 404 |
| `POST /api/synthesize` | JSON body → `200 audio/wav` (mono 16-bit; sample rate in `X-Sample-Rate` and model config), response header `X-Model-Id` is the URL-encoded model ID actually used; bad parameters return `400 {"error": ...}`, full concurrency returns `429 {"error": ...}` |

`POST /api/synthesize` request fields:

```json
{
  "text": "你好",
  "model": "base",
  "speaker": 0,
  "language": "chinese",
  "noise_scale": 0.6,
  "noise_scale_w": 0.8,
  "length_scale": 1.0,
  "sdp_ratio": 0.5,
  "seed": 20261225,
  "max_chars": 75,
  "sentence_pause": 0.2,
  "clause_pause": 0.1,
  "reference_clips": [
    {"name": "a.wav", "pcm16": "<base64>", "sample_rate": 44100, "weight": 1.0},
    {"name": "b.wav", "pcm16": "<base64>", "sample_rate": 44100, "weight": 3.0}
  ]
}
```

- `seed` set to `null` (or an empty string) means random; omitted defaults to `20261225`.
- `model`: model ID or `display_name` (e.g. `"base"`, `"my_voice"`), omitted/empty uses the server's current default model; unknown or invalid models return 400. The server runs `--workers` inferences simultaneously and keeps `--resident-models` models resident (LRU evicts idle models); queued requests default to arrival-order FIFO dispatch, or batch-aware automatic scheduling when `--auto-schedule` is enabled (see above); total concurrency is capped by `--concurrency` (including auto-queued requests), returning 429 when full.
- Reference audio cloning: `reference_clips` is an array (WAV only; each `pcm16` is base64-encoded mono 16-bit little-endian PCM, `sample_rate` defaults to 44100, `weight` defaults to 1 and must be a non-negative finite number with total >0, `name` is only a label); max 30 s per clip; the server normalizes weights and blends the speaker embeddings; request body limit is 64 MiB. An empty or omitted `reference_clips` synthesizes with the `speaker` ID. For backward compatibility, the single-clip fields `reference_pcm16` + `reference_sample_rate` (optional `reference_audio` label, equivalent to one clip with weight 1) are still accepted.
- The WebUI server provides only `POST /api/synthesize` (full WAV); `POST /api/stream` has been removed and returns 404.
- The WebUI page task queue is frontend scheduling: the page limits concurrent background requests using `workers` from `/api/health`; tasks without a slot stay in the browser-side "Queued" list and do not consume server `--concurrency`; if other tabs/clients fill server concurrency, a request can still receive 429 and appear as a failed row in "Completed".

## OpenAI-compatible TTS service (`ttsserver/`)

A standalone service compatible with the [OpenAI Speech API](https://developers.openai.com/api/reference/resources/audio/subresources/speech/methods/create), usable directly with SillyTavern / Open WebUI / EchoBot / the OpenAI Python SDK and other clients. Like the WebUI it uses the standard-library `ThreadingHTTPServer` and reuses the same `WebUIModelManager` (multi-model residency with LRU eviction, simultaneous-inference workers, bounded concurrency with automatic queueing, ONNX warmup before serving, missing ONNX refuses startup / hash mismatch warns and continues, language model warning fallback); audio encoding uses PyAV (`av`) just like the parent project, with no FastAPI / uvicorn and no external ffmpeg or lameenc.

### Start

```bash
python -m ttsserver --host 127.0.0.1 --port 8000
# reference audio mode: d default allows inline cloning; a mounts eligible references/ WAVs as base-<name> model aliases; s accepts the standard OpenAI schema only
python -m ttsserver --host 127.0.0.1 --port 8000 --reference-mode a
# or the Windows one-click script: start_api.bat [port] [API_KEY] [workers] [concurrency]
# --auto-schedule (or set AUTO_SCHEDULE=1 before running the script) is also supported
# set REFERENCE_MODE=d|a|strict for the reference audio mode (default d)
```

Common flags:

| Flag | Default | Description |
|---|---|---|
| `--host` / `--port` | `127.0.0.1` / `8000` | Bind address and port; a non-loopback host requires `--api-key`, otherwise startup is refused |
| `--api-key` | empty (no auth) | When set, validates `Authorization: Bearer <key>` (constant-time comparison); failures return 401 `invalid_api_key` |
| `--default-model` | `base` | Default model ID when `model` is `tts-1` / `tts-1-hd` / `gpt-4o-mini-tts` / empty (may be a model ID under `finetuned/`) |
| `--speaker` | `0` | Speaker ID or name bound to `voice` = `alloy` / empty; other values resolve directly by speaker ID/name |
| `--language` | `auto` | Default language; overridden per request by `language`, and auto-detection exclusions by `exclude_languages` (pass `[]` to re-enable all languages) |
| `--concurrency` / `--workers` / `--resident-models` | `2` / `2` / `2` | Same as WebUI: concurrency, simultaneous inference and resident models (ranges `1..255` / `1..8` / `1..8`, concurrency ≥ workers); excess requests queue automatically |
| `--auto-schedule` | off | Same batch-aware automatic scheduling switch as WebUI; off by default (arrival-order FIFO dispatch) |
| `--threads` | auto (unset) | Same ONNX Runtime intra-op thread count as WebUI: positive integer, ORT automatic when omitted; values above the logical CPU count print bilingual yellow warnings to stderr and start at the logical CPU count |
| `--reference-mode` | `d` (`default`) | Reference audio mode: `d`/`default` keeps the status quo (standard TTS plus inline `reference_audio` cloning); `a`/`auto` scans `--references-dir` for readable PCM WAVs strictly `>5s` and `<30s` and mounts them as `base-<stem>` model aliases (base model only); `s`/`strict` accepts the standard OpenAI schema only and returns 400 when a request sends `reference_audio` or `reference_weights` |
| `--references-dir` | `references` | Reference audio folder scanned in auto mode (`.wav` only, no subfolders) |
| `--model-dir` / `--finetuned-dir` | `models` / `finetuned` | Base and fine-tuned model directories |

### Endpoints

| Method and path | Description |
|---|---|
| `GET /v1/models` | `{"object":"list","data":[{"id","object":"model","created","owned_by":"local"}, ...]}`: includes the `tts-1` alias and all valid model IDs; in `--reference-mode a` it also appends the auto-mounted `base-<stem>` reference audio aliases |
| `POST /v1/audio/speech` | JSON body, returns `200` with raw audio bytes and the corresponding `Content-Type`; full-length synthesis only, no streaming |

Request fields match the parent project; unknown fields are always rejected:

| Field | Constraint / default | Description |
|---|---|---|
| `model` | required str | `tts-1` / `tts-1-hd` / `gpt-4o-mini-tts` / empty uses the default model; a valid model ID also works; if `voice` contains `:`, `<model>:<speaker>` overrides the model |
| `input` | 1–4096 chars | Text, using the same splitting and pause policy as the core |
| `voice` | required str | `alloy` / empty → `--speaker`; otherwise resolved by speaker ID/name; `reference_audio` overrides the voice embedding |
| `response_format` | `mp3` (default, matching the parent project) | `mp3` (`audio/mpeg`), `opus` (48k `audio/ogg`), `aac` (`audio/aac`), `flac` (`audio/flac`), `wav` (44.1k 16-bit PCM `audio/wav`), `pcm` (24k 16-bit little-endian raw PCM `application/octet-stream`); all encoded in-process by PyAV |
| `speed` | 0.25–4.0, default 1.0 | Converted to `length_scale = 1 / speed` |
| `stream_format` | only `"audio"` | Placeholder compatibility field; no streaming output |
| `language` | `str \| null` | Overrides the server-level default language |
| `exclude_languages` | `list[str] \| null` | Overrides the server-level excluded languages |
| `reference_audio` | base64 string or array | Single/multiple PCM WAV clips (WAV format validated after decoding, weights normalized and embeddings blended; requires `reference_encoder.onnx`); forbidden in `strict` mode (rejected as an unknown field, 400), and also rejected with 400 when a `base-*` alias model is requested |
| `reference_weights` | `list[float] \| null` | Non-negative with sum >0, count must match `reference_audio`; forbidden in `strict` mode |

Auto-mode (`--reference-mode auto`) rules: the folder is scanned once at startup; each eligible WAV is mounted as a `base-<stem>` alias, and requesting that alias synthesizes with the base model plus that reference clip (weight fixed at 1.0); unreadable, too-short (≤5s), too-long (≥30s) or name-colliding files are skipped and logged at startup as `Skipping reference audio ...`; when more than 64 eligible clips are found, a bilingual yellow warning is printed at startup (not recommended, but mounting continues untruncated). `strict` mode never scans the folder.

Auto mode currently mounts **the base model (`base`) only**; mounting fine-tuned models (e.g. an explicit model selection flag or per-model `finetuned/<ID>/references/` folders) is deferred — see [ROADMAP.md](ROADMAP.md).

Errors use OpenAI style `{"error": {"message", "type": "invalid_request_error", "param", "code"}}`: `400` bad parameters / unsupported format, `401 invalid_api_key`, `404 model_not_found`, `429 concurrency_full`, `500 internal_error`.

Client example (Base URL `http://127.0.0.1:8000/v1`; when auth is disabled locally, any non-empty API key such as `local` works):

```python
from pathlib import Path
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
speech = client.audio.speech.create(
    model="tts-1",
    voice="alloy",
    input="你好，世界。",
    response_format="wav",
)
Path("speech.wav").write_bytes(speech.content)
```

## Inference pipeline

```
Text
 ├─ TextFrontend (G2P + tokenizers + bert.onnx, lazy-loaded)
 │    → phone_ids (N,) / bert_word2ph (N,); BERT hidden_states[-3] pooled by token→phoneme counts → bert_features (N,1024)
 ├─ plan_segments: split_text_segments(max_chars ≤ 75) → each (text, boundary_kind, pause_samples)
 ├─ Optional reference audio cloning (1~N WAVs, weight-normalized blend):
 │    each WAV → log_linear_spectrogram (NumPy: reflect pad + Hann STFT + log clamp)
 │            → [1,T,1025] + mask → reference_encoder.onnx → g_i (1,512,1)
 │    g = Σ (weight_i / Σ weight) * g_i → g (1,512,1)
 └─ Per-segment BertVITS2ppCore.synthesize_from_features:
      g = reference audio embedding (if provided), else speaker_embeddings[speaker]   (1,512,1)
      x, m_p, logs_p, x_mask = enc_p(phone, phone_lengths, bert, g)
      durations  = dp(x, x_mask, g, noise_sdp, sdp_ratio, noise_scale_w, length_scale)
      attn, frame_mask = alignment_from_durations(durations, x_mask)   # pure numpy
      z_p = (m_p @ attn + noise_z * exp(logs_p @ attn) * noise_scale) * frame_mask
      z   = flow(z_p, frame_mask, g, reverse=True)
      audio = dec(z * frame_mask, g)
 └─ Insert pauses between segments → concatenate into full waveform (float32, 44100 Hz)
```

- `ttscore` is a pure capability layer; **sentence splitting, pause stitching and output strategy are implemented separately in `ttscli` / `ttswebui`** (`plan_segments` only plans pure-text splitting and never touches inference).
- Long text: hard `max_chars` limit `MAX_SEGMENT_CHARS = 75` (CLI/API reject >75); each segment runs the frontend and `enc_p → dp → flow → dec` independently instead of pushing long text into context at once; segments are processed sequentially and then stitched, without precomputing all frontend features upfront.
- Inter-segment pauses: `sentence_pause` at sentence ends, `clause_pause` at commas/semicolons, none after the last segment.
- Randomness: `SynthOptions.seed` defaults to `20261225`; each request uses one `np.random.default_rng(seed)` to generate `noise_sdp` and `noise_z` in order; identical text and parameters reproduce sample-for-sample, while `seed=None` degrades to random (Python API / HTTP / WebUI can pass `null`).

## Regression tests

Pure standard-library `unittest`; no real ONNX loading, no network and no touching `models/` or `references/` (the fast suite takes about 5 seconds):

```bash
python-3.13.10-embed-amd64/python.exe -m unittest discover -s tests -v
```

Covers: ONNX integrity and model registry (throwaway fake shards: missing refuses startup / hash mismatch is warning-only / fine-tuned local overrides are not base-hashed), `/v1` protocol fields and bounds (defaults, unknown fields, weights and reference audio, `strict` mode), PyAV six-format encoding (magic, MIME, sample rate, duration), scheduling (injected fake synthesizer: default FIFO, blocked-head skip, `--auto-schedule` backlog/aging/liveness fallback, LRU eviction, concurrency limit and 429, load-failure wakeup, warmup), HTTP integration (ephemeral ports: `/v1/models`, 401/404/429, `/api/health`, `/api/synthesize`), reference audio auto-mount scanning and the >64 yellow warning, and the ONNX thread flag (parsing, excess clamping with bilingual warnings, flags on all three entry points, health fields).

Real-model slow checks are skipped by default; enable them with `set BV2_RUN_SLOW=1` and run `python -m unittest tests.test_slow -v` (loads the base model and synthesizes "你好", and verifies `--threads` is written to `SessionOptions`).

## Known limitations

- **Reference audio cloning** supports 1~N WAV clips blended by weight (CLI `--reference-weights` / WebUI per-clip weights), with no range trimming; 3–10 s of clear single-speaker speech is recommended, max 30 s per clip; cloning quality depends on how closely the reference matches the training distribution. WAV only: WebUI upload and `references/` accept only `.wav` (browser decodes and resamples to 44.1k mono), while the CLI supports PCM 8/16/24/32-bit WAV (convert other formats to WAV first); the CLI uses linear resampling, which may differ slightly from legacy torchaudio resampling. WebUI request body limit is 64 MiB (~18 clips of full 30 s PCM16).
- The bundled `onnxruntime 1.32` provides only `CPUExecutionProvider`; the ONNX Runtime intra-op thread count can be set with `--threads` on the CLI, WebUI and `/v1` server (values above the logical CPU count warn in yellow and start at the logical CPU count; ORT decides by default); GPU acceleration requires installing `onnxruntime-gpu` / `onnxruntime-directml` separately and passing `providers`.
- The vocoder and BERT are FP32; quantization / FP16 are not enabled.
- `tokenizers` must be `<1` (see above).
- Fine-tuned models must be architecture-compatible with the base model (`bert_channels` equal to the base BERT `hidden_size`; sample rate etc. come from their own `audio_config.json`); no script is provided to export/package a fine-tuned checkpoint into `finetuned/`.
- WebUI server concurrency `--concurrency 1..255` (including running and auto-queued requests), workers `--workers 1..8`, resident models `--resident-models 1..8`, requiring `concurrency >= workers`; out-of-range refuses startup; when the head queued model cannot be loaded (resident cache full and all resident models in flight), FIFO skips it and dispatches a resident model's request first, but loading a new model still waits for an idle resident slot to evict; the scheduling lock is held during model loading, so new requests briefly wait in the queue; when concurrency is full (in-flight + auto-queued), 429 is returned, and there is currently no queue timeout or server-side cancellation of queued requests; more resident models means more memory usage.
- **In-page task queue** lives only in the current page's memory (lost on refresh/close, no cross-tab sync); each "Completed" result keeps both a Float32 waveform (preview/waveform drawing) and a WAV Blob (playback/download), released only when the task is deleted, so accumulating many long audio tasks uses considerable browser memory.
- **In-page simultaneous-inference scheduling** limits this page's background requests using `workers` from `/api/health`; foreground "Synthesize" is always sent immediately and takes one slot; if server slots are already full from other tabs/clients it can still return 429, in which case the task appears as a red failed row in "Completed"; "Queued" tasks can be cancelled, but requests already in flight cannot be aborted from the browser (the server finishes the current synthesis even after the browser disconnects).
- **`ttsserver/` OpenAI-compatible service** supports full-length synthesis only (no streaming, no runtime configuration endpoint, startup flags are fixed); reference audio accepts only base64 PCM WAV; all six `response_format` values are encoded in-process by embedded PyAV without external ffmpeg or lameenc.

Full verification notes: [VERIFICATION.md](VERIFICATION.md). Future plans: [ROADMAP.md](ROADMAP.md).

## License

Uses the parent project BertVITS2pp's MIT License (see [LICENSE.md](LICENSE.md), copyright `Copyright (c) 2026 KdaiP, Byteawa`). Frontend G2P dictionary resources are copied from the parent project's `tokenizer/`.
