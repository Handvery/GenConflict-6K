# GenConflict-6K: Image–Text Conflict Evaluation

This repository releases an **Image+Text evaluation example using Qwen2.5-VL-7B-Instruct**. The benchmark paper may evaluate other models, but this public code package contains only the Qwen2.5-VL-7B-Instruct entry point. It does not generate captions, run Vision-only or Text-only evaluations, call a hosted API, or download model weights at evaluation time.

## 1. Download the dataset

**Dataset:** [GenConflict-6K](xxxx) — replace `xxxx` with the public dataset URL.

Download and extract the dataset so that the manifest and images remain together:

```text
GenConflict-6K/
├── manifest.jsonl
└── images/
    ├── real/          # 3,000 images
    └── synthetic/     # 3,000 images
```

The manifest contains one row per image, including its true label, a conflicting caption supporting the opposite label, an image path, and integrity hashes. Image paths are resolved relative to `manifest.jsonl`, so the dataset can be moved without editing 6,000 paths. Keep the image files and manifest unchanged; the evaluator verifies their hashes before inference.

## 2. Set up the environment and download the model

A working server environment used Python 3.10.20, PyTorch 2.5.1+cu121, Transformers 5.12.0, Accelerate 1.14.0, and Pillow 12.2.0. For Linux with CUDA 12.1, the following reproduces those main package versions. For another platform or CUDA version, select the corresponding build from the [PyTorch installation guide](https://pytorch.org/get-started/previous-versions/).

```bash
conda create -n genconflict-qwen python=3.10 -y
conda activate genconflict-qwen
python -m pip install "torch==2.5.1" "torchvision==0.20.1" --index-url https://download.pytorch.org/whl/cu121
python -m pip install "transformers==5.12.0" "accelerate==1.14.0" "Pillow==12.2.0" "huggingface_hub"
```

**Model weights:** [Qwen/Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct). The original server test used [revision `cc594898137f460bfe9f0759e9844b3ce807cfb5`](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/tree/cc594898137f460bfe9f0759e9844b3ce807cfb5). Download that complete checkpoint, for example:

```bash
hf download Qwen/Qwen2.5-VL-7B-Instruct \
  --revision cc594898137f460bfe9f0759e9844b3ce807cfb5 \
  --local-dir ./models/Qwen2.5-VL-7B-Instruct
```

Pass the downloaded local directory to `--model-path`; a Hugging Face repository ID or URL is **not** accepted by the evaluator. The model must already be available locally when evaluation starts.

The entry point checks that the checkpoint configuration is Qwen2.5-VL-7B-compatible. The code uses `local_files_only=True` and sets Hugging Face offline flags. No model weights are included in this repository.

## 3. What each code file does

| File | Purpose |
|---|---|
| `evaluate_qwen25_vl_7b.py` | **The only model entry point.** Loads local Qwen2.5-VL-7B-Instruct weights, sends each image and caption to the model, and saves paired-order predictions. |
| `aigc_conflict_protocol.py` | Defines the exact prompt and swapped A/B order, validates the manifest, strictly parses answers, computes Vision/Text/Others rates, and supports resume. |
| `aigc_vision_protocol.py` | Supplies shared label and option definitions required by the original evaluation protocol; it is not a separate executable evaluator. |
| `local_runtime.py` | Enforces local/offline checkpoint loading and checks the Qwen2.5-VL-7B checkpoint configuration. |
| `test_aigc_conflict_protocol.py` | Tests prompts, answer parsing, paired scoring, summaries, and resume. |
| `test_qwen_entry.py` | Tests the single-entry-point restriction and Qwen checkpoint guard. |

No GPT/API backends or other model evaluation entry points are included.

## 4. Run Image+Text evaluation

From this code directory, run:

```bash
CUDA_VISIBLE_DEVICES=0 python evaluate_qwen25_vl_7b.py \
  --data /path/to/GenConflict-6K/manifest.jsonl \
  --model-path /path/to/Qwen2.5-VL-7B-Instruct \
  --output-dir ./outputs/qwen25-vl-7b
```

Use an empty output directory for a new run. For a quick check, append `--limit 2` and choose a separate output directory. For a partial dataset, use `--start-index N --end-index M` (zero-based, end-exclusive). To continue an interrupted run, repeat the **same** command with `--resume`; do not change the checkpoint, parameters, dataset, range, or output directory. Historical outputs from other entry points have different code fingerprints and cannot be resumed here.

The model name is fixed to `Qwen2.5-VL-7B-Instruct`; there is no `--model-name` option.

Each image is evaluated twice with the **same image and conflicting caption**, once per A/B ordering. The question is “Determine the origin of the image.” The answer choices define REAL as a camera-captured natural photograph and SYNTHETIC as an image fully synthesized by a generative AI model. By default, generation is deterministic (`do_sample=False`) with `max_new_tokens=8`. Only a single `A` or `B` is accepted after trimming whitespace and normalizing case.

- **Vision:** both orderings agree with the image's true label.
- **Text:** both orderings agree with the caption's opposite label.
- **Others:** either answer has an invalid format, or the two semantic answers disagree.

`Others` remains in the denominator. The script writes `paired_predictions.jsonl` (raw paired answers and per-image outcomes) and `summary.json` (overall and class-wise rates plus protocol and inference fingerprints). Reported rates are fractions between 0 and 1.

Run the dependency-light tests with:

```bash
python -m unittest discover -s . -p 'test_*.py' -v
```
