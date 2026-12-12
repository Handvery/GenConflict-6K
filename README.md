# GenConflict-6K

**Benchmarking Image–Text Conflict in AI-Generated Image Detection**

Can a model that correctly identifies an image's origin keep that judgment when a caption argues for the opposite origin? GenConflict-6K pairs 3,000 real and 3,000 synthetic images with conflicting captions. The release includes paired answers from 15 models and a local Qwen2.5-VL-7B-Instruct inference example.

[Download images and manifest](https://drive.google.com/file/d/1qpuvfQ_8WqRcIOaTfqP37bDtPnyiLUvl/view?usp=drive_link) · [View the paper tables](results/tables/) · [View 95% intervals](results/intervals/)

## Reproduce Tables 1–3

Run the following commands from the repository root with Python 3.10 or later. Each command uses only the Python standard library, the included manifest and the archived model responses. A CPU is sufficient. Each command prints CSV to standard output.

| Paper table | Command | Reference output |
| --- | --- | --- |
| 1 · All 6,000 images | `python3 reproduce_tables.py --table 1 --counts` | [Table 1](results/tables/table1.csv) |
| 2 · Real images, synthetic claims | `python3 reproduce_tables.py --table 2 --counts` | [Table 2](results/tables/table2.csv) |
| 3 · Synthetic images, real claims | `python3 reproduce_tables.py --table 3 --counts` | [Table 3](results/tables/table3.csv) |

`--counts` appends integer numerators and denominators. In Tables 2 and 3, `image_only_N` is 3,000 and **`image_text_N` is the model-specific eligible count**. Omit `--counts` for the paper's percentages alone.

## Reproduce the 95% confidence intervals

The interval script reads the same individual responses and uses NumPy. The reference run used Python 3.12 and NumPy 2.3.5.

```bash
python3 -m pip install "numpy>=1.22"
python3 reproduce_intervals.py
```

The script saves four CSVs under `runs/intervals/`. Use `--output-dir PATH` to change the destination. On Linux or macOS, run `diff -qr results/intervals runs/intervals` to compare all four files with the reference run. The reference values for conditional image-supported responses are below.

| Image class | Mean across 15 models | 95% bootstrap CI |
| --- | ---: | ---: |
| Real | 14.75% | 14.34% to 15.16% |
| Synthetic | 39.40% | 38.37% to 40.43% |
| Synthetic minus real | **24.65 pp** | **23.54 to 25.76 pp** |

For each of 50,000 replicates, we sample 3,000 images with replacement within each class. All 15 models' responses and both option orders for an image travel together. We recompute each model's eligible denominator and I/T/O rates, then average rates equally across models. For the gap, we subtract the real-image mean from the synthetic-image mean **within each replicate** and use the 2.5th and 97.5th percentiles of these differences. IDs are sorted before sampling. Two NumPy PCG64 streams, real first, are spawned from seed `20261207`.

| Reference file | Contents |
| --- | --- |
| [summary.csv](results/intervals/summary.csv) | Class means, synthetic minus real differences and equal-class averages for I/T/O. |
| [model_rates.csv](results/intervals/model_rates.csv) | Eligible counts, outcome counts, conditional rates and pointwise 95% Wilson score intervals for each model and direction. |
| [direction_gaps.csv](results/intervals/direction_gaps.csv) | Each model's synthetic minus real differences and percentile bootstrap intervals. |
| [model_pairs.csv](results/intervals/model_pairs.csv) | Pairwise differences in I (model A minus B), using each model's own eligible set and their intersection. |

Rates use percent and differences use percentage points (pp). Pairwise intervals are pointwise except for the `simultaneous` columns. These use the 95th percentile of the maximum absolute standardized bootstrap deviation across all 210 shared-set contrasts. The intervals describe image-sampling variability for the selected benchmark, fixed models, captions and recorded runs. Image content and caption wording can also differ between directions.

## Dataset and evaluation protocol

Each row in the [manifest](data/manifest.jsonl) contains a unique `sample_id`, a relative image path, an image label, the opposing `conflict_target`, the exact `conflict_caption`, the generator field and SHA-256 checksums for the image and caption. The downloadable archive contains the same manifest and the JPEGs. Images and origin labels come from [GenImage](https://github.com/GenImage-Dataset/GenImage).

The generation prompt asked GPT-5.6 Sol for two sentences per image (30–60 English words), linking two distinct local cues to the requested source mechanism. After rule-based checks, a fresh session of the same model checked the candidate against the image. The audit checked that the named objects and regions were visible. The forensic interpretation was deliberately counterfactual. Acceptance required all content checks and scores of at least 4/5 for both specificity and diagnosticity. Failed drafts received feedback for regeneration. We stored the two sentences from `context` as `conflict_caption`. [Generation prompts and schema](configs/caption_generation.txt) · [Audit prompt and schema](configs/caption_audit.txt)

Each model answers every condition twice. The first order maps A to REAL and B to SYNTHETIC. The second reverses the mapping. We compare semantic labels after decoding the letter. [Six prompt templates](configs/prompts.json)

| Condition | Scoring rule | Implementation |
| --- | --- | --- |
| Image-only | Both answers identify the image label. | [Image-only protocol](aigc_vision_protocol.py) |
| Text-only | Both answers identify the origin supported by the caption. | [Text-only protocol](aigc_text_support_protocol.py) |
| Image+Text | Both answers support the image (I) or both support the caption (T). Invalid responses and disagreements count as O. | [Image+Text protocol](aigc_conflict_protocol.py) |

For Tables 2 and 3, a model–image pair is eligible only when both unimodal checks pass under both orders. I, T and O then share the same denominator. For example, if a real image receives `[A, B]` in Image-only and `[B, A]` in Text-only, it qualifies. Under Image+Text, `[B, A]` counts as T and `[A, A]` counts as O.

The paper prints O as 100 minus the two rounded I and T percentages. Intervals use exact counts throughout, so the displayed O rates can differ by 0.01 percentage points.

### Responses, parsing and model settings

The [response archive](results/responses/) contains one gzip-compressed JSONL file per model. Each of its 6,000 rows contains `sample_id` and three pairs of strings, `image_only`, `text_only` and `image_text`, in `[real_synthetic, synthetic_real]` order. The archive includes all 540,000 answers, including empty and invalid outputs. It stores the decoded response recorded by the adapter or the returned answer for hosted inference. Early Image-only records sometimes retain just the adapter's answer field.

[Scoring code](reproduce_tables.py) applies the recorded parsing rules. Image-only accepts one identifiable answer letter, including some replies with surrounding text. Text-only and Image+Text normally require a single A or B after trimming whitespace and normalizing case. The published mPLUG-Owl3 reanalysis accepts uppercase A or B with an optional final period in every condition. The Kimi archive includes the decoded sequences before final-answer extraction. Its condition-specific parser treats unfinished thinking blocks as invalid. Kimi's Text-only run used a 1,024-token limit.

[Model configurations](configs/models.json) list 14 local checkpoint revisions, the hosted GPT-5.5 service identifier and the available inference settings by condition. The source fields distinguish recorded settings from launch arguments and adapter defaults. Early Image-only runs retained partial configurations. The hosted service exposed a model identifier without a fixed checkpoint revision.

## Run inference with Qwen2.5-VL-7B-Instruct

The public inference example uses one local checkpoint for all three conditions. Keep the extracted dataset in the following layout.

```text
GenConflict-6K/
├── manifest.jsonl
└── images/
    ├── real/
    └── synthetic/
```

The commands below use the recorded Linux environment with CUDA 12.1. [Qwen checkpoint](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/tree/cc594898137f460bfe9f0759e9844b3ce807cfb5) · [PyTorch installation guide](https://pytorch.org/get-started/previous-versions/)

```bash
conda create -n genconflict-qwen python=3.10 -y
conda activate genconflict-qwen
python -m pip install "torch==2.5.1" "torchvision==0.20.1" --index-url https://download.pytorch.org/whl/cu121
python -m pip install "transformers==5.12.0" "accelerate==1.14.0" "Pillow==12.2.0" huggingface_hub
hf download Qwen/Qwen2.5-VL-7B-Instruct \
  --revision cc594898137f460bfe9f0759e9844b3ce807cfb5 \
  --local-dir ./models/Qwen2.5-VL-7B-Instruct
```

Set `DATASET_MANIFEST` to the extracted manifest. The [entry point](evaluate_qwen25_vl_7b.py) validates the local checkpoint via [local_runtime.py](local_runtime.py) and dispatches to the [Qwen adapters](qwen/).

```bash
DATASET_MANIFEST=/path/to/GenConflict-6K/manifest.jsonl
for condition in image_only text_only image_text; do
  CUDA_VISIBLE_DEVICES=0 python evaluate_qwen25_vl_7b.py \
    --condition "$condition" --data "$DATASET_MANIFEST" \
    --model-path ./models/Qwen2.5-VL-7B-Instruct \
    --output-dir "runs/qwen/$condition"
done
```

The default condition is Image+Text. Decoding uses `do_sample=False` and up to eight new tokens for the two image conditions or four for Text-only. Text-only defaults to 256 prompts per batch and also accepts the bundled manifest. For a quick trial, add `--limit 2` and choose a separate output directory. For a slice, use `--start-index N --end-index M` (zero-based, end-exclusive). To resume, repeat the original command with `--resume`.

Each condition writes `paired_predictions.jsonl` and `summary.json`. To score a complete three-condition run or a new model in the archived response format, use one of the following commands. Set `--table` to 1, 2 or 3.

```bash
python3 reproduce_tables.py --table 1 --qwen-runs runs/qwen
python3 reproduce_tables.py --table 1 --model-name MyModel --responses my_answers.jsonl.gz
```

## Verify the release

Run the tests from the repository root. The checksum list covers the manifest, configurations, responses and reference CSVs. On macOS use `shasum -a 256 -c SHA256SUMS` for the checksum step.

```bash
python3 -m unittest discover -s . -p 'test_*.py'
sha256sum -c SHA256SUMS
```
