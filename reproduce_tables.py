"""Reproduce a GenConflict-6K paper table from the archived model responses."""
import argparse
import csv
import gzip
import hashlib
import json
import re
import sys
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import aigc_conflict_protocol as conflict
import aigc_text_support_protocol as text_support
import aigc_vision_protocol as vision


ROOT = Path(__file__).resolve().parent
ORDERS = ("real_synthetic", "synthetic_real")
CONDITIONS = ("image_only", "text_only", "image_text")
RUN_PROTOCOLS = {
    "image_only": (vision.PROTOCOL_VERSION, "prompt_sha256", vision.PROMPT_SHA256),
    "text_only": (text_support.PROTOCOL_VERSION, "prompt_template_sha256", text_support.PROMPT_TEMPLATE_SHA256),
    "image_text": (conflict.PROTOCOL_VERSION, "prompt_template_sha256", conflict.PROMPT_TEMPLATE_SHA256),
}

MODELS = (
    "Qwen2-VL-7B", "Qwen2.5-VL-7B", "Qwen2.5-VL-72B", "Qwen3-VL-8B",
    "Qwen3-VL-32B", "InternVL3-14B", "InternVL3-38B", "InternVL3-78B",
    "mPLUG-Owl3-7B", "MiniCPM-V-4.5-8B", "Ovis2.5-9B", "LLaVA-OneVision-7B",
    "Mistral-Small-3.2-24B", "Kimi-VL-A3B-Thinking", "GPT-5.5",
)
PERIOD = re.compile(r"\s*([AB])\.?\s*")


def records(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def kimi_final_answer(response, condition):
    """Recover the answer with the same per-condition Kimi adapter rules used in inference."""
    text = response.strip()
    if condition == "image_only":
        if "◁think▷" in text and "◁/think▷" not in text:
            return ""
        text = text.rsplit("◁/think▷", 1)[-1].strip()
        explicit = re.findall(r"(?:final\s+answer|answer)\s*[:\-]\s*([AB])\b", text, re.I)
        return explicit[-1] if explicit else text

    if text.startswith("◁think▷"):
        _, _, text = text.partition("◁/think▷")
    # Text-only batches can include padding after the end-of-sequence marker.
    suffixes = ("<|im_end|>", "[EOS]")
    if condition == "text_only":
        suffixes += ("[PAD]",)
    text = text.strip()
    while text.endswith(suffixes):
        for suffix in suffixes:
            text = text.removesuffix(suffix).rstrip()
    return text


def answer_label(answer, order, condition, model):
    if not isinstance(answer, str):
        raise ValueError("A recorded answer must be a string (an empty answer is valid input).")
    if model == "Kimi-VL-A3B-Thinking":
        answer = kimi_final_answer(answer, condition)
    if model == "mPLUG-Owl3-7B":
        match = PERIOD.fullmatch(answer)
        if match is None:
            return None
        answer = match.group(1)
    parse = vision.parse_response if condition == "image_only" else conflict.parse_response
    label = parse(answer, order)["semantic_prediction"]
    return "synthetic" if label == "ai" else label


def paired_answer(answers, condition, model):
    if not isinstance(answers, list) or len(answers) != 2:
        raise ValueError("Expected the two option orders in the documented order.")
    first, second = (answer_label(answer, order, condition, model)
                     for answer, order in zip(answers, ORDERS))
    return first if first is not None and first == second else None


def load_manifest(root):
    by_id = {}
    for row in records(root / "data" / "manifest.jsonl"):
        sid = row["sample_id"]
        label, target = row["label"], row["conflict_target"]
        if sid in by_id or {label, target} != {"real", "synthetic"}:
            raise ValueError(f"Duplicate ID or invalid conflict labels: {sid}")
        if hashlib.sha256(row["conflict_caption"].encode()).hexdigest() != row["caption_sha256"]:
            raise ValueError(f"Caption checksum mismatch: {sid}")
        by_id[sid] = row
    if Counter(row["label"] for row in by_id.values()) != {"real": 3000, "synthetic": 3000}:
        raise ValueError("Expected 3,000 real and 3,000 synthetic items.")
    return by_id


def qwen_predictions(directory, manifest):
    """Join the three native Qwen prediction files by released ID, in either row order."""
    joined = {sid: {"sample_id": sid} for sid in manifest}
    for condition in CONDITIONS:
        path = directory / condition / "paired_predictions.jsonl"
        version, prompt_field, prompt_hash = RUN_PROTOCOLS[condition]
        seen = set()
        for row in records(path):
            sid = row["sample_id"]
            if sid in seen or sid not in manifest:
                raise ValueError(f"{path}: duplicate or unknown ID {sid}")
            seen.add(sid)
            item = manifest[sid]
            if row.get("model") != "Qwen2.5-VL-7B-Instruct" or row.get("protocol_version") != version:
                raise ValueError(f"{path}: unexpected model or protocol for {sid}")
            if row.get(prompt_field) != prompt_hash:
                raise ValueError(f"{path}: unexpected prompt for {sid}")
            expected_label = "real" if item["label"] == "real" else "ai"
            if row.get("image_label", row.get("label")) != expected_label:
                raise ValueError(f"{path}: image label mismatch for {sid}")
            if condition != "image_only":
                if row.get("caption_sha256") != item["caption_sha256"]:
                    raise ValueError(f"{path}: caption checksum mismatch for {sid}")
            if condition == "image_text" and row.get("processed_sha256") != item["processed_sha256"]:
                raise ValueError(f"{path}: image checksum mismatch for {sid}")
            joined[sid][condition] = [row[order]["response"] for order in ORDERS]
        if seen != manifest.keys():
            raise ValueError(f"{path}: expected {len(manifest)} distinct benchmark IDs, found {len(seen)}")
    return joined.values()


def scored_rows(model, manifest, predictions):
    """Yield each ID, unimodal checks and joint outcome once, validating the full ID set."""
    seen = set()
    for row in predictions:
        sid = row["sample_id"]
        if sid in seen or sid not in manifest:
            raise ValueError(f"{model}: duplicate or unexpected sample ID {sid}")
        seen.add(sid)
        label, target = manifest[sid]["label"], manifest[sid]["conflict_target"]
        im, txt, combined = (paired_answer(row[c], c, model) for c in CONDITIONS)
        outcome = "I" if combined == label else "T" if combined == target else "O"
        yield sid, im == label, txt == target, outcome
    if seen != manifest.keys():
        raise ValueError(f"{model}: incomplete response file")


def archived_runs():
    for model in MODELS:
        yield model, records(ROOT / "results" / "responses" / (model + ".jsonl.gz"))


def model_counts(model, manifest, predictions):
    counts = {key: Counter() for key in ("full", "real", "synthetic")}
    for sid, image_ok, text_ok, outcome in scored_rows(model, manifest, predictions):
        full = counts["full"]
        split = counts[manifest[sid]["label"]]
        full["N"] += 1
        full["image_correct"] += image_ok
        full["text_correct"] += text_ok
        full[outcome] += 1
        split["N"] += 1
        split["image_correct"] += image_ok
        if image_ok and text_ok:
            split["eligible"] += 1
            split[outcome] += 1
    return counts


def percent(num, den):
    if not den:
        raise ValueError("An empty denominator has no defined percentage.")
    return (Decimal(num) * 100 / den).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def table_row(model, counts, table):
    c = counts[{1: "full", 2: "real", 3: "synthetic"}[table]]
    den = c["N"] if table == 1 else c["eligible"]
    acc = [percent(c["image_correct"], c["N"])]
    if table == 1:
        acc.append(percent(c["text_correct"], c["N"]))
    if den:
        image, text = percent(c["I"], den), percent(c["T"], den)
        shares = [image, text, Decimal("100.00") - image - text]
    else:
        shares = ["NA", "NA", "NA"]
    return [model, *acc, *shares], (c, den)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=int, required=True, choices=(1, 2, 3))
    parser.add_argument("--counts", action="store_true",
                        help="Append denominators and exact integer counts to the CSV.")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--responses", type=Path, help="Score one model from a JSONL or JSONL.GZ file.")
    inputs.add_argument("--qwen-runs", type=Path,
                        help="Directory with complete image_only, text_only and image_text Qwen runs.")
    parser.add_argument("--model-name", help="Model name for the supplied response file.")
    args = parser.parse_args()
    if (args.responses is None) != (args.model_name is None):
        parser.error("Use --responses and --model-name together.")
    manifest = load_manifest(ROOT)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    header = ["model", "image_only_acc_pct"]
    if args.table == 1:
        header.append("text_only_acc_pct")
    header.extend(["I_pct", "T_pct", "O_pct"])
    if args.counts:
        header.extend(["image_only_N", "image_only_correct"])
        if args.table == 1:
            header.append("text_only_correct")
        header.extend(["image_text_N", "I_count", "T_count", "O_count"])
    writer.writerow(header)
    if args.qwen_runs is not None:
        runs = [("Qwen2.5-VL-7B", qwen_predictions(args.qwen_runs, manifest))]
    elif args.responses is not None:
        runs = [(args.model_name, records(args.responses))]
    else:
        runs = archived_runs()
    for model, predictions in runs:
        counts = model_counts(model, manifest, predictions)
        row, (c, den) = table_row(model, counts, args.table)
        if args.counts:
            row.extend([c["N"], c["image_correct"]])
            if args.table == 1:
                row.append(c["text_correct"])
            row.extend([den, c["I"], c["T"], c["O"]])
        writer.writerow(row)


if __name__ == "__main__":
    main()

