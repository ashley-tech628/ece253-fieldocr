"""DataHub-only TrOCR adaptation on LSTR train, fresh disjoint LSTR test words.

This is an exploratory OCR-recognizer extension of the existing low-light
restoration + OCR proposal. The LSTR/ESTR paper already studies TrOCR fine-tuning;
this experiment is not a global novelty claim. The 60 ESTR images were already
inspected in the preceding project run and cannot be confirmatory here.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from run_lstr_pair_training import (REPO, TRAIN_FILES, TEST_FILES, ZipImages, ensure_files,
                                    gate, nlm_clahe, normalize, records, recognize, resize_word)
from run_nameplate_lowlight import clahe, load_zero_dce, torch_restore


HERE = Path(__file__).resolve().parent
MODEL_ID = "microsoft/trocr-small-printed"
SEED = 2532045


def save(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class TextPairs(Dataset):
    def __init__(self, rows: list[dict[str, str]], low: ZipImages, processor: object):
        self.rows, self.low, self.processor = rows, low, processor

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.rows[index]
        image = Image.fromarray(resize_word(self.low.image(row["low_light"])))
        pixels = self.processor(images=image, return_tensors="pt").pixel_values[0]
        ids = self.processor.tokenizer(row["label"], padding="max_length", max_length=32,
                                       truncation=True, return_tensors="pt").input_ids[0]
        ids[ids == self.processor.tokenizer.pad_token_id] = -100
        return {"pixel_values": pixels, "labels": ids}


@torch.inference_mode()
def trocr_predict(model: object, processor: object, images: list[np.ndarray], device: str,
                  batch_size: int = 8) -> list[str]:
    output: list[str] = []
    model.eval()
    for start in range(0, len(images), batch_size):
        batch = [Image.fromarray(image) for image in images[start:start+batch_size]]
        pixels = processor(images=batch, return_tensors="pt").pixel_values.to(device)
        tokens = model.generate(pixels, max_new_tokens=32, num_beams=1)
        output.extend(processor.batch_decode(tokens, skip_special_tokens=True))
    return [text.strip() for text in output]


def validate(model: object, processor: object, rows: list[dict[str, str]], low: ZipImages,
             device: str) -> int:
    images = [resize_word(low.image(row["low_light"])) for row in rows]
    predictions = trocr_predict(model, processor, images, device)
    return sum(normalize(p) == normalize(row["label"]) for p, row in zip(predictions, rows))


def train(model: object, processor: object, data: Path, output: Path,
          epochs: int, batch_size: int, accumulation: int, device: str) -> tuple[Path, list[dict[str, object]]]:
    rows = records(data / "train.jsonl")
    assert len(rows) == 11273 and len({row["id"] for row in rows}) == len(rows)
    ordered = sorted(rows, key=lambda row: hashlib.sha256(row["id"].encode()).hexdigest())
    heldout = ordered[:1127]
    training = ordered[1127:]
    validation = heldout[:200]
    low = ZipImages(data / "low_light_train.zip")
    loader = DataLoader(TextPairs(training, low, processor), batch_size=batch_size,
                        shuffle=True, num_workers=0, pin_memory=True)
    original_exact = validate(model, processor, validation, low, device)
    print(f"Pretrained TrOCR train-split validation: {original_exact}/{len(validation)}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.01)
    scaler = torch.cuda.amp.GradScaler()
    best = -1
    best_path = output / "trocr_small_lstr_best.pt"
    history: list[dict[str, object]] = []
    model.config.use_cache = False
    for epoch in range(1, epochs + 1):
        model.train()
        start = time.perf_counter()
        total = 0.0
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(loader, 1):
            pixels = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device)
            with torch.cuda.amp.autocast():
                loss = model(pixel_values=pixels, labels=labels).loss
            total += float(loss.detach().item()) * len(pixels)
            scaler.scale(loss / accumulation).backward()
            if step % accumulation == 0 or step == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
        exact = validate(model, processor, validation, low, device)
        row = {"epoch": epoch, "training_samples": len(training),
               "validation_samples": len(heldout), "ocr_validation_samples": len(validation),
               "pretrained_validation_exact": original_exact, "finetuned_validation_exact": exact,
               "train_loss": round(total / len(training), 5),
               "epoch_seconds": round(time.perf_counter()-start, 1)}
        history.append(row)
        save(output / "training_history.csv", history)
        print(row, flush=True)
        if exact > best:
            best = exact
            torch.save({"model": model.state_dict(), "epoch": epoch, "validation_exact": exact}, best_path)
    return best_path, history


def select_fresh_test(rows: list[dict[str, str]], excluded_path: Path,
                      count: int) -> list[dict[str, str]]:
    excluded = set(json.loads(excluded_path.read_text(encoding="utf-8")))
    eligible = [row for row in rows if row["id"] not in excluded]
    assert len(eligible) >= count and len({row["id"] for row in rows}) == len(rows)
    chosen = random.Random(SEED).sample(eligible, count)
    assert not ({row["id"] for row in chosen} & excluded)
    return sorted(chosen, key=lambda row: row["id"])


def evaluate(name: str, rows: list[dict[str, str]], low: ZipImages,
             pretrained: object, tuned: object, processor: object,
             rapid: object, zero: object, device: str, out: Path) -> list[dict[str, object]]:
    # Recognition geometry and exact-text normalization match the prior study.
    output: list[dict[str, object]] = []
    for start in range(0, len(rows), 32):
        group = rows[start:start+32]
        images = [resize_word(low.image(row["low_light"])) for row in group]
        pred_pre = trocr_predict(pretrained, processor, images, device)
        pred_tuned = trocr_predict(tuned, processor, images, device)
        for row, image, a, b in zip(group, images, pred_pre, pred_tuned):
            variants = {"raw": image, "clahe": clahe(image),
                        "denoise_clahe": nlm_clahe(image), "zero_dce": torch_restore(image, zero)}
            candidates: dict[str, dict[str, object]] = {}
            for method, variant in variants.items():
                prediction, confidence, _ = recognize(rapid, variant)
                candidates[method] = {"prediction": prediction, "confidence": confidence, "branch": method}
            candidates["old_rapid_gate"] = gate(candidates, ("raw", "clahe", "denoise_clahe", "zero_dce"))
            predictions = {"old_rapid_gate": str(candidates["old_rapid_gate"]["prediction"]),
                           "pretrained_trocr": a, "finetuned_trocr": b}
            for method, prediction in predictions.items():
                output.append({"split": name, "id": row["id"], "label": row["label"],
                               "method": method, "prediction": prediction,
                               "exact": int(normalize(prediction) == normalize(row["label"]))})
        save(out / f"{name}_per_image.csv", output)
        print(f"{name}: {min(start+32,len(rows))}/{len(rows)}", flush=True)
    return output


def summarize(rows: list[dict[str, object]], out: Path) -> None:
    table = []
    pairs = []
    for split in sorted({str(row["split"]) for row in rows}):
        part = [r for r in rows if r["split"] == split]
        index = {(str(r["id"]), str(r["method"])): r for r in part}
        ids = sorted({str(r["id"]) for r in part})
        for method in ("old_rapid_gate", "pretrained_trocr", "finetuned_trocr"):
            sample = [index[i,method] for i in ids]
            table.append({"split": split, "method": method, "samples": len(ids),
                          "exact": sum(int(r["exact"]) for r in sample),
                          "exact_pct": round(100 * np.mean([int(r["exact"]) for r in sample]), 2)})
        for left, right in (("finetuned_trocr", "pretrained_trocr"),
                            ("finetuned_trocr", "old_rapid_gate")):
            delta = np.array([int(index[i,left]["exact"]) - int(index[i,right]["exact"]) for i in ids])
            rng = np.random.default_rng(2532046)
            draws = rng.integers(0, len(ids), size=(5000, len(ids)))
            estimates = delta[draws].mean(1)
            pairs.append({"split": split, "left": left, "right": right, "samples": len(ids),
                          "difference_pp": round(100 * float(delta.mean()), 2),
                          "ci_low_pp": round(100 * float(np.quantile(estimates,.025)), 2),
                          "ci_high_pp": round(100 * float(np.quantile(estimates,.975)), 2),
                          "rescued": int((delta>0).sum()), "harmed": int((delta<0).sum())})
    save(out / "summary.csv", table)
    save(out / "paired_differences.csv", pairs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data" / "lstr")
    parser.add_argument("--output", type=Path, default=HERE / "runs" / "lstr_trocr_finetune")
    parser.add_argument("--excluded-ids", type=Path, default=HERE / "lstr_previous_test_ids.json")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--accumulation", type=int, default=4)
    parser.add_argument("--test-count", type=int, default=1000)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("A DataHub CUDA GPU is required for TrOCR training")
    device = "cuda"
    from transformers import AutoImageProcessor, AutoTokenizer, TrOCRProcessor, VisionEncoderDecoderModel
    from huggingface_hub import model_info
    hashes = ensure_files(args.data, TRAIN_FILES)
    # This checkpoint ships a SentencePiece model. Construct its slow
    # tokenizer explicitly: the fast-tokenizer conversion path can otherwise
    # try to import tiktoken and fail before training starts.
    processor = TrOCRProcessor(
        image_processor=AutoImageProcessor.from_pretrained(MODEL_ID),
        tokenizer=AutoTokenizer.from_pretrained(MODEL_ID, use_fast=False),
    )
    # Keep the reference model on CPU while training to save DataHub GPU memory.
    pretrained = VisionEncoderDecoderModel.from_pretrained(MODEL_ID).eval()
    model = VisionEncoderDecoderModel.from_pretrained(MODEL_ID).to(device)
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.eos_token_id = processor.tokenizer.sep_token_id
    checkpoint, history = train(model, processor, args.data, args.output, args.epochs,
                                args.batch_size, args.accumulation, device)
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(saved["model"])
    model.eval()
    pretrained.to(device)
    hashes.update(ensure_files(args.data, TEST_FILES))
    selected = select_fresh_test(records(args.data / "test.jsonl"), args.excluded_ids, args.test_count)
    real = records(args.data / "test_real.jsonl")
    assert len(real) == 60
    from rapidocr_onnxruntime import RapidOCR
    rapid = RapidOCR()
    zero = load_zero_dce(device)
    lstr_low = ZipImages(args.data / "low_light_test.zip")
    real_low = ZipImages(args.data / "low_light_test_real.zip")
    rows = evaluate("fresh_lstr_test", selected, lstr_low, pretrained, model,
                    processor, rapid, zero, device, args.output)
    rows += evaluate("seen_estr_real", real, real_low, pretrained, model,
                     processor, rapid, zero, device, args.output)
    summarize(rows, args.output)
    try:
        model_revision = model_info(MODEL_ID).sha
    except Exception as error:
        model_revision = f"lookup unavailable: {type(error).__name__}"
    metadata = {"dataset": REPO, "dataset_sha256": hashes,
                "model": MODEL_ID, "model_revision": model_revision,
                "best_epoch": saved["epoch"], "checkpoint_sha256": sha256(checkpoint),
                "excluded_previous_test_ids_sha256": sha256(args.excluded_ids),
                "test_selection": f"{args.test_count} LSTR test IDs disjoint from prior 600; seed {SEED}",
                "real_test_caveat": "Same 60 ESTR samples as prior run; exploratory only",
                "training": "official LSTR train; first 1127 hash-sorted IDs held out, first 200 used for model selection",
                "input": "all methods first resize to 256x64 RGB; TrOCR processor then resizes for ViT",
                "epochs": args.epochs, "batch_size": args.batch_size,
                "gradient_accumulation": args.accumulation,
                "caveat": "TrOCR fine-tuning on LSTR is prior work in Fu et al. 2026, not a novel contribution"}
    (args.output / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
