"""Frozen recognizer baselines on unused LSTR test identities.

Public LSTR low-light words are paired with well-lit references. Synthetic
7-pixel directional blur is added in linear light for the blur/mixed arms.
This baseline comparison does not train or constitute a novel method.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from importlib.metadata import version
import json
import random
import re
import time
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

SEED = 2532087
CONDITIONS = ("low", "blur", "mixed")


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip()).casefold()


def edit_distance(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, char in enumerate(a, 1):
        current = [i]
        for j, other in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (char != other)))
        previous = current
    return previous[-1]


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Images:
    def __init__(self, path: Path):
        self.zf = ZipFile(path)
        self.members = {Path(n).name: n for n in self.zf.namelist()
                        if n.lower().endswith((".png", ".jpg", ".jpeg"))}

    def get(self, name: str) -> np.ndarray:
        member = self.members[Path(name).name]
        image = cv2.imdecode(np.frombuffer(self.zf.read(member), np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot decode {member}")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def fixed_size(image: np.ndarray) -> np.ndarray:
    return cv2.resize(image, (256, 64), interpolation=cv2.INTER_CUBIC)


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    x = rgb.astype(np.float32) / 255
    return np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, 1)
    y = np.where(x <= .0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - .055)
    return np.clip(np.rint(y * 255), 0, 255).astype(np.uint8)


def blur(image: np.ndarray, name: str) -> np.ndarray:
    digest = hashlib.sha256(name.encode()).digest()
    angle = (int.from_bytes(digest[:2], "big") % 180) * np.pi / 180
    size = 15
    kernel = np.zeros((size, size), np.uint8)
    center = (size - 1) / 2
    radius = 3
    dx, dy = radius * np.cos(angle), radius * np.sin(angle)
    cv2.line(kernel, (round(center - dx), round(center - dy)),
             (round(center + dx), round(center + dy)), 255, 1, cv2.LINE_AA)
    psf = kernel.astype(np.float32)
    psf /= psf.sum()
    return linear_to_srgb(cv2.filter2D(srgb_to_linear(image), -1, psf,
                                       borderType=cv2.BORDER_REFLECT_101))


def clahe(image: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def predict_rapid(model: object, image: np.ndarray) -> tuple[str, float]:
    result, _ = model(cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
                      use_det=False, use_cls=False)
    if not result:
        return "", 0.0
    return str(result[0][0]), float(result[0][1])


def predict_paddle(model: object, image: np.ndarray) -> tuple[str, float]:
    result = model.predict(input=cv2.cvtColor(image, cv2.COLOR_RGB2BGR), batch_size=1)
    first = next(iter(result), None)
    if first is None:
        return "", 0.0
    payload = first.json
    payload = payload.get("res", payload)
    return str(payload.get("rec_text", "")), float(payload.get("rec_score", 0.0))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/lstr"))
    parser.add_argument("--excluded", type=Path, default=Path("lstr_used_test_ids_1600.json"))
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--model", default="PP-OCRv6_medium_rec")
    parser.add_argument("--output", type=Path, default=Path("runs/lstr_strong_recognizer"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for filename in ("test.jsonl", "low_light_test.zip", "well_lit_test.zip"):
        if not (args.data / filename).is_file():
            parser.error(f"Missing {args.data / filename}; reuse the prior LSTR download")
    if not args.excluded.is_file():
        parser.error(f"Missing {args.excluded}")
    from rapidocr_onnxruntime import RapidOCR
    from paddleocr import TextRecognition

    all_rows = [json.loads(line) for line in (args.data / "test.jsonl").read_text(
        encoding="utf-8").splitlines() if line.strip()]
    excluded = set(json.loads(args.excluded.read_text(encoding="utf-8")))
    eligible = [r for r in all_rows if r["id"] not in excluded]
    if len(eligible) < args.count:
        parser.error(f"Only {len(eligible)} unused IDs, requested {args.count}")
    selected = sorted(random.Random(SEED).sample(eligible, args.count), key=lambda r: r["id"])
    if {r["id"] for r in selected} & excluded:
        raise AssertionError("Excluded source selected")
    low_archive = Images(args.data / "low_light_test.zip")
    well_archive = Images(args.data / "well_lit_test.zip")
    rapid = RapidOCR()
    paddle = TextRecognition(model_name=args.model, device=args.device)
    predictions = []
    started = time.perf_counter()
    for number, row in enumerate(selected, 1):
        low = fixed_size(low_archive.get(row["low_light"]))
        well = fixed_size(well_archive.get(row["well_lit"]))
        sources = {"low": low, "blur": blur(well, row["id"]),
                   "mixed": blur(low, row["id"])}
        for condition in CONDITIONS:
            raw = sources[condition]
            for view_name, view in (("raw", raw), ("clahe", clahe(raw))):
                for model_name, model_fn in (("rapidocr", lambda: predict_rapid(rapid, view)),
                                             (args.model, lambda: predict_paddle(paddle, view))):
                    before = time.perf_counter()
                    predicted, confidence = model_fn()
                    elapsed = 1000 * (time.perf_counter() - before)
                    gt = normalize(row["label"])
                    output = normalize(predicted)
                    predictions.append({"id": row["id"], "condition": condition,
                                        "view": view_name, "model": model_name,
                                        "ground_truth": row["label"], "prediction": predicted,
                                        "exact": int(output == gt),
                                        "edit_distance": edit_distance(output, gt),
                                        "gt_length": len(gt),
                                        "confidence": round(confidence, 5),
                                        "recognition_ms": round(elapsed, 2)})
        if number % 25 == 0 or number == len(selected):
            save_csv(args.output / "per_image.csv", predictions)
            print(f"{number}/{len(selected)}; {time.perf_counter()-started:.1f}s", flush=True)
    groups = defaultdict(list)
    for row in predictions:
        groups[(row["condition"], row["view"], row["model"])].append(row)
    summary = []
    for (condition, view, model_name), part in sorted(groups.items()):
        summary.append({"condition": condition, "view": view, "model": model_name,
                        "n": len(part), "exact": sum(r["exact"] for r in part),
                        "exact_pct": round(100 * np.mean([r["exact"] for r in part]), 2),
                        "cer": round(sum(r["edit_distance"] for r in part) /
                                     sum(r["gt_length"] for r in part), 4),
                        "median_recognition_ms": round(float(np.median(
                            [r["recognition_ms"] for r in part])), 1)})
    save_csv(args.output / "summary.csv", summary)
    info = {"source": "official LSTR test split; excludes 1600 prior evaluated IDs",
            "source_images": args.count, "excluded_ids": len(excluded),
            "source_sha256": {name: file_sha256(args.data / name) for name in
                              ("test.jsonl", "low_light_test.zip", "well_lit_test.zip")},
            "blur": "deterministic 7-pixel directional line in linear light; mixed blurs the official low-light image",
            "models": ["RapidOCR frozen", f"{args.model} frozen"],
            "package_versions": {name: version(name) for name in
                                 ("paddleocr", "paddlepaddle", "rapidocr_onnxruntime")},
            "notes": "model benchmark, not a novel method; pretrained model training overlap with LSTR source data not independently audited",
            "runtime_seconds": round(time.perf_counter() - started, 1)}
    (args.output / "run_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    lines = ["# Frozen recognizer comparison on unused LSTR test images", "",
             "All arms use the same source IDs and fixed image geometry. No parameter was tuned on this evaluation set.",
             "Pretrained-model overlap with LSTR source datasets has not been audited; interpret as a diagnostic benchmark.", "",
             "| Condition | View | Model | Exact | CER | Median recognition ms |",
             "|---|---|---|---:|---:|---:|"]
    for row in summary:
        lines.append(f"| {row['condition']} | {row['view']} | {row['model']} | "
                     f"{row['exact']}/{row['n']} ({row['exact_pct']}%) | "
                     f"{row['cer']} | {row['median_recognition_ms']} |")
    (args.output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
