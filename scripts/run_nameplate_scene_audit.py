"""Cross-domain OCR audit on 30 independent AI-generated equipment nameplates.

Three deterministic variants per source scene are selected without looking at
OCR outcomes. All method and gate parameters are frozen from public studies.
This is an exploratory synthetic-device audit, not a real-camera validation.
"""

from __future__ import annotations

import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from run_nameplate_lowlight import clahe, load_zero_dce, read_rgb, recognize, torch_restore


HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "nameplates"
OUT = HERE / "runs" / "nameplate_scene_audit"
MARGIN = 0.01
FIXED_H = 12.0
METHODS = ("clean_reference", "raw", "clahe", "zero_dce", "fixed_denoise_clahe")
SELECTORS = {
    "gate_without_denoise": ("raw", "clahe", "zero_dce"),
    "gate_fixed_denoise": ("raw", "clahe", "zero_dce", "fixed_denoise_clahe"),
}


def save(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fixed_denoise_clahe(image: np.ndarray) -> np.ndarray:
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    denoised = cv2.fastNlMeansDenoisingColored(bgr, None, FIXED_H, FIXED_H, 7, 21)
    return clahe(cv2.cvtColor(denoised, cv2.COLOR_BGR2RGB))


def choose(group: dict[str, dict[str, object]], methods: tuple[str, ...]) -> dict[str, object]:
    raw = group["raw"]
    alternatives = [group[name] for name in methods[1:]]
    best = max(alternatives, key=lambda item: (float(item["confidence"]), -methods.index(str(item["method"]))))
    return best if float(best["confidence"]) > float(raw["confidence"]) + MARGIN and float(best["confidence"]) >= 0.35 else raw


def scene_bootstrap(rows: list[dict[str, object]], left: str, right: str) -> dict[str, float]:
    by_scene: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_scene[str(row["scene"])][str(row["method"])].append(int(row["exact"]))
    scene_delta = np.array([np.mean(part[left]) - np.mean(part[right]) for part in by_scene.values()])
    rng = np.random.default_rng(2532030)
    draws = rng.integers(0, len(scene_delta), size=(5000, len(scene_delta)))
    estimates = scene_delta[draws].mean(axis=1)
    return {"scene_count": len(scene_delta), "macro_delta_pp": round(100 * float(scene_delta.mean()), 2),
        "ci_low_pp": round(100 * float(np.quantile(estimates, .025)), 2),
        "ci_high_pp": round(100 * float(np.quantile(estimates, .975)), 2)}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with (DATA / "manifest.csv").open(newline="", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    assert len(records) == 90 and len({r["scene"] for r in records}) == 30
    assert all(sum(r["scene"] == scene for r in records) == 3 for scene in {r["scene"] for r in records})
    model = load_zero_dce("cuda" if torch.cuda.is_available() else "cpu")
    from rapidocr_onnxruntime import RapidOCR
    ocr = RapidOCR()
    rows: list[dict[str, object]] = []
    start_all = time.perf_counter()
    for position, record in enumerate(records, 1):
        clean = read_rgb(DATA / record["clean_crop"])
        low = read_rgb(DATA / record["low_light_crop"])
        assert clean.shape == low.shape
        images = {"clean_reference": clean, "raw": low}
        times = {"clean_reference": 0.0, "raw": 0.0}
        for name in METHODS[2:]:
            start = time.perf_counter()
            if name == "clahe":
                image = clahe(low)
            elif name == "zero_dce":
                image = torch_restore(low, model)
            else:
                image = fixed_denoise_clahe(low)
            images[name] = image
            times[name] = (time.perf_counter() - start) * 1000
        group = {}
        for name in METHODS:
            start = time.perf_counter()
            prediction, confidence, lines = recognize(ocr, images[name])
            ocr_ms = (time.perf_counter() - start) * 1000
            row = {"sample_id": record["sample_id"], "scene": record["scene"], "serial": record["serial"],
                "original_split": record["split"], "method": name, "prediction": prediction,
                "exact": int(prediction == record["serial"]), "detected": int(bool(prediction)),
                "confidence": round(confidence, 6), "ocr_lines_json": json.dumps(lines, ensure_ascii=False),
                "psnr_db": "" if name == "clean_reference" else round(float(peak_signal_noise_ratio(clean, images[name], data_range=255)), 5),
                "ssim": round(float(structural_similarity(clean, images[name], data_range=255, channel_axis=2)), 6),
                "restore_ms": round(times[name], 3), "ocr_ms": round(ocr_ms, 3), "selected_branch": name}
            group[name] = row
            rows.append(row)
        for name, branches in SELECTORS.items():
            winner = choose(group, branches)
            chosen = dict(winner)
            chosen["method"] = name
            chosen["selected_branch"] = winner["method"]
            chosen["restore_ms"] = round(sum(float(group[x]["restore_ms"]) for x in branches), 3)
            chosen["ocr_ms"] = round(sum(float(group[x]["ocr_ms"]) for x in branches), 3)
            rows.append(chosen)
        if position % 10 == 0 or position == len(records):
            save(OUT / "per_image.csv", rows)
            print(f"{position}/{len(records)} variants; {time.perf_counter()-start_all:.1f}s", flush=True)
    summary = []
    for name in METHODS + tuple(SELECTORS):
        part = [r for r in rows if r["method"] == name]
        scene_rates = [np.mean([int(r["exact"]) for r in part if r["scene"] == scene]) for scene in sorted({r["scene"] for r in part})]
        summary.append({"method": name, "variants": len(part), "independent_scenes": len(scene_rates),
            "exact": sum(int(r["exact"]) for r in part),
            "micro_exact_pct": round(100 * np.mean([int(r["exact"]) for r in part]), 2),
            "macro_scene_exact_pct": round(100 * float(np.mean(scene_rates)), 2),
            "detected_pct": round(100 * np.mean([int(r["detected"]) for r in part]), 2),
            "median_restore_ms": round(float(np.median([float(r["restore_ms"]) for r in part])), 2),
            "median_ocr_ms": round(float(np.median([float(r["ocr_ms"]) for r in part])), 2)})
    save(OUT / "summary.csv", summary)
    comparisons = []
    for left, right in (("gate_fixed_denoise", "raw"), ("gate_fixed_denoise", "gate_without_denoise"),
                        ("fixed_denoise_clahe", "clahe")):
        comparisons.append({"left": left, "right": right, **scene_bootstrap(rows, left, right)})
    save(OUT / "scene_paired_differences.csv", comparisons)
    scene_summary = []
    for scene in sorted({r["scene"] for r in rows}):
        for name in METHODS + tuple(SELECTORS):
            part = [r for r in rows if r["scene"] == scene and r["method"] == name]
            scene_summary.append({"scene": scene, "serial": part[0]["serial"], "method": name,
                "exact": sum(int(r["exact"]) for r in part), "variants": len(part)})
    save(OUT / "per_scene_summary.csv", scene_summary)
    metadata = {"data": "30 AI-generated equipment nameplate source scenes; 3 prespecified variants per scene",
        "source_count": 30, "variants": 90, "selection": "first, median, last sample ID per scene, without OCR-based curation",
        "model_parameters": "official pretrained Zero-DCE; frozen RapidOCR PP-OCRv4",
        "gate_margin": MARGIN, "fixed_nlm_h": FIXED_H,
        "analysis": "all scenes exploratory; source-scene bootstrap, not independent image bootstrap",
        "runtime_seconds": round(time.perf_counter() - start_all, 2)}
    (OUT / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    report = ["# ECE253 equipment-nameplate cross-domain audit", "",
        "30 AI-generated source nameplates; 90 dark variants. This is synthetic equipment imagery, not physically photographed devices.",
        "Method, OCR model and 0.01 confidence margin were fixed from the prior public experiments. All 30 scenes are analyzed exploratorily.", "",
        "| Method | Exact variants | Scene-macro exact | Detection |", "|---|---:|---:|---:|"]
    for row in summary:
        report.append(f"| {row['method']} | {row['exact']}/{row['variants']} ({row['micro_exact_pct']}%) | {row['macro_scene_exact_pct']}% | {row['detected_pct']}% |")
    report += ["", "Scene-cluster paired comparisons are in `scene_paired_differences.csv`; per-scene results are in `per_scene_summary.csv`.",
        "Only three variants of each source are sampled; do not describe them as 90 independent devices or 90 unique serial numbers."]
    (OUT / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
