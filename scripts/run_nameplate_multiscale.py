"""Exploratory nameplate OCR rescue study on the 90 previously audited variants.

The crop-only arm uses the supplied approximate nameplate crop. The
annotated-quadrilateral arm is an *annotation-assisted ROI diagnostic* and is
never mixed into the crop-only arm or described as a full-image detector.

No OCR outcome or ground-truth serial is used to select a prediction. Because
these same 30 scenes were inspected in an earlier audit, all results here are
exploratory and require new scenes for confirmation.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from run_nameplate_lowlight import clahe, extract_serial, gamma_045, read_rgb


HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE / "data" / "nameplates"
DEFAULT_OUT = HERE / "runs" / "nameplate_multiscale"
SERIAL_MIN_CONFIDENCE = 0.35


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def denoise(image: np.ndarray) -> np.ndarray:
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    output = cv2.fastNlMeansDenoisingColored(bgr, None, 12, 12, 7, 21)
    return cv2.cvtColor(output, cv2.COLOR_BGR2RGB)


def upscale(image: np.ndarray, factor: float) -> np.ndarray:
    return cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)


def horizontal_bands(image: np.ndarray) -> list[np.ndarray]:
    # Fixed overlapping tiles; no label or annotated plate coordinates used.
    height = image.shape[0]
    windows = ((0.0, 0.65), (0.18, 0.83), (0.35, 1.0))
    return [image[int(a * height): max(int(b * height), int(a * height) + 1)] for a, b in windows]


def annotated_plate(image: np.ndarray, record: dict[str, str]) -> np.ndarray:
    # Dataset-provided quadrilateral is privileged localization information.
    # This arm estimates recognition upper bound *conditional on oracle ROI*.
    quad = np.asarray(json.loads(record["transformed_quad"]), dtype=np.float32)
    x0, y0, _, _ = json.loads(record["crop"])
    quad -= np.asarray([x0, y0], dtype=np.float32)
    top = np.linalg.norm(quad[1] - quad[0])
    bottom = np.linalg.norm(quad[2] - quad[3])
    left = np.linalg.norm(quad[3] - quad[0])
    right = np.linalg.norm(quad[2] - quad[1])
    width = max(32, round((top + bottom) / 2))
    height = max(16, round((left + right) / 2))
    target = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(quad, target)
    return cv2.warpPerspective(image, matrix, (width, height), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)


def ocr_read(ocr: object, image: np.ndarray) -> tuple[str, float, list[dict[str, object]], float]:
    start = time.perf_counter()
    result, _ = ocr(cv2.cvtColor(image, cv2.COLOR_RGB2BGR), use_det=True, use_cls=False)
    elapsed = 1000 * (time.perf_counter() - start)
    lines = [{"text": str(item[1]), "confidence": round(float(item[2]), 6)} for item in result] if result else []
    prediction, confidence = extract_serial(lines)
    return prediction, confidence, lines, elapsed


def choose(candidates: list[dict[str, object]]) -> dict[str, object]:
    eligible = [r for r in candidates if r["prediction"] and float(r["confidence"]) >= SERIAL_MIN_CONFIDENCE]
    if not eligible:
        return candidates[0]
    counts = Counter(str(r["prediction"]) for r in eligible)
    max_conf = {serial: max(float(r["confidence"]) for r in eligible if r["prediction"] == serial)
                for serial in counts}
    # Fixed voting rule; ties are resolved by confidence, then lexical order.
    chosen_serial = sorted(counts, key=lambda serial: (-counts[serial], -max_conf[serial], serial))[0]
    return max((r for r in eligible if r["prediction"] == chosen_serial), key=lambda r: float(r["confidence"]))


def arm(candidates: list[dict[str, object]], name: str, record: dict[str, str]) -> dict[str, object]:
    winner = choose(candidates)
    return {"sample_id": record["sample_id"], "scene": record["scene"],
            "serial": record["serial"], "arm": name, "prediction": winner["prediction"],
            "exact": int(winner["prediction"] == record["serial"]),
            "detected_serial": int(bool(winner["prediction"])),
            "any_text_lines": int(any(int(r["text_lines"]) > 0 for r in candidates)),
            "chosen_candidate": winner["candidate"], "confidence": winner["confidence"],
            "candidate_count": len(candidates),
            "any_candidate_correct": int(any(int(r["exact"]) for r in candidates)),
            "total_ocr_ms": round(sum(float(r["ocr_ms"]) for r in candidates), 2)}


def scene_ci(rows: list[dict[str, object]], left: str, right: str) -> dict[str, object]:
    by_scene: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_scene[str(row["scene"])][str(row["arm"])].append(int(row["exact"]))
    deltas = np.asarray([np.mean(v[left]) - np.mean(v[right]) for v in by_scene.values()])
    rng = np.random.default_rng(2532032)
    draws = rng.integers(0, len(deltas), size=(5000, len(deltas)))
    estimates = deltas[draws].mean(axis=1)
    return {"left": left, "right": right, "scenes": len(deltas),
            "difference_pp": round(100 * float(deltas.mean()), 2),
            "ci_low_pp": round(100 * float(np.quantile(estimates, 0.025)), 2),
            "ci_high_pp": round(100 * float(np.quantile(estimates, 0.975)), 2)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.data / "manifest.csv").open(newline="", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    assert len(records) == 90 and len({r["scene"] for r in records}) == 30
    from rapidocr_onnxruntime import RapidOCR
    ocr = RapidOCR()
    candidate_rows: list[dict[str, object]] = []
    arm_rows: list[dict[str, object]] = []
    start_all = time.perf_counter()
    for index, record in enumerate(records, 1):
        raw = read_rgb(args.data / record["low_light_crop"])
        clean = read_rgb(args.data / record["clean_crop"])
        assert raw.shape == clean.shape
        restored = {"raw": raw, "clahe": clahe(raw), "denoise_clahe": clahe(denoise(raw)),
                    "denoise_gamma_clahe": clahe(gamma_045(denoise(raw)))}
        current: list[dict[str, object]] = []

        def evaluate(name: str, image: np.ndarray, annotation: bool = False) -> None:
            prediction, confidence, lines, elapsed = ocr_read(ocr, image)
            row = {"sample_id": record["sample_id"], "scene": record["scene"],
                   "serial": record["serial"], "candidate": name,
                   "oracle_roi": int(annotation), "prediction": prediction,
                   "exact": int(prediction == record["serial"]),
                   "confidence": round(confidence, 6), "text_lines": len(lines),
                   "ocr_lines_json": json.dumps(lines, ensure_ascii=False),
                   "ocr_ms": round(elapsed, 2)}
            current.append(row)
            candidate_rows.append(row)

        # First three candidates reproduce baseline/near-baseline operations.
        evaluate("raw", raw)
        evaluate("clahe", restored["clahe"])
        evaluate("denoise_clahe", restored["denoise_clahe"])
        baseline = current[:3]
        arm_rows.append(arm([baseline[0]], "raw", record))
        arm_rows.append(arm([baseline[1]], "clahe", record))
        arm_rows.append(arm([baseline[2]], "denoise_clahe", record))
        evaluate("clean_reference", clean)
        arm_rows.append(arm([current[-1]], "clean_reference", record))

        # All of these use only the provided approximate crop (no ROI metadata).
        evaluate("denoise_gamma_clahe", restored["denoise_gamma_clahe"])
        for method in ("denoise_clahe", "denoise_gamma_clahe"):
            image = restored[method]
            evaluate(f"{method}_up2", upscale(image, 2))
            for band_index, band in enumerate(horizontal_bands(image), 1):
                evaluate(f"{method}_band{band_index}_up2", upscale(band, 2))
        deployable = [r for r in current if not r["oracle_roi"] and r["candidate"] != "clean_reference"]
        arm_rows.append(arm(deployable, "crop_multiscale_vote", record))

        # Diagnostic arm: known plate polygon is derived from dataset metadata.
        # It is *not* available for a new unannotated equipment photograph.
        for method in ("denoise_clahe", "denoise_gamma_clahe"):
            plate = annotated_plate(restored[method], record)
            evaluate(f"oracle_plate_{method}_up2", upscale(plate, 2), True)
        oracle = deployable + [r for r in current if r["oracle_roi"]]
        arm_rows.append(arm(oracle, "oracle_roi_plus_multiscale", record))
        if index % 10 == 0 or index == len(records):
            write_csv(args.output / "per_candidate.csv", candidate_rows)
            write_csv(args.output / "per_image.csv", arm_rows)
            print(f"{index}/{len(records)} samples; {time.perf_counter()-start_all:.1f}s", flush=True)

    summary = []
    for name in ("clean_reference", "raw", "clahe", "denoise_clahe", "crop_multiscale_vote", "oracle_roi_plus_multiscale"):
        part = [r for r in arm_rows if r["arm"] == name]
        summary.append({"arm": name, "images": len(part), "scenes": len({r["scene"] for r in part}),
                        "exact": sum(int(r["exact"]) for r in part),
                        "exact_pct": round(100 * np.mean([int(r["exact"]) for r in part]), 2),
                        "candidate_ceiling_pct": round(100 * np.mean([int(r["any_candidate_correct"]) for r in part]), 2),
                        "any_text_pct": round(100 * np.mean([int(r["any_text_lines"]) for r in part]), 2),
                        "serial_pattern_pct": round(100 * np.mean([int(r["detected_serial"]) for r in part]), 2),
                        "median_ocr_ms": round(float(np.median([float(r["total_ocr_ms"]) for r in part])), 2)})
    write_csv(args.output / "summary.csv", summary)
    comparisons = [scene_ci(arm_rows, "crop_multiscale_vote", "denoise_clahe"),
                   scene_ci(arm_rows, "crop_multiscale_vote", "raw"),
                   scene_ci(arm_rows, "oracle_roi_plus_multiscale", "crop_multiscale_vote")]
    write_csv(args.output / "scene_paired_differences.csv", comparisons)
    metadata = {"study": "Exploratory revisiting 30 previously inspected AI-generated equipment scenes",
                "data": "90 synthetic low-light variants; 3 per 30 unique source scenes and serials",
                "selection": "fixed multiscale candidates, serial-pattern confidence threshold and majority vote",
                "deployable_input": "approximate nameplate crop only; full-image plate localization is outside this arm",
                "oracle_roi": "uses annotated plate quadrilateral from dataset metadata; annotation-assisted diagnostic only",
                "candidate_ceiling": "GT-based diagnostic of whether any candidate was correct; never used to choose predictions",
                "model": "frozen RapidOCR PP-OCRv4", "runtime_seconds": round(time.perf_counter()-start_all, 2)}
    (args.output / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    report = ["# Exploratory low-light nameplate multiscale OCR", "",
              "These same AI-generated scenes were previously inspected. Results are exploratory, not independent confirmation.",
              "The oracle ROI arm uses the dataset's annotated plate quadrilateral and is not deployable without localization.", "",
              "| Arm | Exact serial | Any OCR text | Median OCR time |", "|---|---:|---:|---:|"]
    for row in summary:
        report.append(f"| {row['arm']} | {row['exact']}/{row['images']} ({row['exact_pct']}%) | {row['any_text_pct']}% | {row['median_ocr_ms']} ms |")
    report += ["", "Paired source-scene bootstrap comparisons are in `scene_paired_differences.csv`.",
               "All 90 variants, candidate predictions, OCR text and timing are in the CSVs."]
    (args.output / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
