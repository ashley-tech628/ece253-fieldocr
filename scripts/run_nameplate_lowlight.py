"""Controlled low-light restoration/OCR evaluation on the synthetic nameplate set.

Run validation first, select a method on validation accuracy, then inspect test.
The 1,000 variants originate from 30 independent AI-generated source scenes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from rapidocr_onnxruntime import RapidOCR
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_DATA = ROOT / "outputs" / "ECE253_synthetic_asset_1000_nameplates"
DEFAULT_OUTPUT = ROOT / "outputs" / "ECE253_nameplate_lowlight_results"
ZERO_DIR = HERE / "third_party" / "Zero-DCE" / "Zero-DCE_code"
METHODS = ("clean_reference", "raw", "clahe", "gamma_045", "gamma_045_clahe", "denoise_clahe", "zero_dce", "zero_dce_clahe")
SERIAL = re.compile(r"(?<![A-Z])([A-Z]{2})\s*[- ]?\s*(\d{4})(?!\d)")


def clahe(image: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def load_zero_dce(device: str) -> torch.nn.Module:
    import importlib.util

    spec = importlib.util.spec_from_file_location("zero_dce_official_model", ZERO_DIR / "model.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("Missing official Zero-DCE model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.enhance_net_nopool()
    weights = torch.load(ZERO_DIR / "snapshots" / "Epoch99.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    return model.to(device).eval()


@torch.inference_mode()
def torch_restore(image: np.ndarray, model: torch.nn.Module) -> np.ndarray:
    device = next(model.parameters()).device
    tensor = torch.from_numpy(image.copy()).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32) / 255.0
    output = model(tensor)[1]
    output = output.squeeze(0).permute(1, 2, 0).clamp(0, 1)
    return np.clip(np.rint(output.cpu().numpy() * 255), 0, 255).astype(np.uint8)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def gamma_045(image: np.ndarray) -> np.ndarray:
    lut = np.clip(np.rint(255 * (np.arange(256) / 255.0) ** 0.45), 0, 255).astype(np.uint8)
    return cv2.LUT(image, lut)


def extract_serial(lines: list[dict[str, object]]) -> tuple[str, float]:
    # Rule is independent of the expected label. A serial is two letters, a
    # separator, and four digits; model/power lines in this set do not match.
    candidates = []
    for line in lines:
        text = str(line["text"]).upper().replace("—", "-").replace("–", "-")
        marker = re.match(r"^\s*S\s*[/\\]\s*N\s*[-:]?\s*", text)
        if marker:
            text = text[marker.end():]
        else:
            # Only a standalone "SN " or "SN:" is a field marker. "SN-2735"
            # can itself be the serial and must not be stripped.
            text = re.sub(r"^\s*SN(?:\s+|:\s*)", "", text)
        for match in SERIAL.finditer(text):
            score = float(line["confidence"])
            if "S/N" in text or "SN" in text:
                score += 0.01
            candidates.append((score, f"{match.group(1)}-{match.group(2)}"))
    if not candidates:
        return "", 0.0
    confidence, serial = max(candidates)
    return serial, min(confidence, 1.0)


def recognize(ocr: RapidOCR, image: np.ndarray) -> tuple[str, float, list[dict[str, object]]]:
    result, _ = ocr(cv2.cvtColor(image, cv2.COLOR_RGB2BGR), use_det=True, use_cls=False)
    lines = [{"text": str(item[1]), "confidence": round(float(item[2]), 6)} for item in result] if result else []
    prediction, confidence = extract_serial(lines)
    return prediction, confidence, lines


def method_images(clean: np.ndarray, source: np.ndarray, zero_model: torch.nn.Module) -> dict[str, tuple[np.ndarray, float]]:
    output = {"clean_reference": (clean, 0.0), "raw": (source, 0.0)}
    for name in METHODS[2:]:
        start = time.perf_counter()
        if name == "clahe":
            restored = clahe(source)
        elif name == "gamma_045":
            restored = gamma_045(source)
        elif name == "gamma_045_clahe":
            restored = clahe(gamma_045(source))
        elif name == "denoise_clahe":
            denoised = cv2.fastNlMeansDenoisingColored(cv2.cvtColor(source, cv2.COLOR_RGB2BGR), None, 20, 20, 7, 21)
            restored = clahe(cv2.cvtColor(denoised, cv2.COLOR_BGR2RGB))
        elif name == "zero_dce":
            restored = torch_restore(source, zero_model)
        elif name == "zero_dce_clahe":
            restored = clahe(torch_restore(source, zero_model))
        else:
            raise ValueError(name)
        output[name] = (restored, (time.perf_counter() - start) * 1000)
    return output


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_example(path: Path, sample: dict[str, object], images: dict[str, tuple[np.ndarray, float]]) -> None:
    target_height = 210
    tiles = []
    for method, (image, _) in images.items():
        width = round(image.shape[1] * target_height / image.shape[0])
        view = Image.fromarray(image).resize((width, target_height), Image.Resampling.LANCZOS)
        tile = Image.new("RGB", (max(width, 250), target_height + 45), "white")
        tile.paste(view, (0, 32))
        ImageDraw.Draw(tile).text((5, 7), method, fill="black")
        tiles.append(tile)
    canvas = Image.new("RGB", (sum(tile.width for tile in tiles), max(tile.height for tile in tiles)), "white")
    x = 0
    for tile in tiles:
        canvas.paste(tile, (x, 0))
        x += tile.width
    canvas.save(path, quality=90)


def summarize(rows: list[dict[str, object]], output: Path, selected_split: str) -> None:
    summaries = []
    for split in ("val", "test"):
        for method in METHODS:
            subset = [r for r in rows if r["split"] == split and r["method"] == method]
            if not subset:
                continue
            count = len(subset)
            summaries.append({
                "split": split, "method": method, "images": count,
                "independent_scenes": len({r["scene"] for r in subset}),
                "serial_exact": sum(int(r["exact"]) for r in subset),
                "serial_exact_pct": round(100 * sum(int(r["exact"]) for r in subset) / count, 2),
                "serial_detected_pct": round(100 * sum(int(r["detected"]) for r in subset) / count, 2),
                "mean_psnr_db": round(float(np.mean([float(r["psnr_db"]) for r in subset])), 3),
                "mean_ssim": round(float(np.mean([float(r["ssim"]) for r in subset])), 4),
                "median_restore_ms": round(float(np.median([float(r["restore_ms"]) for r in subset])), 2),
                "median_ocr_ms": round(float(np.median([float(r["ocr_ms"]) for r in subset])), 2),
            })
    if summaries:
        write_csv(output / "summary.csv", summaries)

    validation = [r for r in summaries if r["split"] == "val"]
    selectable = [r for r in validation if r["method"] != "clean_reference"]
    selected = max(selectable, key=lambda r: (r["serial_exact"], -METHODS.index(str(r["method"]))))["method"] if selectable else "not_available"
    scene_rows = []
    for split in ("val", "test"):
        for scene in sorted({str(r["scene"]) for r in rows if r["split"] == split}):
            for method in METHODS:
                subset = [r for r in rows if r["split"] == split and r["scene"] == scene and r["method"] == method]
                if subset:
                    scene_rows.append({"split": split, "scene": scene, "method": method,
                        "images": len(subset), "exact": sum(int(r["exact"]) for r in subset),
                        "exact_pct": round(100 * sum(int(r["exact"]) for r in subset) / len(subset), 2)})
    if scene_rows:
        write_csv(output / "per_scene_summary.csv", scene_rows)

    report = [
        "# Synthetic nameplate low-light evaluation", "",
        "Data: 30 AI-generated source scenes and serials; 1,000 exposure/geometry variants. This is not 1,000 independent photographs.",
        "Only pre-defined nameplate crops are evaluated; localization is assumed, while OCR text detection and recognition run inside each crop.",
        "The low-light images are simulated. This experiment does not establish performance on physically photographed low-light equipment.", "",
        f"Method chosen from validation by serial exact-match count (ties use declared method order): **{selected}**.",
        "No test labels are used to choose the method. Gamma exponent 0.45 and CLAHE settings are fixed in code.", "",
        "| Split | Method | Exact | Detection | PSNR dB | SSIM | Scenes |", "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        report.append(f"| {row['split']} | {row['method']} | {row['serial_exact']}/{row['images']} ({row['serial_exact_pct']}%) | {row['serial_detected_pct']}% | {row['mean_psnr_db']} | {row['mean_ssim']} | {row['independent_scenes']} |")
    report += ["", "Scene-level exact rates are in `per_scene_summary.csv`. With only three independent scenes in each of validation and test, image-level confidence intervals would exaggerate precision.",
        "OCR extraction uses the first/highest-confidence two-letter/four-digit code pattern in detected text; it does not use the ground truth to pick a prediction.",
        "Synthetic source text was visually audited; individual characters can remain ambiguous.", ""]
    (output / "report.md").write_text("\n".join(report), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--splits", default="val,test", help="Comma-separated split names; normally val,test")
    parser.add_argument("--limit-per-scene", type=int, default=0, help="Pilot only: max variants per independent source scene")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--examples-per-split", type=int, default=3)
    args = parser.parse_args()
    splits = set(args.splits.split(","))
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with (args.data / "manifest.csv").open(newline="", encoding="utf-8") as stream:
        manifest_rows = list(csv.DictReader(stream))
    selected = [r for r in manifest_rows if r["split"] in splits]
    if args.limit_per_scene:
        counts: Counter[str] = Counter()
        retained = []
        for row in selected:
            key = f"{row['split']}:{row['scene']}"
            if counts[key] < args.limit_per_scene:
                retained.append(row)
                counts[key] += 1
        selected = retained
    if not selected:
        parser.error("No records selected")
    zero_model = load_zero_dce(args.device)
    ocr = RapidOCR()
    rows: list[dict[str, object]] = []
    examples: Counter[str] = Counter()
    start_all = time.perf_counter()
    for position, record in enumerate(selected, 1):
        clean = read_rgb(args.data / record["clean_crop"])
        dark = read_rgb(args.data / record["low_light_crop"])
        if clean.shape != dark.shape:
            raise ValueError(f"Unaligned crops for sample {record['sample_id']}")
        images = method_images(clean, dark, zero_model)
        for method, (image, restore_ms) in images.items():
            started = time.perf_counter()
            prediction, confidence, lines = recognize(ocr, image)
            ocr_ms = (time.perf_counter() - started) * 1000
            rows.append({
                "sample_id": record["sample_id"], "scene": record["scene"], "split": record["split"],
                "ground_truth": record["serial"], "method": method, "prediction": prediction,
                "exact": int(prediction == record["serial"]), "detected": int(bool(prediction)),
                "confidence": round(confidence, 6), "ocr_lines_json": json.dumps(lines, ensure_ascii=False),
                "psnr_db": round(float(peak_signal_noise_ratio(clean, image, data_range=255)), 5),
                "ssim": round(float(structural_similarity(clean, image, data_range=255, channel_axis=2)), 6),
                "restore_ms": round(restore_ms, 3), "ocr_ms": round(ocr_ms, 3),
            })
        if examples[record["split"]] < args.examples_per_split:
            make_example(args.output / f"example_{record['split']}_{record['sample_id']}.jpg", record, images)
            examples[record["split"]] += 1
        if position % 10 == 0 or position == len(selected):
            write_csv(args.output / "per_image_results.csv", rows)
            summarize(rows, args.output, args.splits)
            print(f"{position}/{len(selected)} images; {time.perf_counter()-start_all:.1f}s", flush=True)
    metadata = {
        "dataset": "AI-generated equipment scenes, simulated paired low light", "data_root": str(args.data),
        "manifest_sha256": sha256(args.data / "manifest.csv"), "source_scenes": 30,
        "independent_scenes_evaluated": len({r["scene"] for r in selected}),
        "variants_evaluated": len(selected), "splits": sorted(splits),
        "limit_per_scene": args.limit_per_scene, "methods": METHODS,
        "clahe": "Lab luminance; clipLimit=2.0; tileGridSize=(8,8)",
        "gamma": 0.45, "zero_dce_checkpoint_sha256": sha256(ZERO_DIR / "snapshots" / "Epoch99.pth"),
        "denoise": "OpenCV fastNlMeansDenoisingColored, h=20, hColor=20, template=7, search=21; then CLAHE",
        "ocr": "RapidOCR ONNX Runtime PP-OCRv4, detection enabled and angle classifier disabled; same model in every condition",
        "input": "provided crop around nameplate; geometric alignment with clean reference",
        "selection": "highest validation exact count; tie by declared method order; no test tuning",
        "hardware": platform.platform(), "torch": torch.__version__, "opencv": cv2.__version__,
        "device": args.device, "torch_threads": 4, "runtime_s": round(time.perf_counter()-start_all, 2),
    }
    (args.output / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
