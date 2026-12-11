"""Controlled public-data OCR study of low light, motion blur, and both.

The IIIT5K images are public cropped words. All degradations are synthetic.
The Wiener branch uses the *known synthetic PSF* and is an oracle diagnostic.
This experiment is not field validation or a substitute for self-collected data.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import platform
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import rapidocr_onnxruntime
import skimage
import torch
from PIL import Image
from rapidocr_onnxruntime import RapidOCR
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


ROOT = Path(__file__).resolve().parent
NAF_REPO = ROOT / "third_party" / "NAFNet"
ZERO_DIR = ROOT / "third_party" / "Zero-DCE" / "Zero-DCE_code"
NAF_CKPT = ROOT / "models" / "NAFNet-GoPro-width32.pth"
PARQUET = ROOT / "data" / "iiit5k_test.parquet"
METHODS = (
    "raw", "clahe", "zero_dce", "wiener_oracle", "nafnet",
    "clahe_then_wiener", "wiener_then_clahe",
    "clahe_then_nafnet", "nafnet_then_clahe",
    "zero_dce_then_wiener", "wiener_then_zero_dce",
    "zero_dce_then_nafnet", "nafnet_then_zero_dce",
)
PILOT_INDICES = {729, 1877, 1996, 2575, 2606}


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_zero_dce(device: str) -> torch.nn.Module:
    spec = importlib.util.spec_from_file_location("zero_dce_official_model", ZERO_DIR / "model.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load original Zero-DCE model")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.enhance_net_nopool()
    weights = torch.load(ZERO_DIR / "snapshots" / "Epoch99.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    return model.to(device).eval()


def load_nafnet(device: str) -> torch.nn.Module:
    sys.path.insert(0, str(NAF_REPO))
    from basicsr.models.archs.NAFNet_arch import NAFNet

    model = NAFNet(width=32, enc_blk_nums=[1, 1, 1, 28], middle_blk_num=1, dec_blk_nums=[1, 1, 1, 1])
    weights = torch.load(NAF_CKPT, map_location="cpu", weights_only=True)
    model.load_state_dict(weights["params"])
    return model.to(device).eval()


def resized_word(raw: bytes) -> np.ndarray:
    image = Image.open(io.BytesIO(raw)).convert("RGB")
    width, height = image.size
    new_width = max(32, min(512, round(width * 64 / height)))
    return np.asarray(image.resize((new_width, 64), Image.Resampling.BICUBIC)).copy()


def line_psf(length: int, angle_degrees: float) -> np.ndarray:
    size = length * 2 + 1
    psf = np.zeros((size, size), np.float32)
    center = length
    radius = (length - 1) / 2
    angle = np.deg2rad(angle_degrees)
    dx, dy = radius * np.cos(angle), radius * np.sin(angle)
    point1 = (round(center - dx), round(center - dy))
    point2 = (round(center + dx), round(center + dy))
    cv2.line(psf, point1, point2, 1, 1, cv2.LINE_AA)
    psf /= psf.sum()
    return psf


def psf_otf(psf: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    canvas = np.zeros(shape, np.float32)
    ph, pw = psf.shape
    canvas[:ph, :pw] = psf
    canvas = np.roll(canvas, (-(ph // 2), -(pw // 2)), axis=(0, 1))
    return np.fft.fft2(canvas)


def circular_blur(image: np.ndarray, transfer: np.ndarray) -> np.ndarray:
    result = np.empty_like(image, dtype=np.float32)
    for channel in range(3):
        result[:, :, channel] = np.fft.ifft2(np.fft.fft2(image[:, :, channel]) * transfer).real
    return result


def wiener_oracle(image: np.ndarray, transfer: np.ndarray, k: float = 0.003) -> np.ndarray:
    y = image.astype(np.float32) / 255.0
    inverse = np.conj(transfer) / (np.abs(transfer) ** 2 + k)
    result = np.empty_like(y)
    for channel in range(3):
        result[:, :, channel] = np.fft.ifft2(np.fft.fft2(y[:, :, channel]) * inverse).real
    return np.clip(np.rint(result * 255), 0, 255).astype(np.uint8)


def clahe(image: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


@torch.inference_mode()
def torch_restore(image: np.ndarray, model: torch.nn.Module, *, zero_dce: bool) -> np.ndarray:
    device = next(model.parameters()).device
    tensor = torch.from_numpy(image.copy()).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32) / 255.0
    output = model(tensor)
    if zero_dce:
        output = output[1]
    output = output.squeeze(0).permute(1, 2, 0).clamp(0, 1)
    return np.clip(np.rint(output.cpu().numpy() * 255), 0, 255).astype(np.uint8)


def synthetic_inputs(clean: np.ndarray, seed: int) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, float]]:
    rng = np.random.default_rng(seed)
    height, width = clean.shape[:2]
    yy, xx = np.mgrid[0:height, 0:width]
    x = xx / max(1, width - 1)
    y = yy / max(1, height - 1)
    shadow_x = rng.uniform(0.25, 0.75)
    shadow = 1.0 - 0.4 * np.exp(-(((x - shadow_x) / 0.24) ** 2 + ((y - 0.5) / 0.5) ** 2))
    illumination = (0.28 + 0.15 * x + 0.04 * y) * shadow
    clean_float = clean.astype(np.float32) / 255.0
    low_radiance = clean_float * illumination[:, :, None]
    length = int(rng.choice([7, 9, 11]))
    angle = float(rng.choice([15, 45, 75, 105, 135, 165]))
    transfer = psf_otf(line_psf(length, angle), (height, width))

    def noisy(image: np.ndarray, photon_scale: float, read_sigma: float) -> np.ndarray:
        image = np.clip(image, 0, 1)
        shot = rng.poisson(image * photon_scale).astype(np.float32) / photon_scale
        read = rng.normal(0, read_sigma, image.shape).astype(np.float32)
        return np.clip(np.rint((shot + read) * 255), 0, 255).astype(np.uint8)

    low = noisy(low_radiance, 3000.0, 0.003)
    blur = noisy(circular_blur(clean_float, transfer), 50000.0, 0.002)
    mixed = noisy(circular_blur(low_radiance.astype(np.float32), transfer), 3000.0, 0.003)
    return {"clear": clean, "low": low, "blur": blur, "mixed": mixed}, transfer, {"length": length, "angle": angle}


def edit_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for i, char_left in enumerate(left, start=1):
        current = [i]
        for j, char_right in enumerate(right, start=1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (char_left != char_right)))
        previous = current
    return previous[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=300, help="Fixed random subset of the 3,000 IIIT5K test words")
    parser.add_argument("--seed", type=int, default=999)
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "iiit5k_public_synthetic")
    parser.add_argument("--save-examples", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    data = pq.read_table(PARQUET)
    eligible = [i for i, label in enumerate(data.column("text").to_pylist()) if 3 <= len(label.strip()) <= 16 and i not in PILOT_INDICES]
    selected = sorted(random.Random(args.seed).sample(eligible, args.count))
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    zero_model = load_zero_dce(args.device)
    naf_model = load_nafnet(args.device)
    ocr = RapidOCR()
    rows: list[dict[str, object]] = []
    examples = args.output / "examples"
    examples.mkdir(exist_ok=True)
    start_all = time.perf_counter()

    for position, dataset_index in enumerate(selected):
        record = data.slice(dataset_index, 1).to_pylist()[0]
        clean = resized_word(record["image"]["bytes"])
        inputs, transfer, psf_info = synthetic_inputs(clean, args.seed * 100000 + dataset_index)
        target = record["text"].strip().upper()
        sample_id = f"iiit5k_test_{dataset_index:04d}"
        variants: list[tuple[str, str, np.ndarray, float]] = []

        def add(condition: str, name: str, image: np.ndarray, elapsed_ms: float = 0.0) -> None:
            variants.append((condition, name, image, elapsed_ms))

        def apply(name: str, image: np.ndarray) -> tuple[np.ndarray, float]:
            started = time.perf_counter()
            if name == "clahe":
                result = clahe(image)
            elif name == "zero_dce":
                result = torch_restore(image, zero_model, zero_dce=True)
            elif name == "wiener_oracle":
                result = wiener_oracle(image, transfer)
            elif name == "nafnet":
                result = torch_restore(image, naf_model, zero_dce=False)
            else:
                raise ValueError(name)
            return result, (time.perf_counter() - started) * 1000

        add("clear", "raw", inputs["clear"])
        for condition in ("low", "blur", "mixed"):
            source = inputs[condition]
            add(condition, "raw", source)
            if condition in ("low", "mixed"):
                for name in ("clahe", "zero_dce"):
                    result, milliseconds = apply(name, source)
                    add(condition, name, result, milliseconds)
            if condition in ("blur", "mixed"):
                for name in ("wiener_oracle", "nafnet"):
                    result, milliseconds = apply(name, source)
                    add(condition, name, result, milliseconds)
            if condition == "mixed":
                for low_method in ("clahe", "zero_dce"):
                    for blur_method in ("wiener_oracle", "nafnet"):
                        for first, second in ((low_method, blur_method), (blur_method, low_method)):
                            intermediate, ms1 = apply(first, source)
                            result, ms2 = apply(second, intermediate)
                            add(condition, f"{first}_then_{second.replace('_oracle', '')}", result, ms1 + ms2)

        for condition, method, image, restoration_ms in variants:
            ocr_started = time.perf_counter()
            # RapidOCR treats ndarray inputs as BGR, matching PaddleOCR/OpenCV preprocessing.
            result, _ = ocr(cv2.cvtColor(image, cv2.COLOR_RGB2BGR), use_det=False, use_cls=False)
            ocr_ms = (time.perf_counter() - ocr_started) * 1000
            prediction = (result[0][0] if result else "").strip().upper()
            psnr = float("inf") if condition == "clear" else peak_signal_noise_ratio(clean, image, data_range=255)
            ssim = structural_similarity(clean, image, data_range=255, channel_axis=2)
            rows.append({
                "image_id": sample_id, "dataset_index": dataset_index, "ground_truth": target,
                "condition": condition, "method": method, "prediction": prediction,
                "exact": int(prediction == target), "edit_distance": edit_distance(target, prediction),
                "gt_characters": len(target), "psnr_db": round(float(psnr), 5), "ssim": round(float(ssim), 6),
                "restoration_ms": round(restoration_ms, 3), "ocr_ms": round(ocr_ms, 3),
                "psf_length": psf_info["length"], "psf_angle": psf_info["angle"],
            })
            if position < args.save_examples and method in ("raw", "clahe", "zero_dce", "wiener_oracle", "nafnet", "zero_dce_then_nafnet"):
                Image.fromarray(image).save(examples / f"{sample_id}_{condition}_{method}.png")
        if (position + 1) % 25 == 0 or position + 1 == len(selected):
            print(f"{position + 1}/{len(selected)} images, {len(rows)} evaluations, {time.perf_counter()-start_all:.1f}s", flush=True)

    csv_path = args.output / "per_image_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest = {
        "source": "IIIT5K test split, MiXaiLL76 Hugging Face mirror",
        "dataset_sha256": sha256(PARQUET), "subset_seed": args.seed, "sample_count": len(selected),
        "selection": "uniform random among test labels 3-16 characters, excluding five pilot indices used to inspect degradation severity; no selection by OCR performance",
        "excluded_pilot_dataset_indices": sorted(PILOT_INDICES),
        "degradation": "synthetic spatially varying low illumination, shot/read noise (low/mixed photon_scale=3000, read_sigma=0.003; blur photon_scale=50000, read_sigma=0.002), circular linear-motion blur",
        "wiener": "known synthetic PSF (oracle diagnostic), K=0.003",
        "clahe": "Lab L channel; clipLimit=2.0; tileGridSize=(8,8)",
        "zero_dce_checkpoint_sha256": sha256(ZERO_DIR / "snapshots" / "Epoch99.pth"),
        "nafnet_checkpoint_sha256": sha256(NAF_CKPT),
        "ocr": "RapidOCR ONNX Runtime, bundled PP-OCRv4 recognition model, BGR ndarray input; detection and angle classifier disabled; word crops; same checkpoint for all variants",
        "ocr_model_sha256": sha256(Path(rapidocr_onnxruntime.__file__).parent / "models" / "ch_PP-OCRv4_rec_infer.onnx"),
        "text_normalization": "strip surrounding whitespace and uppercase; punctuation retained",
        "hardware": platform.platform(), "python": platform.python_version(),
        "numpy": np.__version__, "opencv": cv2.__version__, "torch": torch.__version__,
        "skimage": skimage.__version__, "device": args.device, "torch_threads": 4,
        "runtime_seconds": round(time.perf_counter() - start_all, 3),
        "limitations": ["public word crops, not equipment IDs", "synthetic degradations, not field captures", "Wiener has oracle PSF", "mirror not independently verified against original archive"],
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {csv_path} and manifest.json")


if __name__ == "__main__":
    main()
