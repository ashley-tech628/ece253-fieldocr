"""Make deterministic paired low-light, motion-blur and combined variants.

This is controlled synthetic corruption of existing clear images, NOT new
camera captures. Outputs retain a provenance group for every source scene.
No GPU or learned image generator is used; all variants preserve source text.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image, ImageOps


HERE = Path(__file__).resolve().parent
USER_NP = {"NP001", "NP002", "NP003", "NP004", "NP006", "NP007"}
SCREENSHOT_ORIGIN = {
    "214743": "NP059", "214958": "NP072", "215042": "NP076",
    "215145": "NP084", "215221": "NP085", "215255": "NP086",
    "215341": "NP088", "215418": "NP090", "215508": "NP093",
    "215538": "NP094", "215620": "NP096", "215658": "NP098",
    "215730": "NP100",
}


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def srgb_to_linear(image: np.ndarray) -> np.ndarray:
    x = image.astype(np.float32) / 255.0
    return np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)


def linear_to_srgb(image: np.ndarray) -> np.ndarray:
    x = np.clip(image, 0, 1)
    y = np.where(x <= .0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - .055)
    return np.clip(np.rint(y * 255), 0, 255).astype(np.uint8)


def motion_psf(length: int, angle_degrees: float) -> np.ndarray:
    size = length + 4 if length % 2 else length + 5
    size += 1 - size % 2
    center = size // 2
    radius = (length - 1) / 2
    angle = math.radians(angle_degrees)
    dx, dy = radius * math.cos(angle), radius * math.sin(angle)
    psf = np.zeros((size, size), dtype=np.float32)
    a = (round(center - dx), round(center - dy))
    b = (round(center + dx), round(center + dy))
    cv2.line(psf, a, b, 1.0, thickness=1, lineType=cv2.LINE_AA)
    psf /= psf.sum()
    return psf


def illumination_field(height: int, width: int, cx: float, cy: float) -> np.ndarray:
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    x = 2 * x / max(width - 1, 1) - 1
    y = 2 * y / max(height - 1, 1) - 1
    distance = (x - cx) ** 2 + (y - cy) ** 2
    return (.55 + .45 * np.exp(-1.5 * distance)).astype(np.float32)


def low_light(base: np.ndarray, field: np.ndarray, exposure: float,
              photons: float, read_sigma: float, shot_z: np.ndarray,
              read_z: np.ndarray) -> np.ndarray:
    signal = np.clip(base * exposure * field[:, :, None], 0, 1)
    shot = shot_z * np.sqrt(np.maximum(signal, 0) / photons)
    read = read_z * read_sigma
    return linear_to_srgb(signal + shot + read)


def provenance(filename: str) -> tuple[str, str, str]:
    stem = Path(filename).stem
    if stem[:4].isdigit() and "_" in stem:
        return "AI-generated source scene", "AI_" + stem.split("_")[1], "Earlier 30-scene AI-generated nameplate set"
    if stem.startswith("NP") and stem[2:].isdigit():
        kind = "user-provided physical photo" if stem in USER_NP else "web photo from prior NP set"
        return kind, stem, "Exact SHA-256 match to prior 100-image clear-reference package"
    if stem.startswith("Screenshot"):
        marker = stem.split()[-1]
        if marker not in SCREENSHOT_ORIGIN:
            raise ValueError(f"Unmapped screenshot: {filename}")
        origin = SCREENSHOT_ORIGIN[marker]
        return "web-image screenshot derivative", origin, f"Feature match to prior {origin} KitGuru image"
    raise ValueError(f"Unclassified source: {filename}")


def save_png(path: Path, image: np.ndarray) -> str:
    Image.fromarray(image, "RGB").save(path, format="PNG", compress_level=4)
    return sha256(path.read_bytes())


def mean_gray(image: np.ndarray) -> float:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return round(float(gray.mean()), 3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-side", type=int, default=2048)
    parser.add_argument("--exposure", type=float, default=.16)
    parser.add_argument("--photons", type=float, default=500.0)
    parser.add_argument("--read-sigma", type=float, default=.003)
    parser.add_argument("--only", nargs="*", default=None, help="Optional source basenames for a preview")
    args = parser.parse_args()
    if not (0 < args.exposure < 1) or args.max_side < 256:
        parser.error("Invalid exposure or max-side")
    args.output.mkdir(parents=True, exist_ok=True)
    for folder in ("clean", "low_light", "motion_blur", "low_light_motion_blur"):
        (args.output / folder).mkdir(exist_ok=True)
    rows: list[dict[str, object]] = []
    source_zip_sha256 = sha256(args.input.read_bytes())
    with ZipFile(args.input) as archive:
        all_members = [member for member in archive.infolist() if not member.is_dir()
                       and Path(member.filename).suffix.lower() in (".jpg", ".jpeg", ".png")]
        if len(all_members) != 70:
            raise ValueError(f"Expected 70 source images; found {len(all_members)}")
        for position, member in enumerate(all_members, 1):
            basename = Path(member.filename).name
            if args.only and basename not in args.only:
                continue
            data = archive.read(member)
            original = Image.open(io.BytesIO(data))
            oriented = ImageOps.exif_transpose(original).convert("RGB")
            original_size = [original.width, original.height]
            oriented_size = oriented.size
            resized = False
            if max(oriented.size) > args.max_side:
                factor = args.max_side / max(oriented.size)
                target = (round(oriented.width * factor), round(oriented.height * factor))
                oriented = oriented.resize(target, Image.Resampling.LANCZOS)
                resized = True
            clean = np.asarray(oriented).copy()
            height, width = clean.shape[:2]
            linear = srgb_to_linear(clean)
            source_kind, group, source_note = provenance(basename)
            seed = 2532060 + position * 1009
            rng = np.random.default_rng(seed)
            # Fixed degradation strength; direction and illumination center
            # vary by predeclared RNG seed, independently of OCR outcomes.
            angle = float(rng.uniform(15, 165))
            blur_length = int(np.clip(round(min(height, width) * .012), 9, 21))
            psf = motion_psf(blur_length, angle)
            blurred_linear = cv2.filter2D(linear, -1, psf, borderType=cv2.BORDER_REFLECT_101)
            blur = linear_to_srgb(blurred_linear)
            center_x = float(rng.uniform(-.22, .22))
            center_y = float(rng.uniform(-.22, .22))
            field = illumination_field(height, width, center_x, center_y)
            shot_z = rng.standard_normal(clean.shape, dtype=np.float32)
            read_z = rng.standard_normal(clean.shape, dtype=np.float32)
            dark = low_light(linear, field, args.exposure, args.photons,
                             args.read_sigma, shot_z, read_z)
            both = low_light(blurred_linear, field, args.exposure, args.photons,
                             args.read_sigma, shot_z, read_z)
            identifier = f"C{position:03d}"
            outputs = {}
            hashes = {}
            for condition, image in (("clean", clean), ("low_light", dark),
                                     ("motion_blur", blur), ("low_light_motion_blur", both)):
                rel = f"{condition}/{identifier}.png"
                hashes[condition] = save_png(args.output / rel, image)
                outputs[condition] = rel
            assert clean.shape == dark.shape == blur.shape == both.shape
            rows.append({"id": identifier, "source_filename": basename, "source_kind": source_kind,
                         "source_group": group, "source_note": source_note,
                         "source_sha256": sha256(data), "source_width": original_size[0],
                         "source_height": original_size[1], "oriented_width": oriented_size[0],
                         "oriented_height": oriented_size[1], "paired_width": width,
                         "paired_height": height, "resized_for_pairs": int(resized),
                         "seed": seed, "exposure_linear": args.exposure,
                         "photons": args.photons, "read_sigma_linear": args.read_sigma,
                         "illumination_center_x": round(center_x, 5),
                         "illumination_center_y": round(center_y, 5),
                         "motion_psf_length_px": blur_length,
                         "motion_psf_angle_deg": round(angle, 5),
                         "clean_mean_gray": mean_gray(clean), "low_light_mean_gray": mean_gray(dark),
                         "motion_blur_mean_gray": mean_gray(blur),
                         "combined_mean_gray": mean_gray(both),
                         **{f"{condition}_path": rel for condition, rel in outputs.items()},
                         **{f"{condition}_sha256": digest for condition, digest in hashes.items()}})
            print(f"{position}/70 {identifier} {basename} {source_kind} {width}x{height}", flush=True)
    if not rows:
        raise ValueError("No image selected")
    with (args.output / "manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    info = {"source_zip": args.input.name, "source_zip_sha256": source_zip_sha256,
            "pair_count": len(rows), "conditions": ["clean", "low_light", "motion_blur", "low_light_motion_blur"],
            "description": "Deterministic simulated low light and directional camera-motion blur from clean reference images; none are newly captured low-light/blur photographs",
            "provenance_caution": "Sources include AI-generated scenes, prior user-provided photos, prior web photos and web-image screenshots; do not call all sources self-collected photos",
            "order": "Linear-light directional blur before exposure+noise in the combined condition",
            "shared_noise": "Low-light and combined variants use the same base Gaussian draws with signal-dependent shot-noise scale",
            "max_side": args.max_side, "exposure_linear": args.exposure,
            "photons": args.photons, "read_sigma_linear": args.read_sigma,
            "generator": "make_clean70_corruptions.py"}
    (args.output / "dataset_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Created {len(rows)} aligned four-condition groups in {args.output}")


if __name__ == "__main__":
    main()
