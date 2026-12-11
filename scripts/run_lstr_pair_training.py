"""Train text-focused low-light restoration on public LSTR pairs, on DataHub.

No local execution is required. Training and model selection use only the
official LSTR train split. The official LSTR test and real-camera ESTR samples
are opened only after a checkpoint is selected. This extends the existing
low-light restoration+OCR proposal; it does not train on IIIT5K test words.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import time
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import requests
import torch
from PIL import Image, ImageDraw
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from run_nameplate_lowlight import clahe, load_zero_dce, torch_restore


HERE = Path(__file__).resolve().parent
REPO = "lumimusta/Low-light_Scene_Text_Dataset"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/main"
TRAIN_FILES = ("train.jsonl", "low_light_train.zip", "well_lit_train.zip")
TEST_FILES = ("test.jsonl", "test_real.jsonl", "low_light_test.zip",
              "well_lit_test.zip", "low_light_test_real.zip")
METHODS = ("raw", "clahe", "denoise_clahe", "zero_dce", "old_gate", "paired_enhancer", "trained_gate")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download(data_dir: Path, name: str) -> Path:
    path = data_dir / name
    if path.exists() and path.stat().st_size > 0:
        with ZipFile(path) as zf:
            assert zf.testzip() is None
        return path
    partial = path.with_suffix(path.suffix + ".partial")
    print(f"Downloading {name} from {REPO}; the paired training archives total about 1.8 GB", flush=True)
    with requests.get(f"{BASE}/{name}", stream=True, timeout=(30, 180)) as response:
        response.raise_for_status()
        with partial.open("wb") as stream:
            for chunk in response.iter_content(1024 * 1024):
                if chunk:
                    stream.write(chunk)
    if name.endswith(".zip"):
        with ZipFile(partial) as zf:
            assert zf.testzip() is None
    partial.replace(path)
    return path


def ensure_files(data_dir: Path, names: tuple[str, ...]) -> dict[str, str]:
    data_dir.mkdir(parents=True, exist_ok=True)
    result = {}
    for name in names:
        path = data_dir / name
        if not path.exists() or path.stat().st_size == 0:
            download(data_dir, name)
        elif name.endswith(".zip"):
            with ZipFile(path) as zf:
                assert zf.testzip() is None
        result[name] = digest(path)
    return result


def records(path: Path) -> list[dict[str, str]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class ZipImages:
    def __init__(self, path: Path):
        self.archive = ZipFile(path)
        self.members = {Path(name).name: name for name in self.archive.namelist() if name.lower().endswith((".png", ".jpg", ".jpeg"))}

    def image(self, relative: str) -> np.ndarray:
        basename = Path(relative).name
        if basename not in self.members:
            raise FileNotFoundError(f"{basename} absent from archive")
        content = self.archive.read(self.members[basename])
        image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot decode {basename}")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def resize_word(image: np.ndarray) -> np.ndarray:
    # One fixed recognition geometry for every comparator, including raw.
    return cv2.resize(image, (256, 64), interpolation=cv2.INTER_CUBIC)


class Pairs(Dataset):
    def __init__(self, rows: list[dict[str, str]], low: ZipImages, well: ZipImages):
        self.rows, self.low, self.well = rows, low, well

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.rows[index]
        x = resize_word(self.low.image(row["low_light"]))
        y = resize_word(self.well.image(row["well_lit"]))
        return (torch.from_numpy(x.copy()).permute(2, 0, 1).float() / 255,
                torch.from_numpy(y.copy()).permute(2, 0, 1).float() / 255)


def block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU(),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU())


class Enhancer(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = block(3, 32)
        self.b = block(32, 64)
        self.c = block(64, 128)
        self.u = block(128 + 64, 64)
        self.v = block(64 + 32, 32)
        self.out = nn.Conv2d(32, 3, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.a(x)
        b = self.b(F.avg_pool2d(a, 2))
        c = self.c(F.avg_pool2d(b, 2))
        u = self.u(torch.cat([F.interpolate(c, size=b.shape[-2:], mode="bilinear", align_corners=False), b], 1))
        v = self.v(torch.cat([F.interpolate(u, size=a.shape[-2:], mode="bilinear", align_corners=False), a], 1))
        return torch.sigmoid(self.out(v))


def restoration_loss(output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    l1 = F.l1_loss(output, target)
    gx = F.l1_loss(output[:, :, :, 1:] - output[:, :, :, :-1],
                   target[:, :, :, 1:] - target[:, :, :, :-1])
    gy = F.l1_loss(output[:, :, 1:, :] - output[:, :, :-1, :],
                   target[:, :, 1:, :] - target[:, :, :-1, :])
    return l1 + 0.15 * (gx + gy)


@torch.inference_mode()
def enhance(model: Enhancer, image: np.ndarray, device: str) -> np.ndarray:
    x = torch.from_numpy(image.copy()).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255
    result = model(x)[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
    return np.clip(np.rint(result * 255), 0, 255).astype(np.uint8)


def normalize(text: str) -> str:
    # Case/outer whitespace only. Preserve punctuation and Spanish accents.
    return re.sub(r"\s+", " ", text.strip()).casefold()


def recognize(ocr: object, image: np.ndarray) -> tuple[str, float, float]:
    start = time.perf_counter()
    output, _ = ocr(cv2.cvtColor(image, cv2.COLOR_RGB2BGR), use_det=False, use_cls=False)
    elapsed = 1000 * (time.perf_counter() - start)
    if not output:
        return "", 0.0, elapsed
    return str(output[0][0]).strip(), float(output[0][1]), elapsed


def nlm_clahe(image: np.ndarray) -> np.ndarray:
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    result = cv2.fastNlMeansDenoisingColored(bgr, None, 12, 12, 7, 21)
    return clahe(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))


def gate(candidates: dict[str, dict[str, object]], names: tuple[str, ...]) -> dict[str, object]:
    raw = candidates["raw"]
    best = max((candidates[name] for name in names if name != "raw"),
               key=lambda row: float(row["confidence"]))
    return best if float(best["confidence"]) > float(raw["confidence"]) + 0.01 and float(best["confidence"]) >= 0.35 else raw


def save(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def validation_ocr(model: Enhancer | None, validation: list[dict[str, str]], low: ZipImages,
                   ocr: object, device: str) -> tuple[int, int]:
    correct = 0
    for row in validation:
        image = resize_word(low.image(row["low_light"]))
        prediction, _, _ = recognize(ocr, image if model is None else enhance(model, image, device))
        correct += int(normalize(prediction) == normalize(row["label"]))
    return correct, len(validation)


def train(model: Enhancer, data_dir: Path, output: Path, epochs: int, batch_size: int,
          device: str, ocr: object) -> tuple[Path, list[dict[str, object]]]:
    rows = records(data_dir / "train.jsonl")
    assert len(rows) >= 11000, f"Unexpected LSTR train size: {len(rows)}"
    assert len({r["id"] for r in rows}) == len(rows)
    selected = sorted(rows, key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())
    heldout = selected[:max(300, len(rows) // 10)]
    training = selected[len(heldout):]
    assert not ({r["id"] for r in heldout} & {r["id"] for r in training})
    validation = heldout[:200]
    low, well = ZipImages(data_dir / "low_light_train.zip"), ZipImages(data_dir / "well_lit_train.zip")
    baseline_exact, _ = validation_ocr(None, validation, low, ocr, device)
    print(f"Official-train validation raw OCR: {baseline_exact}/{len(validation)}", flush=True)
    loader = DataLoader(Pairs(training, low, well), batch_size=batch_size, shuffle=True,
                        num_workers=0, pin_memory=(device == "cuda"))
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
    best_score = -1
    best_loss = float("inf")
    checkpoint = output / "lstr_pair_enhancer.pt"
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        start = time.perf_counter()
        for dark, clean in loader:
            dark, clean = dark.to(device), clean.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = restoration_loss(model(dark), clean)
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * len(dark)
        model.eval()
        exact, count = validation_ocr(model, validation, low, ocr, device)
        mean_loss = total / len(training)
        row = {"epoch": epoch, "training_pairs": len(training), "validation_pairs": len(heldout),
               "validation_ocr_samples": count, "validation_exact": exact,
               "validation_raw_exact": baseline_exact,
               "validation_exact_pct": round(100 * exact / count, 2),
               "train_loss": round(mean_loss, 5), "epoch_seconds": round(time.perf_counter()-start, 1)}
        history.append(row)
        save(output / "training_history.csv", history)
        print(row, flush=True)
        if exact > best_score or (exact == best_score and mean_loss < best_loss):
            best_score, best_loss = exact, mean_loss
            torch.save({"model": model.state_dict(), "epoch": epoch,
                        "validation_exact": exact, "validation_count": count}, checkpoint)
    return checkpoint, history


def evaluate_split(name: str, rows: list[dict[str, str]], low: ZipImages,
                   well: ZipImages | None, model: Enhancer, zero_model: nn.Module,
                   ocr: object, device: str, out: Path) -> list[dict[str, object]]:
    output = []
    figure = Image.new("RGB", (1024, 8 * 100), "white")
    draw = ImageDraw.Draw(figure)
    for position, row in enumerate(rows, 1):
        raw = resize_word(low.image(row["low_light"]))
        images = {"raw": raw, "clahe": clahe(raw), "denoise_clahe": nlm_clahe(raw),
                  "zero_dce": torch_restore(raw, zero_model),
                  "paired_enhancer": enhance(model, raw, device)}
        candidates = {}
        for method, image in images.items():
            prediction, confidence, ocr_ms = recognize(ocr, image)
            candidates[method] = {"prediction": prediction, "confidence": confidence,
                                  "ocr_ms": round(ocr_ms, 2), "branch": method}
        candidates["old_gate"] = gate(candidates, ("raw", "clahe", "denoise_clahe", "zero_dce"))
        candidates["trained_gate"] = gate(candidates, ("raw", "clahe", "denoise_clahe", "zero_dce", "paired_enhancer"))
        if well is not None:
            images["clean_reference"] = resize_word(well.image(row["well_lit"]))
            prediction, confidence, ocr_ms = recognize(ocr, images["clean_reference"])
            candidates["clean_reference"] = {"prediction": prediction, "confidence": confidence,
                                             "ocr_ms": round(ocr_ms, 2), "branch": "clean_reference"}
        if position <= 8:
            for col, method in enumerate(("raw", "clahe", "paired_enhancer", "clean_reference")):
                if method not in images:
                    continue
                figure.paste(Image.fromarray(images[method]), (256 * col, 100 * (position - 1) + 24))
                prediction = str(candidates[method]["prediction"])[:26]
                draw.text((256 * col + 3, 100 * (position - 1) + 3),
                          f"{method}: {prediction}", fill="black")
            draw.text((3, 100 * position - 10), f"GT: {row['label']}", fill="black")
        for method, value in candidates.items():
            output.append({"split": name, "id": row["id"], "label": row["label"],
                           "method": method, "prediction": value["prediction"],
                           "exact": int(normalize(str(value["prediction"])) == normalize(row["label"])),
                           "confidence": round(float(value["confidence"]), 6),
                           "selected_branch": value["branch"], "ocr_ms": value["ocr_ms"]})
        if position % 50 == 0 or position == len(rows):
            save(out / f"{name}_per_image.csv", output)
            print(f"{name}: {position}/{len(rows)}", flush=True)
    figure.save(out / f"{name}_examples.png")
    return output


def summarize(rows: list[dict[str, object]], out: Path) -> None:
    summary = []
    for split in sorted({str(r["split"]) for r in rows}):
        for method in ("clean_reference",) + METHODS:
            part = [r for r in rows if r["split"] == split and r["method"] == method]
            if not part:
                continue
            summary.append({"split": split, "method": method, "samples": len(part),
                            "exact": sum(int(r["exact"]) for r in part),
                            "exact_pct": round(100 * np.mean([int(r["exact"]) for r in part]), 2),
                            "median_ocr_ms": round(float(np.median([float(r["ocr_ms"]) for r in part])), 2)})
    save(out / "summary.csv", summary)
    differences = []
    for split in sorted({str(r["split"]) for r in rows}):
        by_method = {method: {str(r["id"]): int(r["exact"]) for r in rows if r["split"] == split and r["method"] == method}
                     for method in METHODS}
        for left, right in (("paired_enhancer", "raw"), ("paired_enhancer", "old_gate"),
                            ("trained_gate", "old_gate")):
            ids = sorted(by_method[left])
            delta = np.asarray([by_method[left][i] - by_method[right][i] for i in ids])
            rng = np.random.default_rng(2532040)
            draws = rng.integers(0, len(ids), size=(5000, len(ids)))
            estimates = delta[draws].mean(axis=1)
            differences.append({"split": split, "left": left, "right": right,
                                "samples": len(ids), "delta_pp": round(100 * float(delta.mean()), 2),
                                "ci_low_pp": round(100 * float(np.quantile(estimates, .025)), 2),
                                "ci_high_pp": round(100 * float(np.quantile(estimates, .975)), 2),
                                "rescued": int((delta > 0).sum()), "harmed": int((delta < 0).sum())})
    save(out / "paired_differences.csv", differences)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data" / "lstr")
    parser.add_argument("--output", type=Path, default=HERE / "runs" / "lstr_pair_training")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--test-count", type=int, default=600)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    random.seed(2532039)
    np.random.seed(2532039)
    torch.manual_seed(2532039)
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training device: {device}", flush=True)
    if device != "cuda":
        raise RuntimeError("This training protocol requires a DataHub GPU; no local CPU fallback")
    hashes = ensure_files(args.data, TRAIN_FILES)
    from rapidocr_onnxruntime import RapidOCR
    ocr = RapidOCR()
    model = Enhancer().to(device)
    checkpoint, history = train(model, args.data, args.output, args.epochs, args.batch_size, device, ocr)
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(saved["model"])
    model.eval()
    # The official test archives are fetched only after model selection.
    hashes.update(ensure_files(args.data, TEST_FILES))
    test = records(args.data / "test.jsonl")
    real = records(args.data / "test_real.jsonl")
    assert len(real) == 60 and len(test) >= args.test_count
    rng = random.Random(2532041)
    test = sorted(rng.sample(test, args.test_count), key=lambda r: r["id"])
    zero_model = load_zero_dce(device)
    low_test, well_test = ZipImages(args.data / "low_light_test.zip"), ZipImages(args.data / "well_lit_test.zip")
    low_real = ZipImages(args.data / "low_light_test_real.zip")
    rows = evaluate_split("lstr_test", test, low_test, well_test, model, zero_model, ocr, device, args.output)
    rows += evaluate_split("estr_real", real, low_real, None, model, zero_model, ocr, device, args.output)
    summarize(rows, args.output)
    metadata = {"dataset": REPO, "files_sha256": hashes, "best_epoch": saved["epoch"],
                "train_selection": "10% hash-split official train; best checkpoint by OCR exact on first 200 validation items",
                "test_selection": f"{args.test_count} fixed random official LSTR test samples; all 60 ESTR real test samples",
                "input_geometry": "every method receives its image resized to 256x64 RGB",
                "model": "from-scratch small U-Net, paired L1+gradient restoration; frozen RapidOCR and Zero-DCE",
                "limitation": "LSTR low-light is synthetic; ESTR real is only 60 word crops, not equipment labels",
                "device": device, "epochs": args.epochs, "batch_size": args.batch_size,
                "checkpoint_sha256": digest(checkpoint)}
    (args.output / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
