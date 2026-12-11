"""DataHub GPU experiment: bounded text-edge residual correction after CLAHE.

The split is fixed by source group (53 train, 11 validation, 6 held out).
Checkpoint selection uses validation mixed-degradation PSNR only. The six-photo
test has been inspected in earlier experiments and remains exploratory.
"""

from __future__ import annotations

import argparse
import csv
import difflib
import hashlib
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from run_clean70_paired_study import clahe, normalize, read_ocr, read_rgb, resize_pair, model_restore, write_csv
from run_clean70_severity_pilot import generate_pair, orientation_score, rotated
from train_clean70_joint_nafnet import split_records


class BoundedResidual(nn.Module):
    """Small fully convolutional residual; output stays close to CLAHE."""

    def __init__(self, width: int = 48, bound: float = 0.20):
        super().__init__()
        self.bound = bound
        layers = [nn.Conv2d(3, width, 3, padding=1), nn.GELU()]
        for _ in range(5):
            layers.extend([nn.Conv2d(width, width, 3, padding=1), nn.GELU()])
        self.body = nn.Sequential(*layers)
        self.head = nn.Conv2d(width, 3, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, source: torch.Tensor) -> torch.Tensor:
        return source + self.bound * torch.tanh(self.head(self.body(source)))


class PairedSampler:
    def __init__(self, rows: list[dict], data: Path, seed: int, patch: int):
        self.groups = defaultdict(list)
        for row in rows:
            self.groups[row['source_group']].append(row)
        self.names = sorted(self.groups)
        self.data = data
        self.rng = np.random.default_rng(seed)
        self.patch = patch
        self.clean_cache = {}
        self.source_cache = {}

    def pair(self, row: dict, condition: str) -> tuple[np.ndarray, np.ndarray]:
        key = (row['id'], condition)
        identifier = row['id']
        if identifier not in self.clean_cache:
            self.clean_cache[identifier] = read_rgb(self.data / row['clean_path'])
        clean = self.clean_cache[identifier]
        if key not in self.source_cache:
            if condition == 'low_light':
                degraded = read_rgb(self.data / row['low_light_path'])
            else:
                _, degraded = generate_pair(clean, row, 7)
            self.source_cache[key] = clahe(degraded)
        return self.source_cache[key], clean

    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
        sources, targets, conditions = [], [], []
        for _ in range(batch_size):
            group = self.names[int(self.rng.integers(len(self.names)))]
            rows = self.groups[group]
            row = rows[int(self.rng.integers(len(rows)))]
            condition = 'low_light_motion_blur' if self.rng.random() < .70 else 'low_light'
            source, target = self.pair(row, condition)
            h, w = source.shape[:2]
            top = int(self.rng.integers(h - self.patch + 1))
            left = int(self.rng.integers(w - self.patch + 1))
            source = source[top:top + self.patch, left:left + self.patch]
            target = target[top:top + self.patch, left:left + self.patch]
            turns = int(self.rng.integers(4))
            source, target = np.rot90(source, turns), np.rot90(target, turns)
            if self.rng.random() < .5:
                source, target = np.fliplr(source), np.fliplr(target)
            sources.append(np.ascontiguousarray(source).transpose(2, 0, 1))
            targets.append(np.ascontiguousarray(target).transpose(2, 0, 1))
            conditions.append(condition)
        return (torch.from_numpy(np.stack(sources)).float().div_(255),
                torch.from_numpy(np.stack(targets)).float().div_(255), conditions)


def paired_images(row: dict, data: Path, condition: str, max_side: int) -> tuple[np.ndarray, np.ndarray]:
    clean = read_rgb(data / row['clean_path'])
    if condition == 'low_light':
        degraded = read_rgb(data / row['low_light_path'])
    elif condition == 'low_light_motion_blur':
        _, degraded = generate_pair(clean, row, 7)
    else:
        raise ValueError(condition)
    return resize_pair(clean, max_side), resize_pair(degraded, max_side)


def validate(model: nn.Module, rows: list[dict], data: Path, tile: int, max_side: int) -> float:
    model.eval()
    scores = []
    for row in rows:
        clean, raw = paired_images(row, data, 'low_light_motion_blur', max_side)
        baseline = clahe(raw)
        result = model_restore(baseline, model, 'cuda', False, tile)
        scores.append(peak_signal_noise_ratio(clean, result, data_range=255))
    return float(np.mean(scores))


def evaluate(model: nn.Module, rows: list[dict], data: Path, labels: dict,
             split: str, condition: str, tile: int, max_side: int,
             examples: Path | None) -> list[dict]:
    from rapidocr_onnxruntime import RapidOCR
    ocr = RapidOCR()
    output = []
    for index, row in enumerate(rows, 1):
        clean, raw = paired_images(row, data, condition, max_side)
        baseline = clahe(raw)
        tuned = model_restore(baseline, model, 'cuda', False, tile)
        methods = {'raw': raw, 'clahe': baseline, 'clahe_residual': tuned}
        orientation = []
        for turns in range(4):
            _, lines = read_ocr(ocr, rotated(clean, turns))
            orientation.append((orientation_score(lines), turns))
        _, turns = max(orientation, key=lambda x: (x[0], -x[1]))
        clean_text, _ = read_ocr(ocr, rotated(clean, turns))
        clean_norm = normalize(clean_text)
        label = labels.get(row['id'])
        target = normalize(label['target_text']) if label else ''
        for name, image in methods.items():
            text, lines = read_ocr(ocr, rotated(image, turns))
            found = normalize(text)
            output.append({'split': split, 'condition': condition, 'id': row['id'],
                           'source_group': row['source_group'], 'method': name,
                           'target_label_status': label['verification_status'] if label else '',
                           'target_text': label['target_text'] if label else '',
                           'target_hit_exact': int(any(target in normalize(line['text']) for line in lines)) if label else '',
                           'psnr_db': round(float(peak_signal_noise_ratio(clean, image, data_range=255)), 4),
                           'ssim': round(float(structural_similarity(clean, image, data_range=255, channel_axis=2)), 5),
                           'clean_ocr_agreement_proxy': round(difflib.SequenceMatcher(None, clean_norm, found).ratio(), 4) if clean_norm else '',
                           'clean_ocr_text': clean_text, 'ocr_text': text,
                           'turns_ccw_from_clean': turns})
        if examples is not None:
            examples.mkdir(parents=True, exist_ok=True)
            panels = [('clean', clean)] + list(methods.items())
            width = 480
            tiles = []
            for name, panel in panels:
                small = cv2.resize(panel, (width, round(panel.shape[0] * width / panel.shape[1])),
                                   interpolation=cv2.INTER_AREA)
                canvas = np.full((small.shape[0] + 32, width, 3), 255, np.uint8)
                canvas[32:] = small
                cv2.putText(canvas, name, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 1)
                tiles.append(canvas)
            grid = np.concatenate(tiles, axis=1)
            cv2.imwrite(str(examples / f"{row['id']}_{condition}.jpg"), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f'{split} {condition} {index}/{len(rows)} {row["id"]}', flush=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--labels', required=True, type=Path)
    parser.add_argument('--output', type=Path, default=Path('runs/clean70_clahe_residual'))
    parser.add_argument('--steps', type=int, default=2000)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--patch', type=int, default=128)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--val-every', type=int, default=250)
    parser.add_argument('--tile', type=int, default=384)
    parser.add_argument('--max-side', type=int, default=1280)
    parser.add_argument('--seed', type=int, default=2532071)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error('DataHub CUDA GPU required')
    if args.patch < 64 or args.patch % 16 or args.steps < 1 or args.batch_size < 1:
        parser.error('Invalid patch, steps, or batch size')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.data / 'manifest.csv').open(encoding='utf-8', newline='') as handle:
        manifest = list(csv.DictReader(handle))
    train, val, test, split_info = split_records(manifest)
    (args.output / 'split.json').write_text(json.dumps(split_info, indent=2) + '\n', encoding='utf-8')
    with args.labels.open(encoding='utf-8', newline='') as handle:
        labels = {row['id']: row for row in csv.DictReader(handle)}
    if set(labels) != {row['id'] for row in test}:
        raise ValueError('Target draft labels must cover exactly the six held-out photos')
    model = BoundedResidual().cuda()
    sampler = PairedSampler(train, args.data, args.seed, args.patch)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best_score = validate(model, val, args.data, args.tile, args.max_side)
    best_step = 0
    torch.save({'model': model.state_dict(), 'step': 0, 'val_psnr_db': best_score},
               args.output / 'best_checkpoint.pth')
    print(f'step 0/{args.steps}: CLAHE baseline val PSNR {best_score:.3f}', flush=True)
    start = time.perf_counter()
    log = []
    for step in range(1, args.steps + 1):
        model.train()
        source, target, conditions = sampler.sample(args.batch_size)
        source, target = source.cuda(), target.cuda()
        pred = model(source)
        fidelity = F.mse_loss(pred, target)
        dx = (pred[:, :, :, 1:] - pred[:, :, :, :-1]) - (target[:, :, :, 1:] - target[:, :, :, :-1])
        dy = (pred[:, :, 1:, :] - pred[:, :, :-1, :]) - (target[:, :, 1:, :] - target[:, :, :-1, :])
        loss = fidelity + .02 * (dx.abs().mean() + dy.abs().mean())
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Non-finite loss at step {step}')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), .5, error_if_nonfinite=True)
        optimizer.step()
        entry = {'step': step, 'loss': round(float(loss.detach().cpu()), 6),
                 'elapsed_s': round(time.perf_counter() - start, 1), 'val_psnr_db': ''}
        if step % args.val_every == 0 or step == args.steps:
            score = validate(model, val, args.data, args.tile, args.max_side)
            entry['val_psnr_db'] = round(score, 4)
            if score > best_score:
                best_score, best_step = score, step
                torch.save({'model': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                            'step': step, 'val_psnr_db': score}, args.output / 'best_checkpoint.pth')
            print(f'step {step}/{args.steps} loss {entry["loss"]} val PSNR {score:.3f} best {best_score:.3f}', flush=True)
        elif step % 100 == 0:
            print(f'step {step}/{args.steps} loss {entry["loss"]}', flush=True)
        log.append(entry)
        if step % 100 == 0 or step == args.steps:
            write_csv(args.output / 'training_log.csv', log)
    selected = torch.load(args.output / 'best_checkpoint.pth', map_location='cpu', weights_only=True)
    model.load_state_dict(selected['model'])
    model.eval()
    val_rows, test_rows = [], []
    for condition in ('low_light', 'low_light_motion_blur'):
        val_rows.extend(evaluate(model, val, args.data, {}, 'val', condition,
                                 args.tile, args.max_side, None))
        test_rows.extend(evaluate(model, test, args.data, labels, 'test', condition,
                                  args.tile, args.max_side, args.output / 'examples'))
    write_csv(args.output / 'validation_per_image.csv', val_rows)
    write_csv(args.output / 'test_per_image.csv', test_rows)
    summary = []
    for split, rows in [('val', val_rows), ('test', test_rows)]:
        for condition in ('low_light', 'low_light_motion_blur'):
            for method in ('raw', 'clahe', 'clahe_residual'):
                subset = [row for row in rows if row['condition'] == condition and row['method'] == method]
                proxy = [float(row['clean_ocr_agreement_proxy']) for row in subset
                         if row['clean_ocr_agreement_proxy'] != '']
                summary.append({'split': split, 'condition': condition, 'method': method,
                                'images': len(subset),
                                'mean_psnr_db': round(float(np.mean([float(row['psnr_db']) for row in subset])), 3),
                                'mean_ssim': round(float(np.mean([float(row['ssim']) for row in subset])), 4),
                                'mean_clean_ocr_agreement_proxy': round(float(np.mean(proxy)), 4) if proxy else '',
                                'target_hits': sum(int(row['target_hit_exact']) for row in subset if row['target_hit_exact'] != ''),
                                'target_labeled': sum(row['target_hit_exact'] != '' for row in subset)})
    write_csv(args.output / 'summary.csv', summary)
    info = {'all_sources': 70, 'train_images': len(train), 'val_images': len(val),
            'test_images': len(test), 'model': 'zero-initialized bounded residual CNN after full-image CLAHE',
            'residual_bound_per_channel': .20, 'best_step': best_step,
            'best_val_mixed_psnr_db': best_score, 'selection': 'mixed validation PSNR only',
            'test_status': 'exploratory: six photos previously inspected',
            'manifest_sha256': hashlib.sha256((args.data / 'manifest.csv').read_bytes()).hexdigest()}
    (args.output / 'run_info.json').write_text(json.dumps(info, indent=2) + '\n', encoding='utf-8')
    report = ['# CLAHE + bounded residual study', '',
              'Source groups are disjoint. The step-0 model exactly equals CLAHE; later steps are selected by validation PSNR.',
              'OCR agreement with clean OCR is a proxy. Six target-label transcriptions are unverified visual drafts.',
              'The photographed test is exploratory.', '',
              '| Split | Condition | Method | N | PSNR dB | SSIM | Target hits |',
              '|---|---|---|---:|---:|---:|---:|']
    for row in summary:
        report.append(f"| {row['split']} | {row['condition']} | {row['method']} | {row['images']} | {row['mean_psnr_db']} | {row['mean_ssim']} | {row['target_hits']}/{row['target_labeled']} |")
    (args.output / 'report.md').write_text('\n'.join(report) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
