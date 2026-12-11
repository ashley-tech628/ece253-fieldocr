"""DataHub-only mixed-degradation fine-tuning with source-group splits.

All 70 clean images participate: six photographed scenes are reserved for a
cross-domain pilot, eight non-photographed source groups are validation, and
the remaining groups are training. The same clean source or AI scene never
crosses splits. Model selection uses validation PSNR only; the photographed
test set is opened after checkpoint selection. Prior human inspection of that
test set still makes its outcome exploratory rather than blind confirmation.
"""

from __future__ import annotations

import argparse
import csv
import difflib
import hashlib
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from make_clean70_corruptions import (illumination_field, linear_to_srgb,
                                      low_light, motion_psf, srgb_to_linear)
from run_clean70_paired_study import (clahe, normalize, read_ocr, read_rgb,
                                      resize_pair, model_restore, write_csv)
from run_clean70_severity_pilot import generate_pair, orientation_score, rotated


def split_records(rows: list[dict]) -> tuple[list[dict], list[dict], list[dict], dict]:
    photographed = [r for r in rows if r['source_kind'] == 'user-provided physical photo']
    other = [r for r in rows if r not in photographed]
    assert len(rows) == 70 and len(photographed) == 6 and len(other) == 64
    by_group = defaultdict(list)
    for row in other:
        by_group[row['source_group']].append(row)
    groups = sorted(by_group, key=lambda name: hashlib.sha256(('ECE253-v1:' + name).encode()).hexdigest())
    validation_names = set(groups[:8])
    train = [r for r in other if r['source_group'] not in validation_names]
    val = [r for r in other if r['source_group'] in validation_names]
    assert {r['source_group'] for r in train}.isdisjoint({r['source_group'] for r in val})
    assert {r['source_group'] for r in train + val}.isdisjoint({r['source_group'] for r in photographed})
    info = {'train_ids': [r['id'] for r in train], 'val_ids': [r['id'] for r in val],
            'test_ids': [r['id'] for r in photographed], 'train_groups': sorted({r['source_group'] for r in train}),
            'val_groups': sorted(validation_names), 'test_groups': sorted({r['source_group'] for r in photographed})}
    return train, val, photographed, info


def load_nafnet(device: str) -> torch.nn.Module:
    root = Path(__file__).resolve().parent
    repo = root / 'third_party' / 'NAFNet'
    checkpoint = root / 'models' / 'NAFNet-GoPro-width32.pth'
    if not (repo / 'basicsr' / 'models' / 'archs' / 'NAFNet_arch.py').exists() or not checkpoint.exists():
        raise FileNotFoundError('Official NAFNet source/checkpoint missing from ECE253_public_experiments')
    sys.path.insert(0, str(repo))
    from basicsr.models.archs.NAFNet_arch import NAFNet
    model = NAFNet(width=32, enc_blk_nums=[1, 1, 1, 28], middle_blk_num=1,
                   dec_blk_nums=[1, 1, 1, 1])
    weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict(weights['params'])
    return model.to(device)


class SourceSampler:
    def __init__(self, rows: list[dict], data: Path, patch: int, seed: int):
        self.by_group = defaultdict(list)
        for row in rows:
            self.by_group[row['source_group']].append(row)
        self.groups = sorted(self.by_group)
        self.data = data
        self.patch = patch
        self.rng = np.random.default_rng(seed)
        self.cache = {}

    def clean(self, row: dict) -> np.ndarray:
        identifier = row['id']
        if identifier not in self.cache:
            self.cache[identifier] = read_rgb(self.data / row['clean_path'])
        return self.cache[identifier]

    def sample(self) -> tuple[np.ndarray, np.ndarray, str]:
        rng = self.rng
        group = self.groups[int(rng.integers(len(self.groups)))]
        rows = self.by_group[group]
        row = rows[int(rng.integers(len(rows)))]
        image = self.clean(row)
        height, width = image.shape[:2]
        p = self.patch
        top = int(rng.integers(height - p + 1))
        left = int(rng.integers(width - p + 1))
        target = image[top:top + p, left:left + p].copy()
        target = np.rot90(target, int(rng.integers(4)))
        if rng.random() < .5:
            target = np.fliplr(target)
        target = np.ascontiguousarray(target)
        linear = srgb_to_linear(target)
        condition = str(rng.choice(['combined', 'motion_blur', 'low_light'], p=[.6, .2, .2]))
        if condition != 'low_light':
            length = int(rng.choice([3, 5, 7, 9, 11]))
            angle = float(rng.uniform(0, 180))
            linear = cv2.filter2D(linear, -1, motion_psf(length, angle),
                                  borderType=cv2.BORDER_REFLECT_101)
        if condition != 'motion_blur':
            field = illumination_field(p, p, float(rng.uniform(-.22, .22)),
                                       float(rng.uniform(-.22, .22)))
            source = low_light(linear, field, float(rng.uniform(.12, .35)),
                               float(rng.uniform(400, 1200)), .003,
                               rng.standard_normal(target.shape, dtype=np.float32),
                               rng.standard_normal(target.shape, dtype=np.float32))
        else:
            source = linear_to_srgb(linear)
        return source, target, condition


def loss_fn(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    # Charbonnier fidelity plus fixed gradient penalty for thin strokes.
    fidelity = torch.sqrt((pred - target).square() + 1e-6).mean()
    dx = (pred[:, :, :, 1:] - pred[:, :, :, :-1]) - (target[:, :, :, 1:] - target[:, :, :, :-1])
    dy = (pred[:, :, 1:, :] - pred[:, :, :-1, :]) - (target[:, :, 1:, :] - target[:, :, :-1, :])
    edge = torch.sqrt(dx.square() + 1e-6).mean() + torch.sqrt(dy.square() + 1e-6).mean()
    return fidelity + .10 * edge


def to_tensor(image: np.ndarray, device: str) -> torch.Tensor:
    return torch.from_numpy(image.copy()).permute(2, 0, 1).unsqueeze(0).to(device, dtype=torch.float32) / 255


def fixed_validation(model: torch.nn.Module, val: list[dict], data: Path,
                     device: str, tile: int, max_side: int) -> float:
    model.eval()
    psnrs = []
    with torch.inference_mode():
        for row in val:
            clean = read_rgb(data / row['clean_path'])
            _, mixed = generate_pair(clean, row, 7)
            reference = resize_pair(clean, max_side)
            source = resize_pair(mixed, max_side)
            restored = model_restore(source, model, device, False, tile)
            psnrs.append(float(peak_signal_noise_ratio(reference, restored, data_range=255)))
    return float(np.mean(psnrs))


def evaluate(model: torch.nn.Module, pretrained: torch.nn.Module, records: list[dict],
             data: Path, device: str, tile: int, max_side: int,
             labels: dict[str, dict], split: str, condition: str,
             examples: Path | None = None) -> list[dict]:
    from rapidocr_onnxruntime import RapidOCR
    ocr = RapidOCR()
    output = []
    for index, row in enumerate(records, 1):
        clean = read_rgb(data / row['clean_path'])
        motion, mixed = generate_pair(clean, row, 7)
        reference = resize_pair(clean, max_side)
        if condition == 'low_light':
            degraded = read_rgb(data / row['low_light_path'])
        elif condition == 'motion_blur':
            degraded = motion
        elif condition == 'low_light_motion_blur':
            degraded = mixed
        else:
            raise ValueError(condition)
        source = resize_pair(degraded, max_side)
        orient_scores = []
        for turns in range(4):
            _, lines = read_ocr(ocr, rotated(reference, turns))
            orient_scores.append((orientation_score(lines), turns))
        _, turns = max(orient_scores, key=lambda x: (x[0], -x[1]))
        clean_oriented = rotated(reference, turns)
        clean_text, _ = read_ocr(ocr, clean_oriented)
        clean_norm = normalize(clean_text)
        raw_clahe = clahe(source)
        methods = {'raw': source,
                   'clahe': raw_clahe,
                   'pretrained_nafnet': model_restore(source, pretrained, device, False, tile),
                   'clahe_then_pretrained_nafnet': model_restore(raw_clahe, pretrained, device, False, tile),
                   'joint_finetuned_nafnet': model_restore(source, model, device, False, tile)}
        label = labels.get(row['id'])
        for name, image in methods.items():
            image_oriented = rotated(image, turns)
            text, lines = read_ocr(ocr, image_oriented)
            found = normalize(text)
            line_text = [normalize(item['text']) for item in lines]
            target = normalize(label['target_text']) if label else ''
            output.append({'split': split, 'id': row['id'], 'source_group': row['source_group'],
                           'method': name, 'condition': condition,
                           'target_label_status': label['verification_status'] if label else '',
                           'target_text': label['target_text'] if label else '',
                           'target_hit_exact': int(any(target in line for line in line_text)) if label else '',
                           'clean_ocr_available': int(bool(clean_norm)),
                           'clean_ocr_agreement_proxy': round(difflib.SequenceMatcher(None, clean_norm, found).ratio(), 4) if clean_norm else '',
                           'clean_ocr_text': clean_text, 'ocr_text': text, 'ocr_lines': len(lines),
                           'psnr_db': round(float(peak_signal_noise_ratio(reference, image, data_range=255)), 4),
                           'ssim': round(float(structural_similarity(reference, image, data_range=255, channel_axis=2)), 5),
                           'turns_ccw_from_clean': turns})
        if examples is not None:
            examples.mkdir(parents=True, exist_ok=True)
            panels = [('clean', reference)] + list(methods.items())
            width = 480
            images = []
            for name, panel in panels:
                resized = cv2.resize(panel, (width, max(1, round(panel.shape[0] * width / panel.shape[1]))),
                                     interpolation=cv2.INTER_AREA)
                canvas = np.full((resized.shape[0] + 32, width, 3), 255, np.uint8)
                canvas[32:] = resized
                cv2.putText(canvas, name, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 1, cv2.LINE_AA)
                images.append(canvas)
            grid = np.concatenate(images, axis=1)
            cv2.imwrite(str(examples / f"{row['id']}_{condition}_comparison.jpg"), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f'{split} {condition} eval {index}/{len(records)} {row["id"]}', flush=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--labels', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('runs/clean70_joint_nafnet'))
    parser.add_argument('--steps', type=int, default=1200, help='Training microsteps')
    parser.add_argument('--accum', type=int, default=4)
    parser.add_argument('--patch', type=int, default=128)
    parser.add_argument('--lr', type=float, default=5e-6)
    parser.add_argument('--val-every', type=int, default=200)
    parser.add_argument('--tile', type=int, default=384)
    parser.add_argument('--max-side', type=int, default=1280)
    parser.add_argument('--seed', type=int, default=2532070)
    args = parser.parse_args()
    if args.patch < 64 or args.patch % 16 or args.steps < 1 or args.accum < 1:
        parser.error('Invalid patch/steps/accum values')
    if not torch.cuda.is_available():
        parser.error('CUDA GPU required; run this on DataHub GPU, not the laptop')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.data / 'manifest.csv').open(encoding='utf-8', newline='') as stream:
        manifest = list(csv.DictReader(stream))
    train, val, test, split_info = split_records(manifest)
    with args.labels.open(encoding='utf-8', newline='') as stream:
        labels = {r['id']: r for r in csv.DictReader(stream)}
    if set(labels) != {r['id'] for r in test}:
        raise ValueError('Draft target labels must cover exactly the six held-out photographed sources')
    (args.output / 'split.json').write_text(json.dumps(split_info, indent=2) + '\n', encoding='utf-8')
    sampler = SourceSampler(train, args.data, args.patch, args.seed)
    model = load_nafnet('cuda')
    pretrained = load_nafnet('cuda').eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    training_rows = []
    # Preserve the pretrained checkpoint unless validation genuinely improves.
    best_val = fixed_validation(model, val, args.data, 'cuda', args.tile, args.max_side)
    best_step = 0
    torch.save({'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                'step': 0, 'val_psnr_db': best_val, 'split': split_info,
                'hyperparameters': vars(args)}, args.output / 'best_checkpoint.pth')
    print(f'step 0/{args.steps} pretrained val PSNR {best_val:.3f}', flush=True)
    start_all = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    for step in range(1, args.steps + 1):
        model.train()
        source, target, condition = sampler.sample()
        x, y = to_tensor(source, 'cuda'), to_tensor(target, 'cuda')
        # Full FP32 avoids the FP16 activation overflow observed at step 30.
        prediction = model(x)
        loss = loss_fn(prediction, y) / args.accum
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Non-finite loss at microstep {step}')
        loss.backward()
        if step % args.accum == 0 or step == args.steps:
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5,
                                                        error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        row = {'step': step, 'condition': condition, 'train_loss': round(float(loss.detach().cpu()) * args.accum, 6),
               'elapsed_s': round(time.perf_counter()-start_all, 1), 'val_psnr_db': ''}
        if step % args.val_every == 0 or step == args.steps:
            score = fixed_validation(model, val, args.data, 'cuda', args.tile, args.max_side)
            row['val_psnr_db'] = round(score, 4)
            if score > best_val:
                best_val, best_step = score, step
                torch.save({'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                            'step': step, 'val_psnr_db': score, 'split': split_info,
                            'hyperparameters': vars(args)}, args.output / 'best_checkpoint.pth')
            print(f'step {step}/{args.steps} loss {row["train_loss"]} val PSNR {score:.3f} best {best_val:.3f}', flush=True)
        elif step % 50 == 0:
            print(f'step {step}/{args.steps} loss {row["train_loss"]}', flush=True)
        training_rows.append(row)
        if step % 50 == 0 or step == args.steps:
            write_csv(args.output / 'training_log.csv', training_rows)
    checkpoint = torch.load(args.output / 'best_checkpoint.pth', map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    conditions = ('low_light', 'motion_blur', 'low_light_motion_blur')
    val_rows = []
    for condition in conditions:
        val_rows.extend(evaluate(model, pretrained, val, args.data, 'cuda', args.tile,
                                 args.max_side, {}, 'val', condition))
    write_csv(args.output / 'validation_per_image.csv', val_rows)
    test_rows = []
    for condition in conditions:
        test_rows.extend(evaluate(model, pretrained, test, args.data, 'cuda', args.tile,
                                  args.max_side, labels, 'test', condition, args.output / 'examples'))
    write_csv(args.output / 'test_per_image.csv', test_rows)
    summary = []
    for split, rows in [('val', val_rows), ('test', test_rows)]:
        for condition in conditions:
            for method in ('raw', 'clahe', 'pretrained_nafnet',
                           'clahe_then_pretrained_nafnet', 'joint_finetuned_nafnet'):
                part = [r for r in rows if r['method'] == method and r['condition'] == condition]
                summary.append({'split': split, 'condition': condition, 'method': method, 'images': len(part),
                            'source_groups': len({r['source_group'] for r in part}),
                            'mean_psnr_db': round(float(np.mean([float(r['psnr_db']) for r in part])), 3),
                            'mean_ssim': round(float(np.mean([float(r['ssim']) for r in part])), 4),
                            'mean_clean_ocr_agreement_proxy': round(float(np.mean([float(r['clean_ocr_agreement_proxy']) for r in part
                                                                           if r['clean_ocr_agreement_proxy'] != ''])), 4),
                            'target_hits': sum(int(r['target_hit_exact']) for r in part if r['target_hit_exact'] != ''),
                            'target_labeled': sum(r['target_hit_exact'] != '' for r in part)})
    write_csv(args.output / 'summary.csv', summary)
    run_info = {'method': 'fine-tune official pretrained NAFNet-GoPro-width32 on mixed/individual simulated artifacts',
                'all_sources': 70, 'train_images': len(train), 'val_images': len(val), 'test_images': len(test),
                'split_policy': 'source-group disjoint; six photographed sources reserved for cross-domain pilot',
                'model_selection': 'validation PSNR only, before running photographed test OCR',
                'test_status': 'exploratory: photographed sources were previously inspected during project development',
                'best_step': best_step, 'best_val_psnr_db': best_val,
                'loss': 'Charbonnier + 0.10*(horizontal+vertical gradient Charbonnier)',
                'runtime_s': round(time.perf_counter()-start_all, 1),
                'manifest_sha256': hashlib.sha256((args.data/'manifest.csv').read_bytes()).hexdigest()}
    (args.output / 'run_info.json').write_text(json.dumps(run_info, indent=2) + '\n', encoding='utf-8')
    report = ['# Joint degradation NAFNet fine-tuning', '',
              'This is a project-specific adaptation of a published architecture, not a claim of a new restoration architecture.',
              'All 70 clean sources are assigned by source group to training, validation, or test; no same-scene leakage.',
              'The photographed test group is exploratory because it was previously inspected.',
              'Target labels are visual drafts needing photographer confirmation.', '',
              '| Split | Condition | Method | N | PSNR dB | SSIM | Target hits |',
              '|---|---|---|---:|---:|---:|---:|']
    for r in summary:
        report.append(f"| {r['split']} | {r['condition']} | {r['method']} | {r['images']} | {r['mean_psnr_db']} | {r['mean_ssim']} | {r['target_hits']}/{r['target_labeled']} |")
    (args.output / 'report.md').write_text('\n'.join(report) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
