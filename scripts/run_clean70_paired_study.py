"""Paired OCR/restoration study on the ECE253 70-source degradation set.

All corruptions are simulated. Clean OCR is a noisy reference for agreement,
not ground truth. Optional, pre-written target labels and boxes give true OCR
accuracy on those annotated sources. All methods are fixed before the run.
"""

from __future__ import annotations

import argparse
import csv
import difflib
import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


CONDITIONS = ('clean', 'low_light', 'motion_blur', 'low_light_motion_blur')
METHODS = {
    'clean': ('raw',),
    'low_light': ('raw', 'clahe'),
    'motion_blur': ('raw', 'unsharp'),
    'low_light_motion_blur': ('raw', 'clahe_then_unsharp', 'unsharp_then_clahe'),
}
LEARNED = {
    'low_light': ('zero_dce',),
    'motion_blur': ('nafnet',),
    'low_light_motion_blur': ('nafnet_only', 'clahe_then_nafnet',
                              'nafnet_then_clahe', 'zero_dce_then_nafnet',
                              'nafnet_then_zero_dce'),
}


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def resize_pair(image: np.ndarray, max_side: int) -> np.ndarray:
    height, width = image.shape[:2]
    if max(height, width) <= max_side:
        return image
    scale = max_side / max(height, width)
    return cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)


def clahe(image: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def unsharp(image: np.ndarray) -> np.ndarray:
    smooth = cv2.GaussianBlur(image, (0, 0), 1.2)
    return cv2.addWeighted(image, 1.5, smooth, -0.5, 0)


def normalize(text: str) -> str:
    return ''.join(char for char in text.upper() if char.isalnum())


def read_ocr(ocr: object, image: np.ndarray) -> tuple[str, list[dict]]:
    result, _ = ocr(cv2.cvtColor(image, cv2.COLOR_RGB2BGR), use_det=True, use_cls=False)
    lines = []
    for item in result or []:
        box, value, confidence = item
        points = np.asarray(box, dtype=float)
        lines.append({'text': str(value), 'confidence': round(float(confidence), 5),
                      'x': round(float(points[:, 0].mean()), 1),
                      'y': round(float(points[:, 1].mean()), 1)})
    lines.sort(key=lambda item: (round(item['y'] / 20), item['x']))
    return ' '.join(item['text'] for item in lines), lines


def load_labels(path: Path | None) -> dict[str, dict]:
    if path is None:
        return {}
    with path.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    result = {}
    for row in rows:
        identifier = row['id'].strip()
        if identifier in result:
            raise ValueError(f'Duplicate label id {identifier}')
        target = row['target_text'].strip()
        coords = [row[key].strip() for key in ('x0', 'y0', 'x1', 'y1')]
        if target and not all(coords):
            raise ValueError(f'{identifier}: target text requires a bounding box')
        if target:
            result[identifier] = {'target_text': target, 'bbox': tuple(map(int, coords))}
    return result


def crop_target(image: np.ndarray, label: dict, original_size: tuple[int, int]) -> np.ndarray:
    x0, y0, x1, y1 = label['bbox']
    original_width, original_height = original_size
    if not (0 <= x0 < x1 <= original_width and 0 <= y0 < y1 <= original_height):
        raise ValueError(f'Invalid target bbox {label["bbox"]} for {original_size}')
    height, width = image.shape[:2]
    left = max(0, math.floor(x0 * width / original_width))
    right = min(width, math.ceil(x1 * width / original_width))
    top = max(0, math.floor(y0 * height / original_height))
    bottom = min(height, math.ceil(y1 * height / original_height))
    return image[top:bottom, left:right]


def load_models(device: str) -> dict:
    import importlib.util
    import sys
    import torch

    root = Path(__file__).resolve().parent
    zero_dir = root / 'third_party' / 'Zero-DCE' / 'Zero-DCE_code'
    naf_dir = root / 'third_party' / 'NAFNet'
    naf_weights = root / 'models' / 'NAFNet-GoPro-width32.pth'
    missing = [path for path in (zero_dir / 'model.py', zero_dir / 'snapshots' / 'Epoch99.pth',
                                naf_dir / 'basicsr' / 'models' / 'archs' / 'NAFNet_arch.py', naf_weights)
               if not path.exists()]
    if missing:
        raise FileNotFoundError(f'Learned-model files missing from ECE253_public_experiments: {missing}')
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable on DataHub')
    torch.set_num_threads(4)
    spec = importlib.util.spec_from_file_location('zero_dce_official_model', zero_dir / 'model.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    zero = module.enhance_net_nopool()
    zero.load_state_dict(torch.load(zero_dir / 'snapshots' / 'Epoch99.pth', map_location='cpu', weights_only=True))
    sys.path.insert(0, str(naf_dir))
    from basicsr.models.archs.NAFNet_arch import NAFNet
    naf = NAFNet(width=32, enc_blk_nums=[1, 1, 1, 28], middle_blk_num=1,
                 dec_blk_nums=[1, 1, 1, 1])
    naf.load_state_dict(torch.load(naf_weights, map_location='cpu', weights_only=True)['params'])
    return {'zero_dce': zero.to(device).eval(), 'nafnet': naf.to(device).eval(), 'device': device}


def tile_positions(length: int, tile: int, overlap: int) -> list[int]:
    if length <= tile:
        return [0]
    values = list(range(0, length - tile + 1, tile - overlap))
    if values[-1] != length - tile:
        values.append(length - tile)
    return values


def model_restore(image: np.ndarray, model: object, device: str, zero_dce: bool, tile: int) -> np.ndarray:
    import torch

    height, width = image.shape[:2]
    out = np.zeros((height, width, 3), np.float32)
    counts = np.zeros((height, width, 1), np.float32)
    overlap = min(64, tile // 4)
    for top in tile_positions(height, tile, overlap):
        for left in tile_positions(width, tile, overlap):
            patch = image[top:top + tile, left:left + tile]
            ph, pw = patch.shape[:2]
            tensor = torch.from_numpy(patch.copy()).permute(2, 0, 1).unsqueeze(0).to(device, dtype=torch.float32) / 255.0
            with torch.inference_mode():
                prediction = model(tensor)
                if zero_dce:
                    prediction = prediction[1]
                result = prediction.squeeze(0).permute(1, 2, 0).clamp(0, 1).cpu().numpy()
            weight_y = np.ones(ph, np.float32)
            weight_x = np.ones(pw, np.float32)
            fade_y, fade_x = min(overlap, ph // 3), min(overlap, pw // 3)
            if top > 0:
                weight_y[:fade_y] = np.linspace(.05, 1, fade_y)
            if top + ph < height:
                weight_y[-fade_y:] = np.linspace(1, .05, fade_y)
            if left > 0:
                weight_x[:fade_x] = np.linspace(.05, 1, fade_x)
            if left + pw < width:
                weight_x[-fade_x:] = np.linspace(1, .05, fade_x)
            weights = (weight_y[:, None] * weight_x[None, :])[:, :, None]
            out[top:top + ph, left:left + pw] += result * weights
            counts[top:top + ph, left:left + pw] += weights
    return np.clip(np.rint(out / counts * 255), 0, 255).astype(np.uint8)


def methods_for(condition: str, image: np.ndarray, models: dict | None, tile: int) -> dict[str, tuple[np.ndarray, float]]:
    result = {'raw': (image, 0.0)}
    def apply(name: str, fn) -> None:
        start = time.perf_counter()
        result[name] = (fn(), round(1000 * (time.perf_counter() - start), 2))
    if condition == 'low_light':
        apply('clahe', lambda: clahe(image))
        if models:
            apply('zero_dce', lambda: model_restore(image, models['zero_dce'], models['device'], True, tile))
    elif condition == 'motion_blur':
        apply('unsharp', lambda: unsharp(image))
        if models:
            apply('nafnet', lambda: model_restore(image, models['nafnet'], models['device'], False, tile))
    elif condition == 'low_light_motion_blur':
        apply('clahe_then_unsharp', lambda: unsharp(clahe(image)))
        apply('unsharp_then_clahe', lambda: clahe(unsharp(image)))
        if models:
            apply('nafnet_only', lambda: model_restore(
                image, models['nafnet'], models['device'], False, tile))
            apply('clahe_then_nafnet', lambda: model_restore(
                clahe(image), models['nafnet'], models['device'], False, tile))
            apply('nafnet_then_clahe', lambda: clahe(model_restore(
                image, models['nafnet'], models['device'], False, tile)))
            apply('zero_dce_then_nafnet', lambda: model_restore(
                model_restore(image, models['zero_dce'], models['device'], True, tile),
                models['nafnet'], models['device'], False, tile))
            apply('nafnet_then_zero_dce', lambda: model_restore(
                model_restore(image, models['nafnet'], models['device'], False, tile),
                models['zero_dce'], models['device'], True, tile))
    return result


def summary_rows(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[(row['condition'], row['method'], row['source_kind'])].append(row)
        groups[(row['condition'], row['method'], 'ALL')].append(row)
    output = []
    for (condition, method, kind), part in sorted(groups.items()):
        usable = [r for r in part if r['clean_ocr_available']]
        labeled = [r for r in part if r['has_target_label']]
        output.append({'condition': condition, 'method': method, 'source_kind': kind,
                       'images': len(part), 'source_groups': len({r['source_group'] for r in part}),
                       'clean_ocr_reference_available': len(usable),
                       'clean_ocr_agreement_pct': round(100 * np.mean([r['clean_ocr_agreement'] for r in usable]), 2) if usable else '',
                       'mean_char_similarity_to_clean': round(float(np.mean([r['char_similarity_to_clean'] for r in usable])), 4) if usable else '',
                       'labeled_targets': len(labeled),
                       'target_exact_pct': round(100 * np.mean([r['target_exact'] for r in labeled]), 2) if labeled else '',
                       'mean_psnr_db': round(float(np.mean([r['psnr_db'] for r in part])), 3) if condition != 'clean' else '',
                       'mean_ssim': round(float(np.mean([r['ssim'] for r in part])), 4),
                       'median_restore_ms': round(float(np.median([r['restore_ms'] for r in part])), 2),
                       'median_full_ocr_ms': round(float(np.median([r['full_ocr_ms'] for r in part])), 2)})
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True, help='Unpacked ECE253_clean70_degraded directory')
    parser.add_argument('--output', type=Path, default=Path('runs/clean70_paired_study'))
    parser.add_argument('--labels', type=Path, help='Optional manually transcribed target labels and boxes')
    parser.add_argument('--source-kind', help='Optional provenance class filter; for pilot use: user-provided physical photo')
    parser.add_argument('--limit', type=int, default=0, help='First N selected IDs; smoke test only')
    parser.add_argument('--max-side', type=int, default=1600, help='Shared OCR/evaluation resolution')
    parser.add_argument('--learned', action='store_true', help='Also run frozen Zero-DCE and NAFNet')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--tile', type=int, default=512, help='Learned-model tile side; use 384 if GPU memory is limited')
    args = parser.parse_args()
    if args.max_side < 256 or args.tile < 128:
        parser.error('--max-side must be >=256 and --tile >=128')
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.data / 'manifest.csv').open(encoding='utf-8', newline='') as stream:
        manifest = list(csv.DictReader(stream))
    if len(manifest) != 70 or len({r['id'] for r in manifest}) != 70:
        raise ValueError('Expected the exact 70-source paired dataset')
    manifest = [r for r in manifest if not args.source_kind or r['source_kind'] == args.source_kind]
    if args.limit:
        manifest = manifest[:args.limit]
    if not manifest:
        parser.error('No images selected')
    labels = load_labels(args.labels)
    if set(labels) - {r['id'] for r in manifest}:
        print('Note: labels outside the selected subset are ignored', flush=True)
    from rapidocr_onnxruntime import RapidOCR
    ocr = RapidOCR()
    models = load_models(args.device) if args.learned else None
    rows = []
    start_all = time.perf_counter()
    for position, record in enumerate(manifest, 1):
        images = {condition: resize_pair(read_rgb(args.data / record[condition + '_path']), args.max_side)
                  for condition in CONDITIONS}
        clean = images['clean']
        if any(image.shape != clean.shape for image in images.values()):
            raise ValueError(f'Unpaired geometry: {record["id"]}')
        original_size = (int(record['paired_width']), int(record['paired_height']))
        label = labels.get(record['id'])
        clean_ocr_start = time.perf_counter()
        clean_text, clean_lines = read_ocr(ocr, clean)
        clean_ocr_ms = 1000 * (time.perf_counter() - clean_ocr_start)
        clean_norm = normalize(clean_text)
        for condition in CONDITIONS:
            candidates = methods_for(condition, images[condition], models, args.tile)
            for method, (image, restore_ms) in candidates.items():
                start = time.perf_counter()
                if condition == 'clean':
                    text, lines = clean_text, clean_lines
                else:
                    text, lines = read_ocr(ocr, image)
                ocr_ms = clean_ocr_ms if condition == 'clean' else 1000 * (time.perf_counter() - start)
                prediction = normalize(text)
                target_text = ''
                target_prediction = ''
                if label:
                    target_text = label['target_text']
                    target_prediction, _ = read_ocr(ocr, crop_target(image, label, original_size))
                rows.append({'id': record['id'], 'source_kind': record['source_kind'],
                             'source_group': record['source_group'], 'condition': condition,
                             'method': method, 'width': image.shape[1], 'height': image.shape[0],
                             'full_ocr_text': text, 'full_ocr_lines_json': json.dumps(lines, ensure_ascii=False),
                             'clean_ocr_text': clean_text, 'clean_ocr_available': int(bool(clean_norm)),
                             'clean_ocr_agreement': int(bool(clean_norm) and prediction == clean_norm),
                             'char_similarity_to_clean': round(difflib.SequenceMatcher(None, clean_norm, prediction, autojunk=False).ratio(), 5) if clean_norm else '',
                             'has_target_label': int(bool(label)), 'target_text': target_text,
                             'target_ocr_prediction': target_prediction,
                             'target_exact': int(bool(label) and normalize(target_prediction) == normalize(target_text)),
                             'psnr_db': '' if condition == 'clean' else round(float(peak_signal_noise_ratio(clean, image, data_range=255)), 4),
                             'ssim': round(float(structural_similarity(clean, image, data_range=255, channel_axis=2)), 5),
                             'restore_ms': restore_ms, 'full_ocr_ms': round(ocr_ms, 2)})
        write_csv(args.output / 'per_image.csv', rows)
        print(f'{position}/{len(manifest)} {record["id"]} {time.perf_counter()-start_all:.1f}s', flush=True)
    summary = summary_rows(rows)
    write_csv(args.output / 'summary.csv', summary)
    metadata = {'source_count': len(manifest), 'provenance_classes': sorted({r['source_kind'] for r in manifest}),
                'source_group_count': len({r['source_group'] for r in manifest}),
                'simulated_artifacts': True, 'clean_ocr_is_ground_truth': False,
                'annotated_target_count': len(set(labels) & {r['id'] for r in manifest}),
                'max_side': args.max_side, 'learned': args.learned, 'device': args.device,
                'tile': args.tile, 'runtime_seconds': round(time.perf_counter()-start_all, 2),
                'fixed_methods': METHODS, 'optional_learned_methods': LEARNED,
                'data_manifest_sha256': hashlib.sha256((args.data/'manifest.csv').read_bytes()).hexdigest()}
    (args.output / 'run_info.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    report = ['# ECE253 paired degradation OCR study', '',
              f'{len(manifest)} source images; {metadata["source_group_count"]} provenance groups. All three artifacts are simulated from clean images.',
              'Clean-image OCR agreement is **not recognition accuracy**. True target exact match is shown only for manually annotated rows.',
              'Methods were fixed before seeing these results; this run does not choose a winner on its evaluation images.', '',
              '| Condition | Method | Source class | N | Clean OCR agreement | Labeled exact | PSNR dB | SSIM |',
              '|---|---|---|---:|---:|---:|---:|---:|']
    for row in summary:
        if row['source_kind'] != 'ALL':
            continue
        report.append(f"| {row['condition']} | {row['method']} | {row['source_kind']} | {row['images']} | {row['clean_ocr_agreement_pct']} | {row['target_exact_pct']} | {row['mean_psnr_db']} | {row['mean_ssim']} |")
    report += ['', 'Source-class breakdown and exact OCR strings are in summary.csv and per_image.csv.',
               'The six previously user-provided physical photos must be interpreted separately from AI and web sources.',
               'The three degraded conditions were generated computationally; they are not camera-captured low-light or motion photographs.']
    (args.output / 'report.md').write_text('\n'.join(report) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
