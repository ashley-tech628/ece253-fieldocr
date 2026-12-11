"""Six-photo orientation and blur-severity pilot on paired clean sources.

The chosen 0/90/180/270 orientation is selected from the CLEAN image and
transferred to its degraded variants. This is an annotation-assisted diagnostic,
not a deployable degraded-image orientation detector. OCR agreement with clean
is not recognition accuracy; no ground-truth labels are used here.
"""

from __future__ import annotations

import argparse
import csv
import difflib
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from make_clean70_corruptions import (illumination_field, linear_to_srgb,
                                      low_light, motion_psf, srgb_to_linear)
from run_clean70_paired_study import (load_models, methods_for, normalize,
                                      read_ocr, read_rgb, resize_pair, write_csv)


LENGTHS = (3, 7, 15)


def rotated(image: np.ndarray, turns: int) -> np.ndarray:
    return np.ascontiguousarray(np.rot90(image, k=turns))


def orientation_score(lines: list[dict]) -> float:
    return sum(len(normalize(item['text'])) * max(float(item['confidence']) - .35, 0)
               for item in lines)


def generate_pair(clean: np.ndarray, record: dict, length: int) -> tuple[np.ndarray, np.ndarray]:
    linear = srgb_to_linear(clean)
    rng = np.random.default_rng(int(record['seed']))
    angle = float(rng.uniform(15, 165))
    center_x = float(rng.uniform(-.22, .22))
    center_y = float(rng.uniform(-.22, .22))
    psf = motion_psf(length, angle)
    blurred = cv2.filter2D(linear, -1, psf, borderType=cv2.BORDER_REFLECT_101)
    motion = linear_to_srgb(blurred)
    shot_z = rng.standard_normal(clean.shape, dtype=np.float32)
    read_z = rng.standard_normal(clean.shape, dtype=np.float32)
    field = illumination_field(clean.shape[0], clean.shape[1], center_x, center_y)
    both = low_light(blurred, field, float(record['exposure_linear']),
                     float(record['photons']), float(record['read_sigma_linear']),
                     shot_z, read_z)
    return motion, both


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('runs/clean70_severity_pilot'))
    parser.add_argument('--max-side', type=int, default=1600)
    parser.add_argument('--lengths', default='3,7,15', help='Comma-separated PSF lengths, e.g. 7')
    parser.add_argument('--learned', action='store_true', help='Add frozen Zero-DCE and NAFNet')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--tile', type=int, default=512)
    args = parser.parse_args()
    lengths = tuple(int(item) for item in args.lengths.split(','))
    if not lengths or any(length < 3 or length > 25 for length in lengths) or len(lengths) != len(set(lengths)):
        parser.error('--lengths must be unique integers from 3 to 25')
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'examples').mkdir(exist_ok=True)
    with (args.data / 'manifest.csv').open(encoding='utf-8', newline='') as stream:
        manifest = list(csv.DictReader(stream))
    selected = [r for r in manifest if r['source_kind'] == 'user-provided physical photo']
    if len(selected) != 6:
        raise ValueError('Expected exactly six previously user-provided physical source photos')
    ocr = RapidOCR()
    models = load_models(args.device) if args.learned else None
    rows, orientation_rows = [], []
    start_all = time.perf_counter()
    for position, record in enumerate(selected, 1):
        clean_original = read_rgb(args.data / record['clean_path'])
        low_original = read_rgb(args.data / record['low_light_path'])
        # The original low-light image must be exactly reproducible from the
        # generator parameters before its noise draws are reused for mixed.
        linear = srgb_to_linear(clean_original)
        rng = np.random.default_rng(int(record['seed']))
        rng.uniform(15, 165)
        center_x = rng.uniform(-.22, .22)
        center_y = rng.uniform(-.22, .22)
        field = illumination_field(clean_original.shape[0], clean_original.shape[1],
                                   center_x, center_y)
        regenerated_low = low_light(linear, field, float(record['exposure_linear']),
                                    float(record['photons']), float(record['read_sigma_linear']),
                                    rng.standard_normal(clean_original.shape, dtype=np.float32),
                                    rng.standard_normal(clean_original.shape, dtype=np.float32))
        if not np.array_equal(low_original, regenerated_low):
            raise ValueError(f'{record["id"]}: original low-light noise reproduction failed')
        clean_sized = resize_pair(clean_original, args.max_side)
        orientation_candidates = []
        for turns in range(4):
            text, lines = read_ocr(ocr, rotated(clean_sized, turns))
            orientation_candidates.append((orientation_score(lines), turns, text, len(lines)))
            orientation_rows.append({'id': record['id'], 'turns_ccw': turns,
                                     'degrees_ccw': turns * 90,
                                     'confidence_weighted_char_score': round(orientation_score(lines), 3),
                                     'ocr_lines': len(lines), 'ocr_text': text})
        _, turns, clean_text, _ = max(orientation_candidates, key=lambda x: (x[0], -x[1]))
        clean_view = rotated(clean_sized, turns)
        clean_norm = normalize(clean_text)
        for length in lengths:
            motion_original, mixed_original = generate_pair(clean_original, record, length)
            conditions = {'clean': clean_original, 'low_light': low_original,
                          'motion_blur': motion_original, 'low_light_motion_blur': mixed_original}
            for condition, source in conditions.items():
                base = rotated(resize_pair(source, args.max_side), turns)
                if base.shape != clean_view.shape:
                    raise ValueError(f'Geometry mismatch: {record["id"]} {condition}')
                for method, (image, restore_ms) in methods_for(condition, base, models, args.tile).items():
                    start = time.perf_counter()
                    text = clean_text if condition == 'clean' else read_ocr(ocr, image)[0]
                    ocr_ms = 1000 * (time.perf_counter() - start)
                    found = normalize(text)
                    rows.append({'id': record['id'], 'source_group': record['source_group'],
                                 'blur_length_px': length, 'condition': condition, 'method': method,
                                 'turns_ccw_from_clean': turns, 'clean_ocr_text': clean_text,
                                 'ocr_text': text, 'exact_clean_ocr_agreement': int(bool(clean_norm) and found == clean_norm),
                                 'char_similarity_to_clean': round(difflib.SequenceMatcher(None, clean_norm, found, autojunk=False).ratio(), 5) if clean_norm else '',
                                 'recognized_characters': len(found),
                                 'psnr_db': '' if condition == 'clean' else round(float(peak_signal_noise_ratio(clean_view, image, data_range=255)), 4),
                                 'ssim': round(float(structural_similarity(clean_view, image, data_range=255, channel_axis=2)), 5),
                                 'restore_ms': restore_ms, 'ocr_ms': round(ocr_ms, 2)})
                    if args.learned and position <= 2 and condition == 'low_light_motion_blur':
                        cv2.imwrite(str(args.output / 'examples' / f'{record["id"]}_mixed_psf{length}_{method}.jpg'),
                                    cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
                if position <= 2 and condition != 'clean':
                    cv2.imwrite(str(args.output / 'examples' / f'{record["id"]}_{condition}_psf{length}.jpg'),
                                cv2.cvtColor(base, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
            write_csv(args.output / 'per_image.csv', rows)
            print(f'{record["id"]} length={length} {time.perf_counter()-start_all:.1f}s', flush=True)
    write_csv(args.output / 'orientation_candidates.csv', orientation_rows)
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row['blur_length_px'], row['condition'], row['method'])].append(row)
    summary = []
    for (length, condition, method), part in sorted(grouped.items()):
        summary.append({'blur_length_px': length, 'condition': condition, 'method': method,
                        'images': len(part), 'exact_clean_ocr_agreement': sum(int(r['exact_clean_ocr_agreement']) for r in part),
                        'mean_char_similarity_to_clean': round(float(np.mean([r['char_similarity_to_clean'] for r in part if r['char_similarity_to_clean'] != ''])), 4) if any(r['char_similarity_to_clean'] != '' for r in part) else '',
                        'median_recognized_characters': round(float(np.median([r['recognized_characters'] for r in part])), 1),
                        'mean_psnr_db': round(float(np.mean([float(r['psnr_db']) for r in part])), 3) if condition != 'clean' else '',
                        'mean_ssim': round(float(np.mean([r['ssim'] for r in part])), 4)})
    write_csv(args.output / 'summary.csv', summary)
    metadata = {'sources': len(selected), 'provenance': 'previously user-provided physical clean photos',
                'artifacts': 'simulated only', 'blur_psf_lengths_px': lengths,
                'blur_angle': 'same per-source angle as original manifest',
                'low_light': 'same original low-light image and noise draws',
                'orientation': 'chosen using clean image OCR score; annotation-assisted diagnostic, not deployable',
                'ground_truth_target_labels': 0, 'clean_ocr_is_ground_truth': False,
                'learned_models': args.learned, 'device': args.device, 'tile': args.tile,
                'runtime_seconds': round(time.perf_counter()-start_all, 2)}
    (args.output / 'run_info.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    report = ['# Six-photo blur severity and orientation pilot', '',
              'The orientation is selected using the clean source image and transferred to all paired corruptions. This is an assisted diagnostic.',
              'All artifacts are simulated. Agreement with clean OCR is not target-field accuracy.', '',
              '| PSF px | Condition | Method | Exact clean-OCR agreement | Mean character similarity |',
              '|---:|---|---|---:|---:|']
    for row in summary:
        report.append(f"| {row['blur_length_px']} | {row['condition']} | {row['method']} | {row['exact_clean_ocr_agreement']}/{row['images']} | {row['mean_char_similarity_to_clean']} |")
    (args.output / 'report.md').write_text('\n'.join(report) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
