import csv
import hashlib
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


ROOT = Path('outputs/ECE253_clean70_degraded')
SOURCE = Path(r'C:\Users\xinyi\OneDrive\Desktop\New folder (2).zip')
CONDITIONS = ('clean', 'low_light', 'motion_blur', 'low_light_motion_blur')


def digest(data):
    return hashlib.sha256(data).hexdigest()


rows = list(csv.DictReader((ROOT / 'manifest.csv').open(newline='', encoding='utf-8')))
assert len(rows) == 70, len(rows)
assert len({r['id'] for r in rows}) == len(rows)
assert digest(SOURCE.read_bytes()) == json.loads((ROOT / 'dataset_info.json').read_text())['source_zip_sha256']

with zipfile.ZipFile(SOURCE) as archive:
    source_files = {Path(name).name: name for name in archive.namelist() if Path(name).suffix.lower() in ('.png', '.jpg', '.jpeg')}
    assert len(source_files) == 70
    for row in rows:
        raw = archive.read(source_files[row['source_filename']])
        assert digest(raw) == row['source_sha256'], row['id']
        oriented = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert('RGB')
        if int(row['resized_for_pairs']):
            oriented = oriented.resize((int(row['paired_width']), int(row['paired_height'])), Image.Resampling.LANCZOS)
        images = {}
        hashes = []
        for condition in CONDITIONS:
            rel = row[condition + '_path']
            path = ROOT / rel
            data = path.read_bytes()
            actual_hash = digest(data)
            assert actual_hash == row[condition + '_sha256'], (row['id'], condition)
            hashes.append(actual_hash)
            with Image.open(io.BytesIO(data)) as image:
                assert image.format == 'PNG'
                assert image.size == oriented.size, (row['id'], condition)
                images[condition] = np.asarray(image.convert('RGB'))
        assert len(set(hashes)) == 4, row['id']
        assert np.array_equal(images['clean'], np.asarray(oriented)), row['id']
        assert images['low_light'].mean() < images['clean'].mean() * 0.5, row['id']
        print('validated', row['id'])

summary = {
    'source_count': len(rows),
    'condition_count': len(CONDITIONS),
    'png_count': len(rows) * len(CONDITIONS),
    'source_class_counts': dict(Counter(r['source_kind'] for r in rows)),
    'source_group_count': len({r['source_group'] for r in rows}),
    'source_hashes_match': True,
    'png_hashes_match': True,
    'clean_pixels_match_oriented_sources_except_recorded_resize': True,
    'all_four_conditions_distinct_and_aligned': True,
}
(ROOT / 'validation.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
print(json.dumps(summary, indent=2))
