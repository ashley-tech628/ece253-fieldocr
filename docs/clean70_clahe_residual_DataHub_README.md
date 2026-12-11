# ECE253 CLAHE + bounded residual experiment

The previous NAFNet fine-tuning improved over pretrained NAFNet but remained
below CLAHE on mixed-degradation validation PSNR and low-light OCR. This new
experiment starts from full-image CLAHE, trains a small bounded residual CNN,
and keeps the CLAHE-equivalent step-0 checkpoint unless mixed-degradation
validation PSNR improves. It trains on 53 images, selects on 11 source-group
disjoint images, and reports an exploratory six-photo test. No result is
assumed in advance.

Upload `ECE253_clean70_clahe_residual_DataHub.zip` to DataHub beside the
already extracted `ECE253_clean70_degraded` dataset and existing
`ECE253_public_experiments` folder. Run from the home directory:

```bash
set -e
python -m zipfile -e ECE253_clean70_clahe_residual_DataHub.zip ECE253_public_experiments
cd ECE253_public_experiments
.venv/bin/python train_clean70_clahe_residual.py \
  --data ../ECE253_clean70_degraded \
  --labels target_labels_draft.csv \
  --steps 2000 --patch 128 --batch-size 4 \
  --output runs/clean70_clahe_residual
cd ..
python -c "import shutil; shutil.make_archive('ECE253_clean70_clahe_residual_results','zip','ECE253_public_experiments/runs','clean70_clahe_residual')"
```

Download and send `ECE253_clean70_clahe_residual_results.zip`. The output
contains the selected checkpoint, fixed split, training log, per-image results,
summary, and visual examples. The train/test split is unchanged from the
previous experiment, making the comparison direct. The six target-label
transcriptions are unverified visual drafts. Clean-image OCR agreement is a
proxy, not ground-truth recognition accuracy.

If DataHub reports CUDA out-of-memory, use `--batch-size 2` and a new output
directory. The GPU is used only on DataHub; the local machine does not train.
