# ECE253 clean70 joint low-light and blur experiment

This overlay adds a source-group-disjoint NAFNet fine-tuning experiment to the
existing `ECE253_public_experiments` DataHub folder. It trains only on DataHub's
GPU. The overlay contains code and a **draft** six-photo target-label CSV; it
does not contain the 70-image dataset or the pretrained NAFNet checkpoint.

Upload `ECE253_clean70_joint_nafnet_fp32_DataHub.zip` beside your existing
`ECE253_clean70_degraded.zip` and `ECE253_public_experiments` directory. Run:

```bash
set -e
python -m zipfile -e ECE253_clean70_joint_nafnet_fp32_DataHub.zip ECE253_public_experiments
cd ECE253_public_experiments
.venv/bin/python train_clean70_joint_nafnet.py \
  --data ../ECE253_clean70_degraded \
  --labels target_labels_draft.csv \
  --steps 1200 --patch 128 --accum 4 \
  --output runs/clean70_joint_nafnet_fp32
cd ..
python -c "import zipfile; from pathlib import Path; src=Path('ECE253_public_experiments/runs/clean70_joint_nafnet_fp32'); out=Path('ECE253_clean70_joint_nafnet_fp32_results.zip'); z=zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED); [z.write(p,p.relative_to(src)) for p in src.rglob('*') if p.is_file() and p.name!='best_checkpoint.pth']; z.close(); print(out)"
```

Download `ECE253_clean70_joint_nafnet_fp32_results.zip` and send it back for audit.
The zipped results exclude the approximately 69 MB checkpoint; keep the
checkpoint on DataHub. The output contains `split.json`, `training_log.csv`,
`validation_per_image.csv`, `test_per_image.csv`, `summary.csv`, `report.md`,
`run_info.json`, and 18 visual comparisons in `examples/` (three conditions
for each of the six held-out photos).

This revision uses FP32 throughout training and lowers the learning rate to
`5e-6` after the prior FP16 run produced a non-finite loss at microstep 30.
It also keeps the pretrained weights as step 0 unless validation improves.
If DataHub reports CUDA out-of-memory, retry with `--patch 96 --tile 256`
and a new output directory. A GPU and the existing
NAFNet source/checkpoint in your experiment folder are required. The OCR
metric uses the frozen RapidOCR reader; its full-image clean-reference
agreement is only a proxy. The six target labels are assistant visual drafts
and should be confirmed against the source photos before reporting accuracy.

The six-photo test is exploratory because prior project runs inspected the
same photos. This experiment does not promise a gain. Validation PSNR chooses
the checkpoint; test results are only measured after checkpoint selection.
