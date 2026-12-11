# IIIT5K follow-up experiments

This is a public-data **simulation**, not a self-collected equipment-label study.
It adds three checks to the prior 300-word experiment:

1. A task-aware selector compares the frozen OCR model's confidence for raw, CLAHE, NAFNet, and CLAHE→NAFNet. One confidence margin is chosen using 200 development words only. A second selector calibrates the OCR confidence separately for each method using development labels. Both are evaluated on 300 disjoint words. Neither set overlaps the prior 300-word study or the five pilot examples. These are pipeline-level modifications; NAFNet weights are unchanged.
2. Wiener sensitivity uses the true synthetic PSF, controlled length/angle perturbations, and a fixed 9-pixel/75-degree prior that does **not** receive the true PSF. The perturbed cases are sensitivity diagnostics, not blind estimates. The fixed prior is non-oracle but is not an estimated kernel.
3. A 3×3 synthetic severity grid tests three illumination multipliers and three blur lengths on 120 evaluation words. It reports word accuracy, CER, PSNR, and SSIM.

The development and evaluation subsets are both drawn from the **IIIT5K test split**, not a new independent dataset. The prior study motivated the method candidates; treat this as a disjoint within-dataset replication, not a pristine external benchmark. Use the original 300-word results separately.

## DataHub commands

Upload `ECE253_followup_DataHub.zip` to the DataHub home folder. In the terminal, run:

```bash
python -m zipfile -e ECE253_followup_DataHub.zip .
cd ECE253_followup
bash run_on_datahub.sh
```

Then download `ECE253_followup_results.zip` from DataHub. The runner reuses the earlier working environment and pinned assets if `ECE253_public_experiments` is beside this new folder; otherwise it downloads them. The code records dataset/model hashes and all selected indices. CPU execution can take several minutes.

## Outputs and interpretation

- `manifest.json`: deterministic split, model hashes, parameter grid, limitations.
- `main_per_image.csv` / `grid_per_image.csv`: all predictions, confidence, exact match, edits, image fidelity, runtimes.
- `gate_tuning.csv`: development-only threshold selection. `calibration.json` contains development-only confidence calibrators. The gate prediction CSVs contain evaluation predictions and selected branches.
- `main_summary.csv`, `grid_summary.csv`, `paired_differences.csv`, `report.md`: aggregate values and paired bootstrap intervals.
- `adaptive_accuracy.png`, `psf_sensitivity.png`, `severity_heatmaps.png`: report-ready figures.

Do not describe the fixed-prior Wiener as a calibrated blind deconvolution method. Do not claim that public cropped-word OCR accuracy equals equipment-ID accuracy. The team's midterm deck reports self-captured photos, but this package does not use or evaluate them; curate those originals and report their verified labels and results separately.
