# ECE253 low-light confirmation on a new public holdout

This confirms the one promising mechanism observed in the prior DataHub run:
adding an adaptive denoise→CLAHE candidate to a conservative OCR-confidence
gate. It keeps the original ECE253 equipment-label project and artifact setup.

The earlier result on 400 words is now exploratory, because it was inspected.
This script locks the exact algorithm and 0.01 confidence margin **before**
sampling another 400 unused IIIT5K words. Its primary comparison is
adaptive-denoise gate versus an otherwise identical gate without denoising at
the darkest predefined exposure 0.055. Fixed-h denoising and the other two
exposures are secondary ablations. No parameters are chosen on this holdout.

Upload `ECE253_confirmatory_lowlight_DataHub.zip` beside the existing
`ECE253_public_experiments` folder in DataHub. The folder must also contain
`run_adaptive_lowlight_study.py` from the previous run, plus the original data,
Zero-DCE model and `.venv`.

```bash
python -m zipfile -e ECE253_confirmatory_lowlight_DataHub.zip ECE253_public_experiments
cd ECE253_public_experiments
DEVICE=$(.venv/bin/python -c "import torch; print('cuda' if torch.cuda.is_available() else 'cpu')")
.venv/bin/python run_confirmatory_lowlight.py --count 400 --device "$DEVICE" --output runs/confirmatory_lowlight_400
cd ..
python -c "import shutil; shutil.make_archive('ECE253_confirmatory_lowlight_results','zip','ECE253_public_experiments/runs','confirmatory_lowlight_400')"
```

Download `ECE253_confirmatory_lowlight_results.zip` and share it for audit.
Running this on DataHub uses no local GPU. The output includes every OCR
prediction, the word indices, selected branches, exact/CER summaries, paired
rescue/harm counts, exploratory bootstrap intervals, and model/data checksums.

All darkening is simulated. This remains a public word-crop study, not a
physical-device external validation. A positive result here supports a
preliminary method comparison, not a publication claim by itself.
