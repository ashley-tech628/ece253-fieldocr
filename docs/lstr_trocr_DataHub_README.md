# DataHub: direct low-light recognizer adaptation

This follow-up responds to the audited finding that a paired pixel enhancer
improved the 600-image LSTR test gate by only 3.0 percentage points and made
accuracy worse on the 60 real ESTR word crops. It fine-tunes a **pretrained
TrOCR-small printed-text recognizer** on only the official LSTR training split,
then evaluates **1,000 different LSTR test IDs**. The package includes the 600
previous test IDs so the new test set cannot reuse them. It also re-evaluates
the 60 ESTR real words, explicitly as exploratory because those were already
inspected. The previous RapidOCR gate is evaluated on the same new inputs.

This is a test of a stronger method within the original low-light OCR project.
It is not a guarantee of improvement. The 2026 LSTR paper already explores
TrOCR fine-tuning, so cite it and do not claim this idea as new.

Upload `ECE253_lstr_trocr_DataHub.zip` beside the existing
`ECE253_public_experiments` folder. The prior LSTR archives in
`ECE253_public_experiments/data/lstr/` are reused; the Microsoft model is
downloaded to the DataHub Hugging Face cache. Run on a **DataHub CUDA GPU**:

```bash
set -e
python -m zipfile -e ECE253_lstr_trocr_DataHub.zip ECE253_public_experiments
cd ECE253_public_experiments
.venv/bin/python -m pip install 'transformers==4.46.3' 'huggingface-hub>=0.26,<1' 'safetensors>=0.4' 'sentencepiece>=0.2'
.venv/bin/python -c "import torch; print('DataHub CUDA:', torch.cuda.is_available())"
.venv/bin/python run_lstr_trocr_finetune.py --epochs 5 --batch-size 4 --accumulation 4 --test-count 1000 --output runs/lstr_trocr_finetune
.venv/bin/python package_lstr_trocr_results.py
cd ..
```

The packaging helper excludes the roughly 250 MB checkpoint from the result
ZIP and keeps it on DataHub. The train/validation split, exact predictions,
test IDs, and archive hashes are saved for audit. If the trained model proves
useful, save or download its checkpoint before DataHub storage expires.

The comparison uses exact text match with case folding and whitespace
normalization; punctuation and accents remain significant. The 1,000 selected
LSTR word crops remain synthetic low-light images. The 60 ESTR examples are
real nighttime street text, not equipment nameplates.
