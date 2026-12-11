# DataHub: strong frozen OCR baseline on new LSTR test identities

This package compares the existing RapidOCR recognizer with the official
PP-OCRv6 medium text recognizer on the **same** 500 LSTR test word crops.
It excludes 1,600 IDs previously used in our LSTR studies. There is no
training or selection based on the new 500 labels. It evaluates low light,
7-pixel synthetic directional blur of well-lit images, and the combination
(blur applied to official LSTR low-light images). Raw and CLAHE views are
compared for each condition. Word exact accuracy, CER, per-image predictions,
and recognition time are saved.

This is a **strong baseline diagnostic**, not the proposed novel method.
PP-OCRv6 was pretrained by its authors, and overlap between its pretraining
sources and LSTR source images has not been independently audited. Treat
the result accordingly. The official PP-OCRv6/v5 model-table scores use
different internal evaluation sets and are not directly comparable.

The LSTR archives should already be in `ECE253_public_experiments/data/lstr/`
from the earlier experiment. This uses a separate environment to avoid
changing the existing PyTorch experiment environment. Downloading the Paddle
framework and OCR weights requires DataHub network access.

```bash
set -e
python -m zipfile -e ECE253_strong_recognizer_DataHub.zip ECE253_public_experiments
cd ECE253_public_experiments
python -m venv .venv_ppocr
.venv_ppocr/bin/python -m pip install --upgrade pip
.venv_ppocr/bin/python -m pip install paddlepaddle paddleocr rapidocr_onnxruntime
.venv_ppocr/bin/python run_lstr_strong_recognizer.py \
  --data data/lstr \
  --excluded lstr_used_test_ids_1600.json \
  --count 500 --device cpu \
  --output runs/lstr_strong_recognizer_500
cd ..
python -c "import shutil; shutil.make_archive('ECE253_strong_recognizer_results','zip','ECE253_public_experiments/runs','lstr_strong_recognizer_500')"
```

Download `ECE253_strong_recognizer_results.zip` and share it for an audit.
If the model or a dependency fails to load, send the exact traceback. Do not
change preprocessing or select only favorable conditions after seeing the
500-image result; a revised method needs fresh evaluation samples.

Official sources: [LSTR/ESTR data](https://huggingface.co/datasets/lumimusta/Low-light_Scene_Text_Dataset),
[PaddleOCR recognition API](https://www.paddleocr.ai/latest/en/version3.x/module_usage/text_recognition.html).
