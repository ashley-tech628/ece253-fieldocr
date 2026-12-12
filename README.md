# FieldOCR

**Artifact-aware restoration for equipment identifier recognition**

ECE 253 final project · Ashley Liu and Lukun He · UC San Diego

A field photo is useful only when the complete identifier can be read. FieldOCR studies how low illumination, directional camera motion, and their combination affect that task. We compare classical and learned restoration methods on paired inputs, keep the OCR reader fixed within each comparison, and report image fidelity and exact text recognition separately.

## System

![FieldOCR system architecture](assets/architecture.png)

The same clean source produces three aligned artifact conditions. Classical and learned candidates are evaluated against the **same OCR endpoint**. The lower branch is our equipment-specific bounded residual model: CLAHE preprocessing, six convolutional blocks, a zero-initialized RGB head, and a bounded update. Checkpoints are selected on validation PSNR.

## Results at a glance

| Study | Controlled comparison | Result |
| --- | --- | --- |
| Low light, IIIT5K · 400 word crops · exposure 0.055 | Raw → adaptive denoise gate | **73.75% → 76.75%** exact word match |
| Low light, same holdout | Gate without denoising → adaptive denoise gate | **76.00% → 76.75%**; this is the predeclared primary contrast |
| Motion blur, IIIT5K · 300 matched crops | Raw → NAFNet | **72.67% → 78.00%** exact word match |
| Combined artifacts, six physical-photo sources | CLAHE → CLAHE + bounded residual | **12.59 → 17.78 dB** mean PSNR; target retrieval stays **4/6** |

The fixed-denoise gate reaches **77.75%** on the low-light holdout as a secondary ablation. True-PSF Wiener filtering reaches **82.67%** on the blurred word crops, but it is an **oracle**: the true blur kernel is supplied. With the tested length and angle errors, its accuracy falls to **60.00%**.

### Public word-crop benchmarks

![IIIT5K low-light and motion-blur results](assets/public_results.png)

The dashed line in each panel marks the raw-input accuracy. Every point uses the same crop set and reader within its condition. The public low-light and blur studies use **different evaluation sets** and must be interpreted separately.

### Equipment photos under both artifacts

![Combined-artifact equipment results](assets/equipment_results.png)

The residual model improves paired image fidelity by **5.19 dB over CLAHE**, while the target appears in an OCR candidate line for **4 of 6** physical-photo sources under both methods. This is why the project reports a text endpoint alongside PSNR and SSIM.

## Experimental design

| Data | Role | Evaluation |
| --- | --- | --- |
| [IIIT5K](https://cvit.iiit.ac.in/projects/SceneTextUnderstanding/IIIT5K.html) | Labeled word crops with controlled low light and blur | Exact word match, CER, PSNR, SSIM |
| [LOL-v2 Real](https://github.com/flyywh/CVPR-2020-Semi-Low-Light) | Aligned real low-light pairs | Paired image fidelity |
| [LSTR / ESTR](https://arxiv.org/abs/2604.23685) | Synthetic-dark text training and real-night transfer | Exact word match under reader adaptation |
| Project equipment set | Full-scene labels, detection and restoration stress tests | Paired fidelity and candidate-field retrieval |

The equipment set contains **70 clean source scenes** and three deterministic variants per source: low light, motion blur, and both. Its 280 aligned images are split **by source**, with 53 train, 11 validation, and 6 exploratory test sources. Related variants never cross splits. The original corruption uses exposure factor **0.16**, shot/read noise, and a source-dependent **9–18 px** line-shaped point-spread function. Later learned-restoration experiments use a separate **fixed 7 px** blur protocol; their scores are not pooled with the original protocol.

Source provenance matters: the 70 clean scenes comprise **6 physical photographs, 37 generated scenes, 14 web photographs, and 13 web-image screenshots**. The degraded variants are simulated from those clean sources. The six physical-photo target strings are provisional visual transcriptions, so their target-retrieval counts are exploratory. “Target found” means the string occurs in at least one OCR candidate line; it does not mean the entire transcript is correct.

## Methods and controls

- **Low light:** CLAHE, Zero-DCE, denoising followed by CLAHE, a paired U-Net enhancer, and confidence-based view selection.
- **Motion blur:** Wiener inversion under true and perturbed PSFs, pretrained NAFNet, and OCR gates. The true-PSF result is reported only as an oracle control.
- **Combined artifacts:** single restorers, both processing orders, joint NAFNet fine-tuning, and an equipment-specific CLAHE residual model.
- **System checks:** fixed-reader comparisons, reader-capacity controls, crop/multiscale experiments, source-disjoint splits, and validation-only checkpoint selection.

For the learned equipment branch, the corrected image is <code>x̂ = c + 0.20 tanh(fθ(c))</code>, where <code>c = CLAHE(y)</code>. Training uses paired pixel loss plus a weighted gradient loss. The bounded update limits how far the network can move the CLAHE output.

## Reproduce

The committed summary tables are in [results](results/). To regenerate the two README result graphics directly from those CSVs:

~~~bash
python -m pip install matplotlib numpy
python scripts/build_readme_figures.py
~~~

To rerun the experiments, use **Python 3.11** on DataHub, install [requirements_datahub.txt](requirements_datahub.txt), obtain each public dataset from its provider, and follow the matching command file in [docs](docs/). For example, the low-light confirmation and equipment residual studies have their own DataHub READMEs. Full experiment runs also require their original model checkpoints and the permitted clean equipment inputs; these are not redistributed in this repository.

| Experiment | Script | Exported summary |
| --- | --- | --- |
| IIIT5K low-light confirmation | [run_confirmatory_lowlight.py](scripts/run_confirmatory_lowlight.py) | [confirmatory_lowlight.csv](results/confirmatory_lowlight.csv) |
| Blur and combined ablations | [run_followup_experiments.py](scripts/run_followup_experiments.py) | [followup_blur_mixed.csv](results/followup_blur_mixed.csv) |
| Equipment residual training | [train_clean70_clahe_residual.py](scripts/train_clean70_clahe_residual.py) | [equipment_residual.csv](results/equipment_residual.csv) |
| Joint NAFNet control | [train_clean70_joint_nafnet.py](scripts/train_clean70_joint_nafnet.py) | [equipment_joint_nafnet.csv](results/equipment_joint_nafnet.csv) |
| Reader identity and transfer | [run_lstr_strong_recognizer.py](scripts/run_lstr_strong_recognizer.py), [run_lstr_trocr_finetune.py](scripts/run_lstr_trocr_finetune.py) | [reader control](results/public_reader_control.csv), [transfer](results/lstr_trocr_transfer.csv) |

[dataset_info.json](dataset_info.json) records the corruption parameters. [dataset_manifest_public.csv](dataset_manifest_public.csv) and [make_clean70_corruptions.py](scripts/make_clean70_corruptions.py) document source grouping and paired generation. The numerical tables and figure code allow the reported comparisons to be audited without publishing third-party images or large model weights.

## Team

Ashley Liu — 60% · Lukun He — 40%

