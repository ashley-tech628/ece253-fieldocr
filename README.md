# FieldOCR: artifact-aware equipment identifier recognition

ECE 253 final project by Ashley Liu and Lukun He. We test low illumination, directional motion blur, and their combination with a fixed OCR endpoint. The repository contains experiment scripts and exported summary tables; the course report provides the experimental interpretation.

## Experimental map

| Study | Main script | Output table | Endpoint |
|---|---|---|---|
| IIIT5K low-light confirmation | `run_confirmatory_lowlight.py` | `results/confirmatory_lowlight.csv` | Exact word match, CER |
| IIIT5K blur and combined ablation | `run_followup_experiments.py` | `results/followup_blur_mixed.csv` | Exact word match, PSNR, SSIM, CER |
| Equipment paired restoration | `train_clean70_clahe_residual.py` | `results/equipment_residual.csv` | PSNR, SSIM, OCR proxy, target retrieval |
| Joint NAFNet control | `train_clean70_joint_nafnet.py` | `results/equipment_joint_nafnet.csv` | Same equipment endpoints |
| Recognizer identity control | `run_lstr_strong_recognizer.py` | `results/public_reader_control.csv` | Exact word match, CER, latency |
| LSTR/ESTR transfer | `run_lstr_trocr_finetune.py` | `results/lstr_trocr_transfer.csv` | Exact word match |

Additional scripts implement the public multiview study, clean-70 generation, and generated-nameplate stress tests. Scripts retain their original command-line help (`python scripts/<name>.py --help`). Some call neighboring scripts; run them from `scripts/` or add `scripts/` to `PYTHONPATH`.

## Data and provenance

Public benchmark datasets remain at their original distribution sites: [IIIT5K](https://cvit.iiit.ac.in/projects/SceneTextUnderstanding/IIIT5K.html), [LOL-v2](https://github.com/flyywh/CVPR-2020-Semi-Low-Light), and [LSTR/ESTR](https://arxiv.org/abs/2604.23685). Obtain them according to each provider's license and terms.

The project equipment set has 70 curated clean source images and three deterministic simulated degradations per source. The clean sources have mixed provenance: 6 user-provided physical photos, 37 AI-generated scenes, 14 web photographs, and 13 web-image screenshots. The 70 images and model weights are not included here because redistribution rights differ by source and weights are large. `dataset_info.json` records the corruption design. Given the clean inputs, `scripts/make_clean70_corruptions.py` regenerates the aligned variants and manifest. The six physical-photo targets use draft visual transcriptions in the experiment and should be verified before a new confirmatory study.

The combined corruption applies directional blur in linear light before exposure reduction and shot/read noise. The generator uses exposure factor 0.16 and a source-dependent 9–18 px PSF. The original source is the splitting unit: 53 train, 11 validation, 6 exploratory test sources, with all four variants kept together.

## Reproduction outline

1. Create a Python 3.11 environment on DataHub with a CUDA-enabled PyTorch build and install `requirements_datahub.txt` plus each script's optional model dependencies. The scripts and original DataHub README files show the exact model setup.
2. Download public datasets from their sources and provide the paths expected by the CLI help. Generate the equipment variants only from clean images you are permitted to use.
3. Run the benchmark scripts, then compare their `summary.csv` output with the exported tables in `results/`.
4. Use the fixed source split, random seeds, and validation-only model selection in the scripts. Do not treat the true-PSF Wiener arm as a deployable method; it is an oracle control.

The exported tables are the exact outputs used for report plots. The six-source equipment results are exploratory, and target retrieval means the target appears in at least one OCR candidate line, not that the whole transcript is correct.

## Metrics

**Exact word match** requires every character to match after the script's normalization. **CER** is total Levenshtein edits divided by total reference characters. **PSNR/SSIM** compare an output with its aligned clean reference. **Equipment target retrieval** checks OCR candidate lines against a provisional target string. Metrics from different datasets are not directly interchangeable.
