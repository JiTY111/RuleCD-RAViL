# RuleCD and RAViL

Implementation of **Rule-guided semantic change detection in remote sensing: A benchmark and vision-language baseline** (*Information Fusion*, 140, 104964, 2027).

[Paper](https://doi.org/10.1016/j.inffus.2026.104964) | [Project](https://github.com/JiTY111/RuleCD-RAViL)

**Rule-Guided Semantic Change Detection (RG-SCD)** addresses this need by using natural-language instructions and geospatial priors to segment rule-relevant changed objects while suppressing irrelevant changes. **RuleCD** combines bi-temporal images, language instructions, and GIS-derived rule fields for detecting complete changed objects that satisfy geospatial rules. **RAViL** integrates dense bi-temporal features with instruction-conditioned rule priors.



## Dataset

RuleCD is instantiated from two public semantic change detection datasets, HRSCD and Hi-UCD. Each example includes the bi-temporal images, rule instruction or category, reference mask, rule-specific spatial prior, and rule-conditioned target mask. The selected samples cover topology-related rules, buffer-related rules, attribute or area constraints, restoration, road influence zones, and null-target planning queries. The reference mask identifies the object or region used to instantiate the rule, the rule mask encodes the corresponding spatial prior, and the ground-truth mask retains complete changed objects that satisfy the query.

<p align="center">
  <img src="Figs/dataset_examples.jpg" width="50%" alt="Representative RuleCD rule categories and annotation format">
</p>

| Dataset | Source | Image size | Train | Validation | Test | Total |
|---|---|---:|---:|---:|---:|---:|
| RuleCD-HRSCD | HRSCD | 512 × 512 | 4,804 | 488 | 1,208 | 6,500 |
| RuleCD-HiUCD | Hi-UCD | 512 × 512 | 2,762 | 300 | 1,889 | 4,951 |

RuleCD-HRSCD contains R1–R6 and NTQ samples, while RuleCD-HiUCD contains R1–R7 and NTQ samples.

| Dataset | R1 | R2 | R3 | R4 | R5 | R6 | R7 | NTQ | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RuleCD-HRSCD | 2,203 | 445 | 245 | 424 | 51 | 2,204 | – | 928 | 6,500 |
| RuleCD-HiUCD | 201 | 76 | 155 | 305 | 191 | 271 | 184 | 3,568 | 4,951 |

Place the prepared RuleCD data under `datasets/HRSCD/`([Download](https://drive.google.com/file/d/1oK2dfDWZEbf_vb6ZDPubPv0KC9eLNtHo/view?usp=drive_link))and `datasets/Hi-UCD/`([Download](https://drive.google.com/file/d/1pn2begTeeTflVxJx51oeHPDVT3aZjiip/view?usp=drive_link)). The [dataset guide](benchmark/README.md) describes the annotations and splits.

```bash
python tools/check_dataset.py
```

## Method

We further propose RAViL, a Rule-Aware Vision-Language baseline that jointly models bi-temporal remote sensing images, natural-language rule instructions, and rule-specific spatial priors by integrating rule-conditioned vision-language encoding, dual-path bi-temporal change extraction, feature-level rule-field modulation, logit-level rule prior injection, and rule-conditioned mask decoding.

<p align="center">
  <img src="Figs/RAViL framework.jpg" width="50%" alt="Representative RuleCD rule categories and annotation format">
</p>

## Installation

Use Linux, Python 3.12, and a CUDA GPU.

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

Place the [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) and [SAM2.1 Hiera Large](https://github.com/facebookresearch/sam2) initialization weights in:

```text
pretrained/
  Qwen3-VL-8B-Instruct/
  sam2.1_hiera_large.pt
```

## Training

Run the following commands from the repository root:

```bash
python run.py train --dataset HRSCD --seed 42 --gpu 0
python run.py train --dataset Hi-UCD --seed 42 --gpu 0
```

The supplied configurations use the paper's single-stage training: batch size 4, gradient accumulation 16, learning rate 0.0002, and up to 30 epochs. Use seeds 42, 43, and 44 for the three main runs. Checkpoints are selected by validation cumulative IoU.

## Evaluation

```bash
python run.py eval --dataset HRSCD --seed 44 --gpu 0 --checkpoint checkpoints/HRSCD/seed44.pt --checkpoint-threshold
python run.py eval --dataset Hi-UCD --seed 42 --gpu 0 --checkpoint checkpoints/Hi-UCD/seed42.pt --checkpoint-threshold
```

For a newly trained model, omit `--checkpoint-threshold` to select its threshold by validation F1 before test evaluation. The output includes overall and rule-wise scores, NTQ FPR, and exact-empty rate. Evaluation JSON scores use fractions.

## Prediction

```bash
python run.py predict --dataset HRSCD --seed 44 --gpu 0 \
  --checkpoint checkpoints/HRSCD/seed44.pt --checkpoint-threshold \
  --t1 path/to/t1.png --t2 path/to/t2.png --rule-mask path/to/rule_mask.png \
  --instruction "Identify complete new construction objects within the monitoring area." \
  --output outputs/prediction.png
```

Inputs are co-registered 512 × 512 RGB images and a binary rule mask. Input and output masks use 0/255 encoding.

## Results and checkpoints

Main results are mean ± sample standard deviation across three seeds; values are percentages.

| Dataset | F1 | IoU | NTQ FPR |
| --- | ---: | ---: | ---: |
| RuleCD-HRSCD | 45.52 ± 0.91 | 29.47 ± 0.76 | 0.66 ± 0.29 |
| RuleCD-HiUCD | 31.99 ± 1.93 | 19.05 ± 1.36 | 0.18 ± 0.05 |

The provided checkpoints are the highest-test-F1 run on each dataset:

| Dataset | Seed | F1 | Checkpoint |
| --- | ---: | ---: | --- |
| RuleCD-HRSCD | 44 | 46.17 | `checkpoints/HRSCD/seed44.pt` |
| RuleCD-HiUCD | 42 | 33.31 | `checkpoints/Hi-UCD/seed42.pt` |

- **RAViL incremental checkpoints (HRSCD and Hi-UCD)** — [Download](https://drive.google.com/file/d/1kDx4W2-onHq9fQ1lXkIs1fG4hwRvk35g/view?usp=drive_link)
- **Qwen3-VL-8B-Instruct** — [Download](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)
- **SAM2.1 Hiera Large** — [Download](https://github.com/facebookresearch/sam2)

Individual results are in `results/`. Checkpoint thresholds and preprocessing settings are recorded in `checkpoints/model_index.json` and `configs/`.

## Citation

```bibtex
@article{Zhang2027RuleCD,
  title = {Rule-guided semantic change detection in remote sensing: A benchmark and vision-language baseline},
  author = {Zhang, Ruiqian and Ji, Tingyu and Ma, Weibin and Huang, Xiao and Zhang, Hanchao and Ning, Xiaogang and Wang, Jiaming},
  journal = {Information Fusion},
  volume = {140},
  pages = {104964},
  year = {2027},
  doi = {10.1016/j.inffus.2026.104964}
}
```

## License

Project code is released under [Apache-2.0](LICENSE). Data and third-party components retain their respective terms; see [Third-party notices](THIRD_PARTY_NOTICES.md).
