# Rule-Guided Semantic Change Detection in Remote Sensing: A Benchmark and Vision-Language Baseline

## Background

Conventional change detection identifies where land-cover changes occur, but practical monitoring often requires detecting only changes that satisfy specific planning, ecological, or spatial rules. Rule-Guided Semantic Change Detection (RG-SCD) addresses this need by using natural-language instructions and geospatial priors to segment rule-relevant changed objects while suppressing irrelevant changes.

## RuleCD Dataset

RuleCD is instantiated from two public semantic change detection datasets, HRSCD and Hi-UCD. Primitive change layers are first extracted from the bi-temporal semantic maps. Parameterized geospatial operators are then applied to these layers to construct adjacency, isolation, buffer, area-threshold, restoration, and road-influence rules.

### Rule taxonomy and annotation format

R1–R7 denote planning boundary, built-up influence zone, exclusion region, ecological buffer, restoration, attribute or area rule, and road influence zone, respectively. Each sample includes bi-temporal images, a natural-language instruction, a rule category, a reference mask, a rule mask, and a ground-truth mask. The reference mask identifies the object or region used to instantiate the rule, the rule mask encodes the corresponding spatial prior, and the ground-truth mask retains complete changed objects that satisfy the query. NTQ denotes a valid rule query for which no changed object in the current scene satisfies the rule.

<p align="center">
  <img src="dataset_examples.jpg" width="92%" alt="Representative RuleCD rule categories and annotation format">
</p>

### Dataset statistics

| Dataset | Source | Image size | Train | Validation | Test | Total |
|---|---|---:|---:|---:|---:|---:|
| RuleCD-HRSCD | HRSCD | 512 × 512 | 4,804 | 488 | 1,208 | 6,500 |
| RuleCD-HiUCD | Hi-UCD | 512 × 512 | 2,762 | 300 | 1,889 | 4,951 |

RuleCD-HRSCD contains R1–R6 and NTQ samples, while RuleCD-HiUCD contains R1–R7 and NTQ samples.

| Dataset | R1 | R2 | R3 | R4 | R5 | R6 | R7 | NTQ | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RuleCD-HRSCD | 2,203 | 445 | 245 | 424 | 51 | 2,204 | – | 928 | 6,500 |
| RuleCD-HiUCD | 201 | 76 | 155 | 305 | 191 | 271 | 184 | 3,568 | 4,951 |

## Method

We further propose RAViL, a Rule-Aware Vision-Language baseline that jointly models bi-temporal remote sensing images, natural-language rule instructions, and rule-specific spatial priors by integrating rule-conditioned vision-language encoding, dual-path bi-temporal change extraction, feature-level rule-field modulation, logit-level rule prior injection, and rule-conditioned mask decoding.

## Availability

This repository currently serves as the project page for RuleCD and RAViL. Dataset annotations, preprocessing instructions, source code, trained checkpoints, and reproducible evaluation scripts will be provided after the public release.


