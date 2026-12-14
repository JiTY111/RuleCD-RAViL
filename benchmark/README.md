# RuleCD dataset

Each query contains a bi-temporal image pair, an instruction, a spatial rule mask, and a complete-object target mask. Null-target queries (NTQs) have empty targets.

## Splits

| Dataset | Train | Validation | Test | Total | Balanced training rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| RuleCD-HRSCD | 4,804 | 488 | 1,208 | 6,500 | 6,500 |
| RuleCD-HiUCD | 2,762 | 300 | 1,889 | 4,951 | 2,593 |

`manifests/<dataset>/` contains `benchmark.jsonl` and the `train.jsonl`, `val.jsonl`, and `test.jsonl` splits. The model configurations use `main_train_with_eval.jsonl`, which includes balanced training rows and the same validation and test queries.

## Data format

Required fields are `id`, `split`, `instruction`, `t1_image`, `t2_image`, `rule_mask`, and `gt_mask`. Additional fields describe the source image, rule, numerical parameters, and reference mask.

Paths are relative to the repository root:

```text
datasets/
  HRSCD/
    images/
    annotations/
  Hi-UCD/
    images/
    annotations/
```

Images are 512 × 512 RGB tiles; masks use 0/255 encoding. The loader constructs the topological and metric rule-field channels from `rule_mask`. A `reference_mask` identifies the geographic reference used to construct that rule mask.

R1–R7 follow the paper's rule definitions. HRSCD has no R7 samples; sample IDs beginning with `neg` identify NTQs. Repeated queries share image files. `variant_from_id` identifies the source query of a training variant.

Original imagery is from [HRSCD](https://rcdaudt.github.io/hrscd/) and [Hi-UCD](https://github.com/Daisy-7/Hi-UCD-S). Their respective data-use terms apply.
