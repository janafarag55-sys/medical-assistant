# Evaluation results

24 synthetic cases. X-rays come from the PneumoniaMNIST test split and are not from the same patients as the text and labs.

| Metric | Multi-agent | Single agent |
|---|---|---|
| Cases run | 24 | 24 |
| Correct result | 22/24 (92%) | 16/24 (67%) |
| Lab flag accuracy | 61/61 (100%) | 58/61 (95%) |
| Abstained on incomplete cases | 4/4 (100%) | 2/4 (50%) |
| Abstained on conflict cases | 6/6 (100%) | 0/6 (0%) |
| Abstained when it should answer | 2/14 (14%) | 0/14 (0%) |
| Citations that are real | 124/124 (100%) | 0/32 (0%) |
| Average seconds per case | 29.5 | 3.3 |
| Average tokens per case | 4452 | 1530 |
| Successful tool calls | 257/257 | 24/24 |

Image classifier on 624 test images: F1 (pneumonia) 0.942, macro-F1 0.914, accuracy 0.923.
