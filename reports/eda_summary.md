# Exploratory Data Analysis (EDA)

## Dataset Overview

- Dataset: Financial PhraseBank
- Total samples: 4846
- Columns: text, sentiment
- Number of classes: 3
- Missing values: 0
- Duplicate rows: 6

## Class Distribution

| Class | Count | Percentage |
|-------|------:|-----------:|
| Neutral | 2879 | 59.41% |
| Positive | 1363 | 28.13% |
| Negative | 604 | 12.46% |

## Text Length Analysis

- Mean: 128.13 characters
- Median: 119 characters
- Minimum: 9 characters
- Maximum: 315 characters
- Standard deviation: 56.53 characters

### Average Text Length by Class

- Negative: 125.76 characters
- Neutral: 125.07 characters
- Positive: 135.65 characters

## Visualizations

![Class Distribution](class_distribution.png)

![Text Length Distribution](text_length_distribution.png)

## Key Findings

- The dataset is imbalanced, with neutral texts
  representing the majority class.
- No missing values were detected.
- Six duplicate rows require processing before training.
- Positive texts are slightly longer on average.
- Stratified splitting should be used to preserve
  the class distribution.
- Macro F1 should be used as the primary evaluation
  metric due to class imbalance.