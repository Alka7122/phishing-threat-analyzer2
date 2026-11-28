# Machine Learning Model Results

> Historical record: current models, training commands and measured complete-app results are in [accuracy-evaluation.md](accuracy-evaluation.md) and the [README](../README.md). This document describes an earlier configuration.

> Historical experiment record: the scores below describe earlier ML component
> evaluations. They do not measure the current complete application. Review
> fixes changed parsing, failure handling, rule context, and email-positive
> interpretation. Current email ML positives are called Suspicious and cannot
> escalate a weak rule to Phishing. Existing numerical thresholds remain
> unchanged. See [current architecture](architecture.md) and the README's
> `evaluate_hybrid` procedure. No new independent accuracy result is claimed.

## Contents

- [Overview](#overview)
- [URL machine learning](#url-machine-learning)
- [HTTPS bias investigation](#https-bias-investigation)
- [WWW prefix bias investigation](#www-prefix-bias-investigation)
- [URL decision threshold evaluation](#url-decision-threshold-evaluation)
- [Email machine-learning experiments](#email-machine-learning-experiments)
- [Cross-corpus email evaluation](#cross-corpus-email-evaluation)
- [Final untouched TREC-06 evaluation](#final-untouched-trec-06-evaluation)
- [Testing](#testing)
- [Main lessons](#main-lessons)
- [Limitations](#limitations)
- [Final evaluation summary](#final-evaluation-summary)
- [Conclusion](#conclusion)

## Overview

The project contains two machine-learning components:

- URL phishing detection
- Email phishing detection

The machine-learning models are combined with rule-based cybersecurity analysis.

The final application uses three classifications:

- Safe
- Suspicious
- Phishing

The main goal of the ML work was not only to achieve high accuracy, but also to investigate dataset bias, test generalization, and avoid relying on unrealistic shortcuts.

---

## URL Machine Learning

### Dataset

The URL model uses the **PhiUSIIL Phishing URL Dataset**.

The original dataset contained:

- 235,795 rows
- 56 columns

Original labels:

- `0 = phishing`
- `1 = legitimate`

For model training, the labels were converted to:

- `1 = phishing`
- `0 = legitimate`

This makes phishing the positive class when calculating precision, recall, and F1-score.

---

### Data Cleaning

The original dataset contained 425 duplicate URLs.

After duplicate removal:

- Total samples: 235,370
- Legitimate: 134,850
- Phishing: 100,520

No missing values were found in the data used by the URL model.

---

## Initial Feature Engineering

The first URL model used 13 numerical features:

1. URL length
2. Hostname length
3. Path length
4. Query length
5. Dot count
6. Hyphen count
7. Digit count
8. Slash count
9. IP address usage
10. HTTPS usage
11. Subdomain count
12. `@` symbol usage
13. Suspicious keyword count

The rule-based threat score was deliberately excluded from the ML feature set.

This keeps the rule-based and machine-learning systems separate and makes their final combination easier to explain.

---

## Initial Model Evaluation

Two algorithms were compared:

- Logistic Regression
- Random Forest

An 80/20 stratified train/test split was used with:

```text
random_state = 42
```

---

## Initial Logistic Regression

The Logistic Regression pipeline used:

- StandardScaler
- LogisticRegression
- `max_iter = 1000`
- `random_state = 42`

Results:

| Metric | Result |
|---|---:|
| Accuracy | 99.37% |
| Precision | 99.96% |
| Recall | 98.56% |
| F1-score | 99.26% |
| False positives | 8 |
| False negatives | 289 |

The performance appeared extremely strong.

However, results this high made it important to investigate whether the model was learning dataset-specific shortcuts.

---

## Initial Random Forest

Configuration:

- `n_estimators = 100`
- `random_state = 42`
- `n_jobs = -1`

Results:

| Metric | Result |
|---|---:|
| Accuracy | 99.57% |
| Precision | 99.88% |
| Recall | 99.11% |
| F1-score | 99.49% |
| False positives | 24 |
| False negatives | 179 |

Random Forest initially appeared to be the strongest model.

Feature analysis later showed that this result was misleading.

---

## HTTPS Bias Investigation

The relationship between HTTPS and the target label was investigated.

| HTTPS usage | Legitimate | Phishing |
|---|---:|---:|
| No HTTPS | 0.00% | 100.00% |
| HTTPS | 73.39% | 26.61% |

Every non-HTTPS URL in the dataset was labelled phishing.

This allowed the model to learn a strong shortcut:

```text
No HTTPS -> likely phishing
```

This is not reliable in the real world because:

- legitimate URLs can use HTTP
- phishing URLs can use HTTPS

HTTPS was therefore considered too dataset-specific for the final ML model.

---

## Sanity Testing

The model was tested using harmless URLs such as:

```text
example.com
https://example.com
https://www.example.com
https://example.org
https://example.net
```

An important problem was discovered.

For example:

```text
https://example.com
```

was classified as phishing, while:

```text
https://www.example.com
```

was classified as legitimate.

This showed that the model was still learning formatting patterns rather than general URL characteristics.

---

## WWW Prefix Bias Investigation

Further investigation showed that:

- every legitimate URL in the dataset started with `www.`
- many phishing URLs did not

This created another unrealistic shortcut:

```text
No www. prefix -> more likely phishing
```

The ML feature extraction process was therefore redesigned.

---

## URL Normalization

Before extracting the final ML features:

- URL scheme is removed from the structural representation
- leading `www.` is removed from the hostname

Therefore:

```text
example.com
https://example.com
https://www.example.com
```

produce equivalent selected ML features.

The original URL is still used by the rule-based cybersecurity analyzer.

---

## Bias-Reduced Feature Set

The final URL ML candidate uses 21 features:

1. `url_length`
2. `hostname_length`
3. `path_length`
4. `query_length`
5. `dot_count`
6. `hyphen_count`
7. `digit_count`
8. `letter_count`
9. `letter_ratio`
10. `digit_ratio`
11. `special_char_count`
12. `special_char_ratio`
13. `equals_count`
14. `ampersand_count`
15. `percent_count`
16. `path_depth`
17. `tld_length`
18. `has_ip_address`
19. `subdomain_count`
20. `has_at_symbol`
21. `suspicious_keyword_count`

The following features were excluded from the final ML model:

- `uses_https`
- `slash_count`

They may still be calculated for diagnostic purposes.

---

## Improved URL Model

After normalization and feature redesign, performance dropped significantly.

This was expected because the model could no longer rely on the strongest dataset shortcuts.

The improved 21-feature Random Forest achieved:

| Metric | Result |
|---|---:|
| Accuracy | 86.82% |
| Precision | 94.95% |
| Recall | 73.02% |
| F1-score | 82.55% |
| False positives | 781 |
| False negatives | 5,425 |

Although this result is lower than the original 99% result, it is considered more meaningful.

---

## Diagnostic Feature Comparison

The model containing the known biased features still achieved approximately:

```text
F1-score = 99.42%
```

Feature importance showed approximately:

- HTTPS usage: 44.82%
- Slash count: 12.16%

Together they represented around 56.98% of Random Forest feature importance.

Because these features were strongly related to dataset structure, the higher-performing model was rejected.

---

## URL Decision Threshold Evaluation

Random Forest normally uses a decision threshold close to:

```text
0.50
```

A lower threshold can improve phishing recall but also increase false positives.

A separate experiment used:

- Training: 60%
- Validation: 20%
- Test: 20%

The validation set was used for threshold selection.

Selected validation results:

| Threshold | Accuracy | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|
| 0.50 | 87.04% | 94.72% | 73.75% | 82.93% |
| 0.40 | 86.85% | 92.16% | 75.65% | 83.10% |
| **0.35** | **86.73%** | **90.97%** | **76.53%** | **83.13%** |
| 0.30 | 86.09% | 88.29% | 77.73% | 82.67% |

The selected threshold was:

```text
0.35
```

---

## URL Test Result

Using threshold `0.35`:

| Metric | Result |
|---|---:|
| Accuracy | 86.38% |
| Precision | 90.81% |
| Recall | 75.78% |
| F1-score | 82.62% |
| False positives | 1,541 |
| False negatives | 4,870 |

The validation and test results were relatively similar.

---

## URL Evaluation Limitation

The URL test portion should not be described as a completely untouched final test set for the entire project.

Earlier experiments had already used the same dataset during feature engineering and model comparison.

A stronger future evaluation would use a completely separate external URL dataset.

---

## URL Sanity Test After Redesign

After normalization, the following benign URLs were classified as legitimate:

```text
example.com
https://example.com
https://www.example.com
https://example.org
https://example.net
```

Equivalent `.com` forms produced the same ML phishing score:

```text
17.75%
```

A deliberately suspicious reserved example:

```text
http://192.0.2.1/login/verify-account
```

was classified as phishing with:

```text
100.00% ML phishing score
```

These examples are sanity tests and do not replace statistical evaluation.

---

## Final URL Model Selection

The selected URL model is:

**Bias-reduced Random Forest**

Configuration:

- 100 trees
- `random_state = 42`
- `n_jobs = -1`
- 21 selected features
- HTTPS excluded from ML
- slash count excluded from ML
- scheme normalized away
- leading `www.` normalized away
- threshold `0.35`

The final model intentionally sacrifices some benchmark performance to reduce known dataset bias.

---

## URL Deployment Model

The deployment model is trained using all cleaned URL feature data after model and threshold selection.

The saved model bundle contains:

- trained Random Forest
- expected feature names
- label mapping
- selected threshold

Saved model:

```text
models/url_random_forest.pkl
```

It can be regenerated with:

```text
python -m app.ml.train_final_model
```

The model artifact is ignored by Git.

---

## URL ML Score Interpretation

The Random Forest returns a score using `predict_proba()`.

The application describes this as:

```text
ML phishing score
```

It should not be interpreted as a perfectly calibrated real-world probability.

---

## URL Integration

The URL ML result is combined with rule-based cybersecurity analysis.

The final decision logic is:

```text
ML predicts Phishing
    -> Phishing

OR

Rule score >= 50
    -> Phishing

ELSE IF rule score >= 20
    -> Suspicious

ELSE
    -> Safe
```

A weighted average is not used because the ML score and manually constructed rule score have different statistical meanings.

---

## Email Machine-Learning Experiments

### Initial CEAS-08 Baseline

The first email model used:

- subject + body text
- TF-IDF
- unigrams and bigrams
- Logistic Regression
- 80/20 stratified split
- `random_state = 42`

The cleaned CEAS-08 dataset contained:

```text
39,100 emails
```

after duplicate removal.

Internal CEAS holdout results:

| Metric | Result |
|---|---:|
| Accuracy | 99.36% |
| Precision | 99.38% |
| Recall | 99.47% |
| F1-score | 99.43% |
| False positives | 27 |
| False negatives | 23 |

These results were extremely high.

---

## Email Dataset Bias Investigation

Feature inspection showed that the email model was learning some source-specific vocabulary.

Examples of legitimate-associated terms included:

- `python`
- `opensuse`
- `perl`
- `postfix`
- `spamassassin`

Examples of positive-associated terms included:

- `cnn`
- `cnn com`
- `replica`
- `watches`
- `prince`

This suggested that the model was partly learning characteristics of the source datasets.

---

## Email Manual Sanity Testing

Several manually created messages were tested.

A legitimate password-reset message was incorrectly classified as positive with an ML score of:

```text
54.09%
```

This demonstrated that security-related vocabulary can create false positives.

---

## Cross-Corpus Email Evaluation

To test generalization, the CEAS-trained model was evaluated on the Nazario corpus.

Before evaluation:

- internal duplicates were removed
- 273 exact CEAS/Nazario overlaps were removed
- no conflicting labels were found

The remaining development corpus contained:

```text
2,789 emails
```

CEAS-only results on Nazario:

| Metric | Result |
|---|---:|
| Accuracy | 56.90% |
| Precision | 85.63% |
| Recall | 27.81% |
| F1-score | 41.99% |
| False positives | 73 |
| False negatives | 1,129 |

The drop from:

```text
99.43% F1
```

to:

```text
41.99% F1
```

showed that the internal CEAS evaluation strongly overestimated cross-corpus generalization.

---

## Multi-Source Email Training

SpamAssassin was added as a second training source.

After duplicate and overlap filtering:

- CEAS: 39,100 emails
- SpamAssassin: 5,571 emails
- Combined training data: 44,671 emails
- Nazario development data: 2,789 emails
- Training/development overlap: 0

Results:

| Metric | CEAS only | CEAS + SpamAssassin |
|---|---:|---:|
| Accuracy | 56.90% | 64.83% |
| Precision | 85.63% | 88.81% |
| Recall | 27.81% | 42.65% |
| F1-score | 41.99% | 57.62% |

Adding another training source improved cross-corpus performance.

---

## Ling Dataset Experiment

Ling was tested as a third training source.

Three-source training size:

```text
47,530 emails
```

Nazario development results:

| Metric | CEAS + SpamAssassin | + Ling |
|---|---:|---:|
| Accuracy | 64.83% | 63.50% |
| Precision | 88.81% | 88.67% |
| Recall | 42.65% | 40.03% |
| F1-score | 57.62% | 55.15% |

Adding Ling reduced performance.

Therefore, Ling was excluded from the final candidate.

This experiment showed that more training data does not automatically produce a better model.

---

## Email Threshold Evaluation

Nazario was treated as a development corpus.

The CEAS + SpamAssassin model was evaluated using several thresholds.

Selected results:

| Threshold | Accuracy | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|
| 0.50 | 64.83% | 88.81% | 42.65% | 57.62% |
| 0.30 | 75.80% | 85.65% | 68.29% | 75.99% |
| 0.20 | 80.24% | 82.45% | 82.29% | 82.37% |
| 0.12 | 80.14% | 77.01% | 92.07% | 83.87% |
| **0.11** | **80.14%** | **76.55%** | **93.09%** | **84.02%** |
| 0.10 | 79.63% | 75.59% | 94.05% | 83.82% |

The selected email threshold was:

```text
0.11
```

Nazario development performance at this threshold:

- Accuracy: 80.14%
- Precision: 76.55%
- Recall: 93.09%
- F1-score: 84.02%
- False positives: 446
- False negatives: 108

After this step, the model and threshold were frozen.

---

## Final Untouched TREC-06 Evaluation

TREC-06 was reserved as the final external email test corpus.

Before evaluation:

- 57 rows with invalid or missing labels were removed
- 22 duplicate rows were removed
- 242 rows overlapping development datasets were removed
- final training/test overlap was confirmed as zero

Final test set:

- Total: 16,136
- Label `0`: 12,153
- Label `1`: 3,983

The frozen model used:

- CEAS-08 + SpamAssassin
- 44,671 training emails
- subject + body text
- TF-IDF
- Logistic Regression
- threshold `0.11`

Final results:

| Metric | Result |
|---|---:|
| Accuracy | 75.75% |
| Precision | 50.45% |
| Recall | 98.14% |
| F1-score | 66.64% |
| True negatives | 8,314 |
| False positives | 3,839 |
| False negatives | 74 |
| True positives | 3,909 |

The model detected:

```text
3,909 of 3,983 positive examples
```

This produced very high recall.

The trade-off was a large number of false positives and relatively low precision.

The TREC result was not used to change the model or threshold.

---

## Email Deployment Model

The deployment email model uses the same frozen configuration:

- CEAS-08 + SpamAssassin
- 44,671 training samples
- TF-IDF
- unigrams and bigrams
- Logistic Regression
- threshold `0.11`

The saved model is:

```text
models/email_logistic_regression.pkl
```

The bundle stores:

- trained pipeline
- label mapping
- threshold
- text format version
- training sources
- training row count

The model is created with:

```text
python -m app.ml.train_email_final_model
```

The `.pkl` file is ignored by Git.

---

## Email ML Predictor

The deployment predictor is located in:

```text
app/ml/predict_email.py
```

The ML model only uses:

```text
subject + body
```

Sender analysis remains part of the rule-based email analyzer.

This keeps the deployment model consistent with the model used during evaluation.

---

## Email ML Integration

The final email application combines three sources of evidence:

- rule-based email analysis
- extracted URL analysis
- email text machine learning

Because the final email ML model achieved very high recall but relatively low precision, an ML-positive result does not automatically produce a final Phishing classification.

The final decision logic is:

```text
Rule/URL result = Phishing
    -> Phishing

Rule/URL result = Suspicious
AND Email ML = Phishing
    -> Phishing

Email ML = Phishing alone
    -> Suspicious

Rule/URL result = Suspicious
    -> Suspicious

Otherwise
    -> Safe
```

This helps reduce the impact of ML false positives.

For example, a normal meeting email produced:

```text
Rule classification: Safe
Rule score: 0
Email ML score: 35.97%
Email ML threshold: 11%
Final classification: Suspicious
```

The ML result increased the risk level but did not classify the email directly as phishing.

A phishing-style email produced:

```text
Rule classification: Phishing
Rule score: 55
Email ML score: 81.28%
Final classification: Phishing
```

This demonstrates how multiple independent signals can support the final result.

---

## Email Label Interpretation

The email datasets come from different sources and may not all use the positive class in exactly the same way.

For this reason, evaluation results should refer to:

```text
positive class
```

when the source does not clearly guarantee that every positive sample represents strict credential-phishing email.

This is an important dataset limitation.

---

## Testing

The project currently contains automated tests for:

- URL rule analysis
- URL feature extraction
- URL hybrid analysis
- email rule analysis
- extracted URL analysis
- email + URL combination
- email hybrid ML integration

After Day 12 integration:

```text
Ran 50 tests
OK
```

The ML model files themselves are generated locally and excluded from Git.

---

## Main Lessons

The most important lesson from both ML components is that very high internal test performance does not guarantee strong real-world generalization.

For URLs:

```text
Initial model
    ↓
~99% F1
    ↓
HTTPS bias discovered
    ↓
www-prefix bias discovered
    ↓
Normalization and feature redesign
    ↓
More defensible ~82.62% test F1
```

For emails:

```text
CEAS internal F1
99.43%
    ↓
Nazario cross-corpus F1
41.99%
    ↓
Multi-source training
57.62%
    ↓
Threshold tuning on Nazario
84.02%
    ↓
Frozen TREC-06 final F1
66.64%
```

These experiments demonstrate why dataset bias, external evaluation, and error analysis are important parts of machine-learning development.

---

## Limitations

### URL External Evaluation

The URL model does not currently have a completely independent external final test corpus.

The email model does have the TREC-06 external final evaluation.

### Dataset Bias

Both URL and email datasets contain source-specific patterns.

Some unknown biases may still remain.

### Random URL Splitting

Most URL experiments used random stratified splitting.

Related URLs or domains may appear across different subsets.

A future improvement would be domain-grouped splitting.

### Public Suffix Handling

Subdomain detection is simplified and does not fully understand public suffixes such as:

```text
co.uk
com.au
co.jp
```

### ML Score Calibration

Neither the URL nor email ML score should be interpreted as a perfectly calibrated real-world probability.

### Email False Positives

The selected email threshold gives very high recall but also creates many false positives.

The hybrid integration therefore prevents ML alone from immediately producing a final Phishing classification.

---

## Final Evaluation Summary

### URL Model

Selected URL model:

- Random Forest
- 21 bias-reduced features
- threshold `0.35`

Result:

| Metric | Result |
|---|---:|
| Accuracy | 86.38% |
| Precision | 90.81% |
| Recall | 75.78% |
| F1-score | 82.62% |

### Email Model

Selected email model:

- CEAS-08 + SpamAssassin
- TF-IDF
- Logistic Regression
- threshold `0.11`

Final untouched TREC-06 result:

| Metric | Result |
|---|---:|
| Accuracy | 75.75% |
| Precision | 50.45% |
| Recall | 98.14% |
| F1-score | 66.64% |

---

## Conclusion

The first machine-learning experiments produced extremely high internal scores.

Further investigation showed that some of this performance came from dataset-specific patterns.

For the URL model, HTTPS and `www.` formatting created unrealistic shortcuts. These were reduced through normalization and feature redesign.

For the email model, the 99.43% CEAS F1-score fell to 41.99% when evaluated on a different corpus. Multi-source training improved generalization, and threshold tuning increased recall. The final frozen email model achieved 66.64% F1 and 98.14% recall on the untouched TREC-06 evaluation.

The final application combines machine learning with transparent rule-based cybersecurity analysis rather than trusting either system alone.

The project therefore prioritizes:

- explainability
- bias investigation
- cross-corpus evaluation
- reproducibility
- defensive security
- realistic performance reporting

over simply reporting the highest possible benchmark score.
