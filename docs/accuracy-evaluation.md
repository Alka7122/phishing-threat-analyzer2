# Accuracy update — 1 November 2026

The earlier model flagged ordinary sign-in links, documentation URLs, invoices,
and password-change notices. The updated models and contextual rules greatly
reduce these false alarms on the measured data. They also miss more positive
examples. This is a tradeoff, not a claim of perfect or deployment-ready detection.

## Complete application results

“Flagged” means either Suspicious or Phishing. For email, this includes incomplete
results needing review. The before version is merged commit
`7e7f8c975cc5a9b90fdaae92ce4113bfe0bc8994` with its locally trained artifacts.
Both versions used the same filtered test records.

| Benchmark / measure | Before | Updated |
|---|---:|---:|
| URL overall accuracy, 165,906 URLs | 40.77% | 91.74% |
| Legitimate URLs incorrectly flagged | 100.00% | 2.43% |
| Phishing URLs flagged (recall) | 90.58% | 84.62% |
| URL precision | 42.57% | 96.61% |
| URL F1 | 0.5792 | 0.9022 |
| Email overall accuracy, 16,085 emails | 58.69% | 90.27% |
| Legitimate emails incorrectly flagged | 54.44% | 8.71% |
| Positive/unwanted emails flagged (recall) | 98.69% | 87.17% |
| Email precision | 37.31% | 76.66% |
| Email F1 | 0.5415 | 0.8158 |

These are full application decisions, not just model component scores.
After the change, 11,486 of 74,668 phishing URLs and 510 of 3,976 positive emails
were missed. Fewer false alarms came at the cost of lower recall.

Email coverage is 16,067/16,085 (99.89%) in both versions. Eighteen messages have
incomplete analyses (11 legitimate, 7 positive), retained as review-needed in
the table. On complete analyses alone, accuracy improves from 58.72% to 90.33%;
precision from 37.31% to 76.82%; recall declines from 98.69% to 87.15%.
The JSON report contains confusion matrices and both policies.

Counting only the URL **Phishing** verdict (excluding merely Suspicious) gives
updated accuracy 91.84%, false-positive rate 2.11%, precision 97.03%, recall
84.44%, and F1 0.9030. Do not confuse these with the flagged-risk policy above.

## Sources and exclusions

URL evaluation uses the official PhreshPhish test split at revision
`eca603e0ecd4f698f8d4d226c088659e72681239`: 168,060 raw rows, 167,949 with
supported HTTP(S) syntax, 165,906 after normalized deduplication and conflicting
label removal. Unsupported inputs are outside these URL metrics; the app rejects
them rather than calling them safe. Test labels are benign/phish.

URL training combines PhreshPhish train metadata and UCI PhiUSIIL. The original
235,370 cleaned PhiUSIIL rows had no legitimate URL with a meaningful path or
query. That shortcut made the old structural model flag normal URLs with paths.
The update adds real legitimate path/query examples and a character text model.

Internal URL fit/calibration/validation records use disjoint registered-domain
groups (offline public suffix snapshot, including private suffixes). The fit
subset is capped at 160,000 rows; calibration has 117,817 and validation 94,276.
All normalized official test URLs are excluded before splitting.
The official test set is **not fully domain-disjoint**: 8,067 evaluated test rows
share a registered domain with fit data. Similar pages and families can also remain.

Email training uses CEAS_08, SpamAssasin, and Enron from
[Zenodo record 8339691](https://zenodo.org/records/8339691), with body-normalized
grouping, duplicate filtering, conflicting-label removal, and input limits.
Fit/calibration/validation contain 52,314 / 11,235 / 11,159 rows including 525
supplemental benign paragraphs from eight pinned OWASP security-advice documents.
These paragraphs are advice prose, not authentic emails; fit paragraphs get
weight 8. Documents, not individual paragraphs, separate their splits.
The code preserves document source attribution. See the README for the
[OWASP CC BY-SA 4.0 attribution](../README.md#dataset-sources-and-attribution).

Email evaluation uses TREC_06 from the same curated record. After normalization,
deduplication, conflicting-label filtering, and exclusion of all training,
calibration, validation and historical Nazario development body groups, 16,085
records remain. The underlying labels include broad unwanted mail; they do not
establish accuracy for strictly verified phishing. Sender metadata is often absent;
omission is explained and no longer counted as threat evidence.

Pinned sources, publisher email checksums and original source links are recorded
by `app/ml/prepare_accuracy_data.py`. CSVs and model binaries remain excluded
from Git. No phishing destination or message link was visited.

## Model selection and reproducibility

The URL ensemble combines character TF-IDF/Logistic Regression with a structural
Random Forest and logistic calibration on separate calibration data. The email
model combines word and character TF-IDF/Logistic Regression, followed by sigmoid
calibration on separate calibration data. Visible HTML normalization is shared
between email training and inference.

Model families were compared using validation data. Thresholds maximize
validation F1 subject to at most 2% validation false positives. The chosen
thresholds are 0.6849100419271839 for URLs and 0.5183699482726079 for email.
This ceiling does not promise 2% false positives for the final app or new inputs.

| Component validation | Rows | False positives | Recall | F1 |
|---|---:|---:|---:|---:|
| URL ensemble | 94,276 | 1,159 / 57,962 (2.00%) | 80.31% | 0.8753 |
| Email model | 11,159 | 57 / 5,592 (1.02%) | 98.98% | 0.9898 |

The final training helpers reproduced all six measured split input sequences.
Source revisions, deterministic shard ordering, seed values and pinned
dependencies are part of the recipe. The local JSON report includes model
metadata and file hashes. Newly serialized builds can have different binary
hashes without different predictions.

**The external benchmarks were reused during development.** Their labels did not
select thresholds, but observed results informed iteration, so these scores
are not a pristine final test. They need confirmation on fresh representative
emails and URLs with labels independently verified for the intended use.
A larger URL ensemble also increases inference and training cost; the local URL
artifact is about 94 MB versus about 4 MB for the email artifact.

## Examples, rules, and remaining errors

In the same 29 handcrafted examples, false alarms drop from eight to one; all
eight threat-style cases remain flagged. All 29 agree with the Flask rendering.
Five invalid examples are rejected, incomplete cases remain explicit, and a
missing sender is explained as an optional skipped check.
Handcrafted examples were visible during development and are behavioral checks,
not an independent accuracy estimate.

Meeting/lunch invitations, project updates, an invoice, a password-change notice,
ordinary homepages, Google sign-in and a documentation path now pass their
intended examples. Display-name senders parse correctly. Credential rules still
flag explicit password-disclosure requests and contextual urgent verification.

**Known remaining false positive:** the benign security-advice example E04 is
Suspicious, despite its rule score being zero, because the text model score is
99.84%. No hardcoded safety phrase or trusted-domain override suppresses it.
A safety statement must not hide a later malicious request.

Rules remain mainly English and cannot understand arbitrary negation or context.
There is no sender authentication, reputation check, attachment scanning, MIME
decoding, or page inspection. Data bias, changing attack patterns, related
messages across datasets and broad email labels remain material limitations.

## Verification

116 automated tests pass, including real model serialization, contextual rules,
optional sender metadata, batch/single result equality, preprocessing versions,
threshold selection, and group separation. All 56 app/test Python files parse.
The current evaluator reproduces both updated complete-application benchmark
results. Browser checks confirm the Google sign-in URL and password-change
notification now show No threat detected.

To reproduce from a fresh checkout, follow README preparation/training commands,
then run:

```powershell
python -m unittest discover -s tests -v
python -m app.ml.evaluate_accuracy --url --email --output results/accuracy/accuracy-current.json
```

The local project also contains the [example test report](../results/examples/EXAMPLE-TEST-RESULTS.md),
[aggregate JSON evidence and model build metadata](../results/README.md), and the
updated runnable artifacts.
