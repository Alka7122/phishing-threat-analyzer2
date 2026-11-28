# Architecture

The CLI (`app/main.py`) and Flask app (`app/web.py`) share analyzer functions.
Submitted URL destinations are never fetched.

## URL flow

`url_validation.parse_http_url` enforces HTTP(S), hostname/port syntax and input
limits. `analyzers/url_analyzer.py` produces rule evidence.
`ml/predict.py` validates and caches the trusted model bundle.

The current `models/url_classifier.pkl` contains a
`ml/url_pipeline.EnsembleURLClassifier`. A character TF-IDF/Logistic Regression
pipeline reads normalized URL text while a Random Forest reads the existing
21 structural features. A logistic model combines their logits, fitted on
separate calibration records. The URL normalizer retains path/query text and an
explicit user-info marker. It does not maintain a trusted-domain allowlist.

A model positive or rule score >=50 produces Phishing; rule score >=20 produces
Suspicious; otherwise complete analysis produces Safe. Missing models preserve
strong rule findings and make other results Suspicious/incomplete.

## Email flow

`email_content.py` parses visible text, HTML destinations and visible URL text,
resolves relative URLs only with an explicit HTML base, and deduplicates links.
`analyzers/email_analyzer.py` checks sender syntax and English rule evidence.
Sender omission is explained as a skipped optional check with no threat points.
Display names use `email.utils.parseaddr`. Syntax is not authentication.
Credential rules require request context rather than the word password alone.

`email_combined_analyzer.py` combines email rules and individual URL results.
Invalid links and link limits preserve prior findings and mark analysis incomplete.
`ml/predict_email.py` builds the same visible subject/body text used by training.
The calibrated word/character TF-IDF model can raise Safe to Suspicious.
`email_hybrid_analyzer.py` preserves rule/URL decisions; the email model alone
cannot confirm phishing because its source labels include broad unwanted mail.

`batch_analyzer.py` and `combined_analyzer.analyze_combined_urls` share the
normal predictors and combination functions. They batch model calls for corpus
evaluation without changing rule scoring or completeness policy.

## Training and artifacts

`ml/prepare_accuracy_data.py` prepares pinned public sources. URL downloads read
only metadata columns from the PhreshPhish parquet shards. Curated email CSVs
are checked against publisher MD5s. OWASP paragraphs retain document attribution.
Source revisions and checksums are recorded in a local manifest.

`ml/training_data.py` removes duplicates/conflicting labels and creates fit,
calibration, and validation splits. URL groups are registered domains using
tldextract's offline bundled public suffix snapshot with private suffixes.
Official normalized test URLs are excluded before splitting. Email groups hash
normalized visible body text; the 525 supplemental security-advice paragraphs
are split by source document. No test labels select the decision threshold.

`ml/train_final_model.py` trains the URL ensemble.
`ml/train_email_final_model.py` trains the word/character email pipeline and
fits sigmoid calibration separately. Security-advice fit rows have weight 8;
ordinary training rows have weight 1.
`ml/training_metrics.py` selects the validation threshold maximizing F1 subject
to a 2% validation false-positive ceiling. The ceiling is a selection rule, not a
performance guarantee for the complete app or unseen data.

Current artifacts are `models/url_classifier.pkl` and
`models/email_logistic_regression.pkl`. The email text format is
`subject_body_visible_v2`; older formats must be retrained. A legacy structural
URL bundle remains explicitly supported by the loader for compatibility tests.

`ml/model_cache.py` caches validated trusted artifacts by path, modification time,
size, and validator under a lock, retaining up to four bundles.
Only trusted joblib/pickle files may be loaded. Datasets and binaries are not in Git.

## Interfaces, safety, and evaluation

`limits.py` centralizes input limits. Jinja escapes user content, submitted form
values survive errors, suspicious URLs remain text, and the route sends
no-cache and restrictive content-security headers. Debugging is disabled and
the development server binds to localhost. CLI output escapes terminal controls.

Tests cover invalid input, partial checks, model formats, real synthetic model
serialization, batch/single agreement, contextual rules, and UI rendering.
`ml/evaluate_accuracy.py` evaluates prepared URL/email test corpora with current
artifacts. `ml/evaluate_hybrid.py` evaluates a user-supplied labeled email CSV
with explicit label meaning and positive-verdict policy.

See [accuracy-evaluation.md](accuracy-evaluation.md) for complete application
metrics, coverage, data leakage controls, and remaining errors. Historical
component scores are not complete-app results.
