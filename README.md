# Intelligent Phishing URL & Email Threat Analyzer

A local Python application with a Flask interface and CLI. Both interfaces use
the same rules and trained models. Analysis reads URL text and email content;
it never visits a submitted destination.

The current accuracy update combines a structural URL model with a character
text model, retrains the email model with broader legitimate examples, and
chooses thresholds on separate validation data. See
[the measured results and limitations](docs/accuracy-evaluation.md).

## Run locally

Python **3.12** is the tested runtime. From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m app.web
```

Open <http://127.0.0.1:5000>. The development server binds to localhost with debug
disabled. The delivered local folder includes trained models and a
`Start-Project.cmd` launcher. Git excludes datasets and model binaries; a fresh
checkout needs the training steps below for complete analysis.

## Find your way around

| Location | Contents |
|---|---|
| [START-HERE.txt](START-HERE.txt) | Launcher instructions and dated delivery notes |
| `app/` | Flask and CLI entry points, shared parsing, validation, and limits |
| `app/analyzers/` | URL rules, email rules, and combined decisions |
| [app/ml/README.md](app/ml/README.md) | Guide to prediction, training, evaluation, and historical experiments |
| `app/templates/` and `app/static/` | Web interface template and stylesheet |
| [docs/README.md](docs/README.md) | Documentation index, requirements, architecture, and historical records |
| [results/README.md](results/README.md) | Saved accuracy reports, example results, and screenshots |
| `data/` and `data/email/` | Local URL datasets, email datasets, and source manifest |
| `models/` | Trained artifacts loaded by the predictors |
| `tests/` | Automated unit, integration, and regression checks |
| `.github/workflows/tests.yml` | Python 3.12 checks on Linux and Windows |

To understand a result, start with [the architecture](docs/architecture.md).
For hands-on examples, see the [URL and email test report](results/examples/EXAMPLE-TEST-RESULTS.md).
For measured performance and its limitations, read the
[accuracy report](docs/accuracy-evaluation.md).

## Understanding results

- **No threat detected** (internal `Safe`): all applicable checks finished with no indicators.
- **Suspicious**: risk indicators were found, or checks could not finish.
- **Phishing**: URL analysis or email rules reached the phishing decision.
- **Analysis incomplete**: a missing/incompatible model, invalid link, or link
  limit prevented checks from finishing. Existing phishing findings remain visible.

Model scores depend on the training data; they are not guarantees of safety.
Calibration does not establish a probability for arbitrary real-world messages.
The email corpora label broad unwanted mail, so the text model can raise a
message to **Suspicious** but cannot establish phishing by itself.

Sender is optional for pasted email bodies. When omitted, the app explains that
the sender check was skipped without adding threat points. Display names such
as `Alice <alice@example.com>` are parsed. Neither presence nor apparent syntax
authenticates a sender. A normal password-change notice is no longer scored as
a request to disclose a password.

## Prepare data and train current models

Training needs extra dependencies and public dataset downloads:

```powershell
python -m pip install -r requirements-training.txt
python -m app.ml.prepare_accuracy_data --url --email --include-test
python -m app.ml.clean_dataset
python -m app.ml.clean_email_dataset
python -m app.ml.train_final_model
python -m app.ml.train_email_final_model
```

Preparation reads only URL metadata from pinned PhreshPhish parquet shards,
not their HTML pages. It also downloads PhiUSIIL, the curated email CSVs, and
pinned OWASP security-advice documents. It records source versions/checksums in
`data/accuracy-source-manifest.json`. Downloads and training can take several
minutes and need substantially more memory than running the app. If you prepare
only one kind of model, use `--url` or `--email` separately.

Current artifacts:

| Artifact | Model | Measured validation-selected threshold |
|---|---|---:|
| `models/url_classifier.pkl` | Structural Random Forest + character TF-IDF / Logistic Regression, with logistic calibration | 0.684910 |
| `models/email_logistic_regression.pkl` | Word + character TF-IDF / Logistic Regression, sigmoid calibration | 0.518370 |

Thresholds are saved in each artifact. Training chooses the best validation F1
while keeping validation false positives at or below 2%; that ceiling does
**not** apply to independent data or the complete application. The 21 structural
features remain one URL ensemble input. The earlier `url_random_forest.pkl`
is not the default artifact.

URL fit, calibration, and validation groups are separated by registered domain
using an offline public suffix snapshot, including private suffixes. Official
test URLs are excluded before splitting. Email groups use normalized visible
body content; conflicting labels and duplicates are filtered. Security advice
is separated by source document. More details and row counts are in the
[accuracy report](docs/accuracy-evaluation.md).

Only load trusted local joblib/pickle artifacts: loading them executes Python
objects. Use pinned dependencies for training and runtime. Old incompatible
email text formats require retraining and produce incomplete analysis. Models
are cached per process; restart after replacing files if the copying tool
preserves both modification time and size.

## Dataset sources and attribution

- [PhreshPhish](https://huggingface.co/datasets/phreshphish/phreshphish), revision
  `eca603e0ecd4f698f8d4d226c088659e72681239`; URL training and official test metadata.
- [UCI PhiUSIIL](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset);
  source labels 0=phishing, 1=legitimate are reversed internally to 1=phishing.
- [Phishing Email Curated Datasets, Zenodo 8339691](https://zenodo.org/records/8339691);
  CEAS_08, SpamAssasin (publisher spelling), and Enron training sources; TREC_06
  evaluation; Nazario_5 historical-development overlap filtering. Labels mean
  legitimate versus positive/unwanted mail, not consistently strict phishing.
- [OWASP Cheat Sheet Series](https://github.com/OWASP/CheatSheetSeries/tree/1abd8667e9311f7ae54eb9be8fc1e28cc6a15de9),
  revision `1abd8667e9311f7ae54eb9be8fc1e28cc6a15de9`.
  525 security-advice paragraphs supplement benign training examples.
  These are advice prose, not real emails. Derived paragraphs remove markup,
  links, and code and retain document attribution in the CSV.
  OWASP text is [CC BY-SA 4.0](https://github.com/OWASP/CheatSheetSeries/blob/1abd8667e9311f7ae54eb9be8fc1e28cc6a15de9/LICENSE.md);
  retain this attribution and license when sharing the derived text.

Keep each source's attribution and usage terms with your dataset copy.
The preparer verifies the curated email files against the publisher's MD5s;
these integrity checks are not cryptographic authenticity guarantees.

## Interfaces and limits

```powershell
python -m app.web
python -m app.main
python -m app.main --body-file path/to/email-body.txt
```

CLI email bodies can span multiple lines; finish with a line containing only
`.` or EOF. The file option reads UTF-8 text/HTML, not a parsed MIME/EML message.
Sender and subject are prompted separately.

Web forms retain submitted values after errors. User content is HTML-escaped
and suspicious URLs are shown as text. HTML email destinations, visible URL
text, protocol-relative links, and relative links with an explicit HTML base
are analyzed. Duplicate destinations are checked once.

Limits: 8,192 characters per URL; 200,000 characters across email fields;
100 unique HTTP(S) links per email; 2 MiB per web request. Exceeding the link
budget reports incomplete analysis. The development server is for local use.

## Tests and evaluation

```powershell
python -m unittest discover -s tests -v
python -m app.ml.evaluate_accuracy --url --email --output results/accuracy/accuracy-current.json
```

The evaluation command uses the prepared test data and current local artifacts.
It reports complete-application decisions, coverage, and incomplete analyses.
External benchmarks were reused during model development, so their scores
need confirmation on new, representative data.

For a separately labeled email CSV with subject, body, label (0/1), and optional sender:

```powershell
python -m app.ml.evaluate_hybrid --dataset path/to/held-out.csv --label-meaning phishing --positive-verdict suspicious --output report.json
```

Use `--label-meaning suspicious_email` for broad unwanted-mail labels.
The positive-verdict option can count Suspicious + Phishing, or Phishing alone.
Reports contain aggregates, not raw email content. Tests use tiny synthetic
models to check loading, preprocessing, batching, limits, forms, and decisions;
passing tests does not demonstrate detection accuracy. CI tests Python 3.12 on
Linux and Windows.

Historical experiments remain in [docs/model-results.md](docs/model-results.md);
their configurations differ from the current models.

## Remaining limitations

Detection still misses threats and produces false alarms. The tested security
advice example remains Suspicious. Rules are primarily English and recognize
only a small set of explicit negations. There is no sender authentication,
attachment scanning, MIME decoding, page fetching, or domain reputation lookup.
A safe verdict must not be used as permission to disclose credentials.

The training splitter uses a public suffix snapshot; runtime URL rules still
use simpler hostname heuristics. Dataset labels, source bias, drift, and repeated
benchmark use limit the generality of the reported scores.

See [architecture](docs/architecture.md) and [accuracy results](docs/accuracy-evaluation.md).
