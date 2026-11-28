# Project cleanup — 28 November 2026

The cleanup groups saved results, repairs Markdown rendering, and adds navigation
guides. Existing file and folder names are preserved. No model, dataset,
classification rule, threshold, or application behavior is changed.

## Folder organization

| Original location | New location |
|---|---|
| `accuracy-current.json` | `results/accuracy/accuracy-current.json` |
| `accuracy-verification.json` | `results/accuracy/accuracy-verification.json` |
| `model-build-metadata.json` | `results/accuracy/model-build-metadata.json` |
| `accuracy-email-check.png` | `results/accuracy/accuracy-email-check.png` |
| `accuracy-url-check.png` | `results/accuracy/accuracy-url-check.png` |
| `EXAMPLE-TEST-RESULTS.md` | `results/examples/EXAMPLE-TEST-RESULTS.md` |
| `EXAMPLE-TEST-RESULTS.json` | `results/examples/EXAMPLE-TEST-RESULTS.json` |
| `runtime-test-results.json` | `results/runtime/runtime-test-results.json` |

References in the [README](../README.md), `START-HERE.txt`, and
[accuracy report](accuracy-evaluation.md) point to the grouped results.
The example report links to its JSON companion in the same folder.
Original path strings inside saved JSON records retain their project-root context.
The existing `work/run_project_examples.py` helper outside the delivered folder
also writes its reports to `results/examples/` and links the JSON companion there.

## Navigation and formatting

- Add guides for [documentation](README.md), [saved results](../results/README.md),
  and [machine-learning modules](../app/ml/README.md).
- Repair escaped headings and lists in [user-stories.md](user-stories.md).
- Remove the accidental outer code fence from [model-results.md](model-results.md),
  give it one title and consistent heading levels, and add a contents list.
- Put document titles first in [dataset-notes.md](dataset-notes.md) and
  [review-fixes.md](review-fixes.md), retaining their historical context.
- Tidy spacing in the example report and add sections to `START-HERE.txt`.
  Delivery-time server and pull-request statements are identified as historical.
- Reformat `app/web.py`, `app/analyzers/combined_analyzer.py`,
  `app/analyzers/email_hybrid_analyzer.py`, and `app/ml/predict_email.py`.
  Calls, imports, dictionary order, strings, and expressions remain equivalent.

## Preserved paths

Application modules remain where imports, serialized models, and calculations
based on `__file__` expect them. Flask templates and static files stay in `app/`.
Datasets, model binaries, dependency files, the launcher, tests, and the GitHub
workflow stay at their original locations.
Historical experiment scripts are indexed rather than moved; their original
module commands and data paths remain usable.

## Verification

- The existing Windows Python 3.12 environment passes all 116 tests before and
  after the cleanup.
- All 97 original files and 12 original directories are retained.
- All 56 original Python files have identical abstract syntax trees, confirming
  that the formatting changes preserve their parsed code.
- Model binaries, datasets, JSON evidence, screenshots, the template, stylesheet,
  launcher, dependency files, and CI configuration retain their original hashes.
- All 29 saved URL and email examples reproduce their recorded results using the
  real local models. All 29 web submissions return HTTP 200 and agree with the
  analyzers; the home page and stylesheet also return HTTP 200.
- All 106 local Markdown links and heading anchors resolve across 13 documents.
  Each document has one main title and balanced code fences.
- All 34 ML modules are covered by the module guide, all 87 local import references
  resolve, and all seven JSON records parse.
- All original body text in the five reformatted historical/example documents
  remains present after ignoring Markdown presentation changes.
- Help commands work for the CLI, current accuracy evaluator, supplied-CSV
  evaluator, and dataset preparer without starting downloads or training.

## Scope and limits

This is a local cleanup of the delivered `Phishing-Threat-Analyzer` folder.
The separate development checkout, semester reports, and presentations are outside
this cleanup. The delivered folder has no Git metadata; no commit, push, or
remote pull-request update is made.
Full training, dataset downloads, and the large accuracy benchmarks are not rerun.
Historical measurements are preserved. Linux CI, external links, and remote
pull-request status are not checked again.
