# Review fixes

> Historical record: current models, training commands and measured complete-app results are in [accuracy-evaluation.md](accuracy-evaluation.md) and the [README](../README.md). This document describes an earlier configuration.

The implementation addresses the review's reproducible failures:

| Review finding | Implemented change |
|---|---|
| Encoded HTML links missed | Parse destination attributes, decode entities, preserve plain text, include visible URLs |
| Bad link aborts or misleading Safe result | Isolate per-link failures, retain findings, expose incomplete status |
| Negated safety advice scores as phishing | Exclude narrowly matched local negated occurrences; keep subsequent requests active |
| Repeated model loading | Cache validated artifacts with file-change invalidation; deduplicate destinations |
| Invalid URL syntax accepted | Shared HTTP(S), hostname, port, character, and length validation |
| Incomplete setup instructions | Exact source records, filenames, checksums, preparation order, training commands |
| Broad email-positive labels called phishing | Normalize positives to Suspicious, including legacy bundles; remove weak-rule escalation |
| Only mocked integration coverage | Real saved-model smoke tests and an aggregate full-pipeline evaluator |
| Interface loses input | Preserve escaped form values, show analyzed URL, support multiline/file CLI bodies |
| Preparation duplicated | Shared authoritative deployment and historical-evaluation preparation/pipeline code |

A bounded email link budget and web request limit reduce resource exhaustion.
Exceeding a link budget produces an explicit incomplete result rather than
silently treating remaining links as safe.

The existing URL feature list and the two numeric thresholds remain unchanged.
Current email preparation rejects conflicting/invalid labels and removes empty
records; dataset variants can therefore produce a different training row count.

## Verification

The suite includes concrete regressions and tiny synthetic trained artifacts.
CI runs on Python 3.12 on Linux and Windows. No full datasets or production model
artifacts are needed for these tests.

The production artifacts were not supplied in the repository. No new external
accuracy measurements are claimed. Use the README's independent held-out
evaluation procedure to measure current final verdicts and report coverage.

English negation handling is deliberately narrow. It fixes explicit local safety
advice without treating a safety phrase as a blanket exemption for a message.
It is not a replacement for evaluating rules against representative legitimate
and malicious emails.
