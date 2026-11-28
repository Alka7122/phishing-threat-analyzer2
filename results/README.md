# Saved results

These folders contain existing reports and screenshots grouped by purpose.
Their original filenames and recorded measurements are preserved.
They are saved evidence from earlier work, not a statement that the server is
currently running or that remote pull-request status has been checked again.

## Accuracy update

Read [the accuracy report](../docs/accuracy-evaluation.md) for methods and
limitations before interpreting these measurements.

| File | Contents |
|---|---|
| [accuracy/accuracy-current.json](accuracy/accuracy-current.json) | Updated complete-application URL and email evaluation aggregates |
| [accuracy/accuracy-verification.json](accuracy/accuracy-verification.json) | Recorded source commit, test counts, example agreement, and CI results |
| [accuracy/model-build-metadata.json](accuracy/model-build-metadata.json) | Training metadata, validation measurements, and model file hashes |
| [accuracy/accuracy-url-check.png](accuracy/accuracy-url-check.png) | Saved browser check for a URL example |
| [accuracy/accuracy-email-check.png](accuracy/accuracy-email-check.png) | Saved browser check for an email example |

The accompanying [accuracy-evaluation.json](../docs/accuracy-evaluation.json)
stays beside its narrative report in `docs/`.
Paths stored inside the original JSON records retain their project-root context.

## URL and email examples

| File | Contents |
|---|---|
| [examples/EXAMPLE-TEST-RESULTS.md](examples/EXAMPLE-TEST-RESULTS.md) | Readable results and explanations for all 29 handcrafted examples |
| [examples/EXAMPLE-TEST-RESULTS.json](examples/EXAMPLE-TEST-RESULTS.json) | Original inputs, returned results, timings, and web-route agreement |

These examples check behavior; they are not an independent accuracy benchmark.

## Earlier runtime checks

[runtime/runtime-test-results.json](runtime/runtime-test-results.json) records
the earlier merged version, before the accuracy update. Its test counts and
training row counts belong to that version.

## Save a new evaluation

From the project root, with prepared datasets and trusted models available:

```powershell
python -m app.ml.evaluate_accuracy --url --email --output results/accuracy/accuracy-current.json
```

That command replaces the selected report with new measurements. To preserve
the saved evidence, choose a different output filename when running experiments.
