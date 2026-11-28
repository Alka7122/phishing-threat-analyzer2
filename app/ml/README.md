# Machine-learning module guide

The web and CLI interfaces call `app.analyzers`, which combine security rules
with the predictors below. The [architecture](../../docs/architecture.md)
explains the decision policy. Run commands from the project root as
`python -m app.ml.<module>`; the [project README](../../README.md) contains setup,
dataset preparation, and evaluation instructions.

## Prediction and shared pipelines

| Module | Role |
|---|---|
| [predict.py](predict.py) | Validate and load the URL bundle; predict one URL or a batch |
| [predict_email.py](predict_email.py) | Validate and load the email bundle; predict subject/body pairs |
| [model_cache.py](model_cache.py) | Cache trusted, validated artifacts and detect file changes |
| [feature_extractor.py](feature_extractor.py) | Extract structural URL features shared by training and prediction |
| [url_pipeline.py](url_pipeline.py) | Normalize URL text, build its text pipeline, and combine ensemble inputs |
| [email_pipeline.py](email_pipeline.py) | Normalize email text and build current and historical email pipelines |

## Current data preparation and training

| Module | Role |
|---|---|
| [prepare_accuracy_data.py](prepare_accuracy_data.py) | Download pinned public sources and record provenance |
| [clean_dataset.py](clean_dataset.py) | Clean the original URL dataset |
| [clean_email_dataset.py](clean_email_dataset.py) | Clean the CEAS email dataset |
| [training_data.py](training_data.py) | Prepare, deduplicate, and split current training datasets |
| [training_metrics.py](training_metrics.py) | Calculate binary metrics and select validation thresholds |
| [train_final_model.py](train_final_model.py) | Train and save the current URL ensemble |
| [train_email_final_model.py](train_email_final_model.py) | Train, calibrate, and save the current email model |

The saved artifacts remain at `models/url_classifier.pkl` and
`models/email_logistic_regression.pkl`. Data paths remain under `data/`.
Module locations are preserved because imports, project-root calculations,
documented commands, and serialized models can depend on them.

## Current application evaluation

| Module | Role |
|---|---|
| [evaluate_accuracy.py](evaluate_accuracy.py) | Evaluate current application decisions on the prepared URL and email test corpora |
| [evaluate_hybrid.py](evaluate_hybrid.py) | Evaluate complete email decisions on a supplied labeled CSV |

See [saved results](../../results/README.md) for existing measurements.

## Exploration and historical experiments

These scripts are retained at their original paths. They document earlier
experiments and may use configurations different from the current artifacts.
Read [the historical model results](../../docs/model-results.md) for context.
Some scripts train models or write data; inspect their inputs and outputs
before running them.

| Modules | Purpose |
|---|---|
| [explore_dataset.py](explore_dataset.py) | Inspect the original URL dataset |
| [explore_email_dataset.py](explore_email_dataset.py), [explore_spamassassin_dataset.py](explore_spamassassin_dataset.py), [explore_nazario_dataset.py](explore_nazario_dataset.py), [explore_ling_dataset.py](explore_ling_dataset.py) | Inspect individual email corpora |
| [check_email_dataset_overlap.py](check_email_dataset_overlap.py), [check_multi_email_overlap.py](check_multi_email_overlap.py), [check_ling_overlap.py](check_ling_overlap.py) | Inspect overlap between email sources |
| [check_trec_final_dataset.py](check_trec_final_dataset.py) | Inspect the historical TREC evaluation dataset |
| [build_features.py](build_features.py) | Create the earlier structural URL feature table |
| [train_model.py](train_model.py), [compare_models.py](compare_models.py), [evaluate_thresholds.py](evaluate_thresholds.py) | Train and compare earlier URL candidates and thresholds |
| [train_email_baseline.py](train_email_baseline.py) | Train the initial email baseline |
| [evaluate_email_external.py](evaluate_email_external.py), [evaluate_email_multisource.py](evaluate_email_multisource.py), [evaluate_email_three_source.py](evaluate_email_three_source.py) | Compare email candidates across datasets and training sources |
| [evaluate_email_thresholds.py](evaluate_email_thresholds.py) | Investigate historical email decision thresholds |
| [evaluate_email_final_trec.py](evaluate_email_final_trec.py) | Run the earlier frozen TREC experiment |
