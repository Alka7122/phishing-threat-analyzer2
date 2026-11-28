# Dataset Exploration

> Historical record: current models, training commands and measured complete-app results are in [accuracy-evaluation.md](accuracy-evaluation.md) and the [README](../README.md). This document describes an earlier configuration.

## Dataset

PhiUSIIL Phishing URL Dataset

## Size

Rows: 235795  
Columns: 56

## Labels

0 = phishing  
1 = legitimate

## Class Distribution

Phishing: 100945 (42.81%)  
Legitimate: 134850 (57.19%)

## Missing Values

URL: 0  
label: 0

## Duplicate URLs

Number of duplicate URLs: 425

## Observations

- The dataset contains 235,795 URL examples and 56 columns.
- There are more legitimate URLs than phishing URLs.
- Legitimate URLs make up approximately 57.19% of the dataset.
- Phishing URLs make up approximately 42.81% of the dataset.
- There are no missing values in the URL or label columns.
- There are 425 duplicate URLs.
- Duplicate URLs should be removed before the train/test split to reduce the risk of data leakage.
- The original dataset contains many pre-calculated URL and webpage features, but the first model in this project will use features extracted directly from the raw URL.

## Data Cleaning

The dataset is reduced to the URL and label columns.

Cleaning includes:

- Removing missing URLs and labels
- Removing empty URLs
- Removing unexpected labels
- Removing conflicting URL labels
- Removing duplicate URLs

This is performed before the train/test split
to reduce the risk of data leakage.

## Feature Engineering

The first ML model uses numerical features
extracted directly from the URL:

- URL length
- Hostname length
- Path length
- Query length
- Number of dots
- Number of hyphens
- Number of digits
- Number of slashes
- IP address usage
- HTTPS usage
- Subdomain count
- @ symbol
- Suspicious keyword count

The rule-based threat score is not included
as an ML feature so the cybersecurity and
machine-learning components remain separate.

## Known Limitations

The first subdomain feature uses a simplified
dot-counting method and does not account for
multi-part public suffixes such as co.uk.
