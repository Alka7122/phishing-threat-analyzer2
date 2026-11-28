# Project Tasks

## Phase 1 - Setup

- [x] Create Git repository
- [x] Create project structure
- [x] Write README
- [x] Write user stories
- [x] Create architecture diagram

## Phase 2 - URL Cybersecurity Analyzer

- [x] Accept URL input
- [x] Validate URL
- [x] Detect IP address in URL
- [x] Check URL length
- [x] Count subdomains
- [x] Detect suspicious keywords
- [x] Detect special characters
- [x] Create threat score
- [x] Return explanation

## Phase 3 - AI

- [x] Find phishing URL dataset
- [x] Explore dataset with Pandas
- [x] Clean dataset
- [x] Extract features
- [x] Split train/test data
- [x] Train first model
- [x] Calculate accuracy
- [x] Calculate precision
- [x] Calculate recall
- [x] Calculate F1-score

## Phase 3.5 - Model Evaluation and Bias Investigation

- [x] Train Logistic Regression baseline
- [x] Train Random Forest
- [x] Compare Logistic Regression and Random Forest
- [x] Inspect feature importance
- [x] Investigate HTTPS dataset bias
- [x] Perform HTTPS feature ablation
- [x] Perform initial model selection
- [x] Sanity-test model on external benign examples
- [x] Discover www-prefix dataset bias
- [x] Normalize scheme and www for ML features
- [x] Rebuild feature dataset
- [x] Re-evaluate normalized features
- [x] Improve bias-reduced URL feature set
- [x] Evaluate ML decision thresholds
- [x] Select candidate threshold using validation data
- [x] Sanity-test improved candidate model
- [x] Select final URL ML model

## Phase 4 - Integration

- [x] Prototype model saving
- [x] Prototype model loading
- [x] Prototype URL prediction
- [x] Connect ML predictor to URL analyzer
- [x] Train and save final selected model
- [x] Combine ML prediction with cybersecurity score
- [x] Create final classification
- [x] Return combined explanation

## Phase 5 - Email Analysis

### Rule-Based Email Analysis

- [x] Accept email input
- [x] Analyze sender
- [x] Extract URLs
- [x] Detect suspicious language
- [x] Detect social engineering indicators
- [x] Analyze extracted URLs with URL analyzer
- [x] Combine email and URL analysis
- [x] Integrate email analysis into CLI

### Email Machine Learning

- [x] Select email datasets
- [x] Explore CEAS-08 dataset
- [x] Clean CEAS-08 dataset
- [x] Build subject + body text features
- [x] Train TF-IDF + Logistic Regression baseline
- [x] Evaluate internal CEAS holdout
- [x] Inspect learned text features
- [x] Perform manual sanity tests
- [x] Investigate email dataset bias
- [x] Evaluate CEAS model on external Nazario corpus
- [x] Remove cross-dataset duplicate overlap
- [x] Add SpamAssassin as second training source
- [x] Evaluate multi-source training
- [x] Test Ling as additional training source
- [x] Reject Ling after development performance decreased
- [x] Use Nazario as development dataset
- [x] Evaluate email decision thresholds
- [x] Select email threshold 0.11
- [x] Freeze final email ML candidate
- [x] Prepare untouched TREC-06 final test set
- [x] Remove invalid labels, duplicates, and development overlap
- [x] Verify zero training/test overlap
- [x] Run final untouched TREC-06 evaluation
- [x] Document final email ML results
- [x] Train and save deployment email ML model
- [x] Create email ML prediction module
- [x] Test saved email model loading and prediction
- [x] Integrate email ML with rule-based email analysis
- [x] Integrate email ML with email URL analysis
- [x] Show email ML score and explanation in CLI

## Phase 6 - Frontend

- [x] Build input page
- [x] Add URL analysis form
- [x] Add email analysis form
- [x] Show threat score
- [x] Show classification
- [x] Show ML score
- [x] Show explanations
- [x] Show extracted URL results for emails