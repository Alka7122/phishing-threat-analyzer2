# User Stories

## US01 — Analyze URL

As a user,  

I want to enter a URL,  

so that I can determine whether it may be a phishing URL.

### Acceptance Criteria

- User can submit a URL
- System validates the input
- System analyzes the URL
- User receives a result

---

## US02 — See Classification

As a user,  

I want to see whether a URL is Safe, Suspicious, or Phishing,  

so that I can understand its potential risk.

### Acceptance Criteria

The result must contain one of:

- Safe
- Suspicious
- Phishing

---

## US03 — See Threat Score

As a user,  

I want to receive a threat score,  

so that I can understand the severity of the detected threat.

### Example

Threat Score: 75/100

---

## US04 — Understand the Result

As a user,  

I want to see why something was classified as suspicious,  

so that I can understand the security risks.

### Example Output

Threat score: 70

Reasons:

- URL contains an IP address
- URL is unusually long
- Suspicious keyword detected

---

## US05 — Analyze Email

As a user,  

I want to submit email content,  

so that I can check whether the email contains phishing indicators.

### Acceptance Criteria

- Email text can be submitted
- Links are inspected
- Suspicious phrases are detected
- Social engineering indicators are detected

---

## US06 — Machine-Learning Prediction

As a user,  

I want the system to use machine learning,  

so that phishing can be detected based on patterns learned from previous phishing examples.

### Acceptance Criteria

- The system can load a trained machine-learning model
- Relevant features are sent to the model
- The model returns a prediction
- The prediction is used in the phishing analysis

---

## US07 — Combine AI and Cybersecurity

As a user,  

I want the system to combine machine-learning predictions with cybersecurity rules,  

so that the final threat assessment uses both approaches.

### Acceptance Criteria

- Rule-based analysis is performed
- Machine-learning prediction is performed
- Both results contribute to the final assessment
- The user receives one final classification

---

## US08 — Evaluate the AI Model

As a developer,  

I want to evaluate the machine-learning model,  

so that I can measure how accurately it detects phishing.

### Acceptance Criteria

The system should calculate:

- Accuracy
- Precision
- Recall
- F1-score
