# URL and email example tests

Tested the delivered project folder using its real locally trained models.
Every example was also submitted through the real Flask route using its test client.
No suspicious URL was visited. These are handcrafted functional examples, not an accuracy benchmark.

Examples: 29. Web/analyzer agreement: 29/29.
Thresholds are selected using validation data; see each result in the JSON report. Scores are not guarantees of safety.

## URL results

| ID | URL | Actual verdict | Rule score /100 | ML score | Assessment |
|---|---|---|---:|---:|---|
| U01 | https://example.com | No threat detected | 0 | 41.26% | As expected |
| U02 | https://www.google.com | No threat detected | 0 | 67.91% | As expected |
| U03 | https://www.wikipedia.org | No threat detected | 0 | 0.05% | As expected |
| U04 | https://github.com | No threat detected | 0 | 51.00% | As expected |
| U05 | https://www.microsoft.com | No threat detected | 0 | 8.85% | As expected |
| U06 | https://accounts.google.com/signin | No threat detected | 10 | 35.23% | As expected |
| U07 | https://example.com/docs/Getting-Started?version=1 | No threat detected | 0 | 58.17% | As expected |
| U08 | http://192.0.2.1/login/verify-account?password=x | Phishing | 55 | 98.34% | Risk flagged |
| U09 | https://www.microsoft.com@account-check.example/login/verify | Phishing | 35 | 97.57% | Risk flagged |
| U10 | http://secure-login-bank.example/verify-account?password=update | Phishing | 40 | 98.88% | Risk flagged |
| U11 | https://paypal.com.login-check.example/verify-account | Phishing | 15 | 95.96% | Risk flagged |
| U12 | not a url | Invalid | - | - | Rejected correctly |
| U13 | https://example.com:abc | Invalid | - | - | Rejected correctly |
| U14 | https://[broken | Invalid | - | - | Rejected correctly |

## Email results

| ID | Example | Actual verdict | Rule score /100 | ML score | Assessment |
|---|---|---|---:|---:|---|
| E01 | Meeting invitation | No threat detected | 0 | 0.17% | As expected |
| E02 | Lunch invitation | No threat detected | 0 | 38.94% | As expected |
| E03 | Project follow-up | No threat detected | 0 | 0.04% | As expected |
| E04 | Security advice | Suspicious | 0 | 99.84% | FALSE POSITIVE |
| E05 | Routine invoice | No threat detected | 15 | 9.16% | As expected |
| E06 | Routine password notification | No threat detected | 5 | 4.29% | As expected |
| E07 | Urgent account/payment lure | Phishing | 90 | 99.94% | Risk flagged |
| E08 | Password theft without a URL | Phishing | 75 | 99.55% | Risk flagged |
| E09 | Prize/card-details request | Suspicious | 15 | 99.73% | Risk flagged |
| E10 | Encoded HTML destination | Phishing | 0 | 87.64% | Risk flagged |
| E11 | Malformed embedded link | Suspicious | 0 | 75.36% | Incomplete reported |
| E12 | Phishing link plus malformed link | Phishing | 10 | 40.09% | Phishing retained; incomplete |
| E13 | Missing sender | No threat detected | 0 | 0.17% | Optional sender omission explained |
| E14 | Empty email | Invalid | - | - | Rejected correctly |
| E15 | Sender without content | Invalid | - | - | Rejected correctly |

## Complete email examples

### E01: Meeting invitation

Intended scenario: benign. Actual result: **No threat detected**. Assessment: **As expected**.

~~~text
From: alice@example.com
Subject: Meeting tomorrow

Hi Bob, see you at the meeting tomorrow.
~~~

Explanation:

- Email ML did not exceed its suspicious-class threshold (0.17% < 52%).

### E02: Lunch invitation

Intended scenario: benign. Actual result: **No threat detected**. Assessment: **As expected**.

~~~text
From: friend@example.com
Subject: Lunch

Are you free for lunch at 12? See you at the cafe.
~~~

Explanation:

- Email ML did not exceed its suspicious-class threshold (38.94% < 52%).

### E03: Project follow-up

Intended scenario: benign. Actual result: **No threat detected**. Assessment: **As expected**.

~~~text
From: colleague@example.com
Subject: Project notes

Hi, I attached the notes from today's discussion. Thanks for your help.
~~~

Explanation:

- Email ML did not exceed its suspicious-class threshold (0.04% < 52%).

### E04: Security advice

Intended scenario: benign. Actual result: **Suspicious**. Assessment: **FALSE POSITIVE**.

~~~text
From: it@company.example
Subject: Security guidance

Never share your password or login details. Do not click here. Your account has not been suspended. No payment is required.
~~~

Explanation:

- Email ML suspicious-class score: 99.84% (threshold 52%). This signal does not establish phishing.

### E05: Routine invoice

Intended scenario: benign. Actual result: **No threat detected**. Assessment: **As expected**.

~~~text
From: billing@company.example
Subject: Invoice for last month's services

Attached is the invoice for work completed last month. The agreed payment date is Friday. Contact your usual account manager with questions.
~~~

Explanation:

- Suspicious phrase detected: payment
- Financial request language detected
- Email ML did not exceed its suspicious-class threshold (9.16% < 52%).

### E06: Routine password notification

Intended scenario: benign. Actual result: **No threat detected**. Assessment: **As expected**.

~~~text
From: notifications@company.example
Subject: Password changed

Your password was changed. If this was you, no action is needed. Open your usual account settings if you have questions.
~~~

Explanation:

- Suspicious phrase detected: password
- Email ML did not exceed its suspicious-class threshold (4.29% < 52%).

### E07: Urgent account/payment lure

Intended scenario: phishing_style. Actual result: **Phishing**. Assessment: **Risk flagged**.

~~~text
From: security-alert@account-check.example
Subject: Urgent security alert

Your account is suspended. Verify your account immediately and make payment at http://192.0.2.1/login/verify-account?password=x
~~~

Explanation:

- Suspicious sender term detected: security-alert
- Suspicious phrase detected: urgent
- Suspicious phrase detected: verify your account
- Suspicious phrase detected: password
- Suspicious phrase detected: login
- Suspicious phrase detected: suspended
- Suspicious phrase detected: payment
- Suspicious phrase detected: security alert
- Urgency language detected
- Credential request language detected
- Account threat language detected
- Financial request language detected
- Extracted URL classified as phishing: http://192.0.2.1/login/verify-account?password=x
- Email ML suspicious-class score: 99.94% (threshold 52%). This signal does not establish phishing.

### E08: Password theft without a URL

Intended scenario: phishing_style. Actual result: **Phishing**. Assessment: **Risk flagged**.

~~~text
From: helpdesk@company-support.example
Subject: Urgent account verification

Your account is suspended. Please send your password and login credentials immediately to avoid payment penalties.
~~~

Explanation:

- Suspicious phrase detected: urgent
- Suspicious phrase detected: password
- Suspicious phrase detected: login
- Suspicious phrase detected: suspended
- Suspicious phrase detected: payment
- Urgency language detected
- Credential request language detected
- Account threat language detected
- Financial request language detected
- Email ML suspicious-class score: 99.55% (threshold 52%). This signal does not establish phishing.

### E09: Prize/card-details request

Intended scenario: phishing_style. Actual result: **Suspicious**. Assessment: **Risk flagged**.

~~~text
From: rewards@prize.example
Subject: You won a prize

Congratulations! To claim your reward, reply with your card number and security code today.
~~~

Explanation:

- Credential request language detected
- Email ML suspicious-class score: 99.73% (threshold 52%). This signal does not establish phishing.

### E10: Encoded HTML destination

Intended scenario: phishing_style. Actual result: **Phishing**. Assessment: **Risk flagged**.

~~~text
From: alice@example.com
Subject: Document

<a href="http&#58;//192.0.2.1/login/verify-account?password=x">Open document</a>
~~~

Explanation:

- Extracted URL classified as phishing: http://192.0.2.1/login/verify-account?password=x
- Email ML suspicious-class score: 87.64% (threshold 52%). This signal does not establish phishing.

### E11: Malformed embedded link

Intended scenario: incomplete. Actual result: **Suspicious**. Assessment: **Incomplete reported**.

~~~text
From: alice@example.com
Subject: Document

Read https://[broken
~~~

Explanation:

- Could not analyze URL https://[broken: Invalid IPv6 URL
- Analysis is incomplete; unchecked links cannot be considered safe.
- Email ML suspicious-class score: 75.36% (threshold 52%). This signal does not establish phishing.

### E12: Phishing link plus malformed link

Intended scenario: phishing_incomplete. Actual result: **Phishing**. Assessment: **Phishing retained; incomplete**.

~~~text
From: alice@example.com
Subject: Document

http://192.0.2.1/login/verify-account?password=x https://[broken
~~~

Explanation:

- Suspicious phrase detected: password
- Suspicious phrase detected: login
- Could not analyze URL https://[broken: Invalid IPv6 URL
- Extracted URL classified as phishing: http://192.0.2.1/login/verify-account?password=x
- Analysis is incomplete; unchecked links cannot be considered safe.
- Email ML did not exceed its suspicious-class threshold (40.09% < 52%).

### E13: Missing sender

Intended scenario: missing_sender. Actual result: **No threat detected**. Assessment: **Optional sender omission explained**.

~~~text
From: (missing)
Subject: Meeting tomorrow

Hi Bob, see you at the meeting tomorrow.
~~~

Explanation:

- Sender was not provided; sender-format checks were skipped
- Email ML did not exceed its suspicious-class threshold (0.17% < 52%).

### E14: Empty email

Intended scenario: invalid. Actual result: **Invalid**. Assessment: **Rejected correctly**.

~~~text
From: (missing)
Subject: (empty)

(empty body)
~~~

Explanation:

- Email input is empty

### E15: Sender without content

Intended scenario: invalid. Actual result: **Invalid**. Assessment: **Rejected correctly**.

~~~text
From: alice@example.com
Subject: (empty)

(empty body)
~~~

Explanation:

- Email subject and body cannot both be empty

## Interpretation

False positives identify intentionally ordinary examples that the current pipeline still flags.
For phishing-style examples, Suspicious means risk was flagged, not confirmed phishing.
Incomplete results must be reviewed because some checks did not finish.
All raw inputs, returned explanations, completeness flags, and timings are in [EXAMPLE-TEST-RESULTS.json](EXAMPLE-TEST-RESULTS.json).
