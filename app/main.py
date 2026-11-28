import argparse
from pathlib import Path

from app.analyzers.combined_analyzer import analyze_combined_url
from app.analyzers.email_hybrid_analyzer import analyze_hybrid_email
from app.limits import MAX_EMAIL_CHARACTERS


def display_text(value):
    """Render terminal control characters visibly in untrusted email data."""
    return "".join(
        character if character in "\n\t" or (ord(character) >= 32 and ord(character) != 127)
        else repr(character)[1:-1]
        for character in str(value)
    )


def verdict_label(value):
    return "No threat detected" if value == "Safe" else value


def percent(value):
    return "Unavailable" if value is None else f"{value * 100:.2f}%"


def print_url_result(result):
    print("\nURL:", display_text(result["url"]))
    print("Final classification:", verdict_label(result["classification"]))
    if not result.get("analysis_complete", True):
        print("Analysis incomplete: some checks could not run.")
    print("Rule classification:", verdict_label(result["rule_classification"]))
    print("Threat score:", result["rule_score"])
    print("ML classification:", result["ml_classification"])
    print("ML phishing score:", percent(result["ml_phishing_score"]))
    print("Decision threshold:", percent(result["ml_threshold"]))
    for explanation in result["explanations"]:
        print("-", display_text(explanation))


def analyze_url_flow():
    url = input("Enter a URL: ").strip()
    if not url:
        print("Error: You must enter a URL.")
        return
    result = analyze_combined_url(url)
    if not result["valid"]:
        print("Error:", display_text(result["error"]))
        return
    print_url_result(result)


def print_email_result(result):
    print("\nFinal Email Analysis")
    print("Sender:", display_text(result["sender"] or "Missing"))
    print("Subject:", display_text(result["subject"] or "Missing"))
    print("Final classification:", verdict_label(result["classification"]))
    if not result.get("analysis_complete", True):
        print("Analysis incomplete: some checks could not run.")
    print("Email rule classification:", verdict_label(result["email_classification"]))
    print("Threat score:", result["email_score"])
    print("Email ML classification:", result["email_ml_classification"])
    print("ML suspicious-class score:", percent(result["email_ml_score"]))
    print("Decision threshold:", percent(result["email_ml_threshold"]))
    for url_result in result["url_results"]:
        if url_result.get("valid"):
            print_url_result(url_result)
        else:
            print("Unable to analyze URL:", display_text(url_result.get("url", "Unknown")))
            print("Reason:", display_text(url_result.get("error", "Invalid URL")))
    for explanation in result["explanations"]:
        print("-", display_text(explanation))


def read_email_body():
    print("Paste the body; finish with a line containing only '.' (or EOF).")
    lines = []
    size = 0
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line == ".":
            break
        size += len(line) + bool(lines)
        if size > MAX_EMAIL_CHARACTERS:
            raise ValueError(f"Email exceeds the {MAX_EMAIL_CHARACTERS}-character limit.")
        lines.append(line)
    return "\n".join(lines)


def analyze_email_flow(body_file=None):
    sender = input("Sender: ").strip()
    subject = input("Subject: ").strip()
    try:
        if body_file is None:
            body = read_email_body()
        else:
            with Path(body_file).open(encoding="utf-8") as source:
                body = source.read(MAX_EMAIL_CHARACTERS + 1)
        result = analyze_hybrid_email(sender, subject, body)
    except (OSError, ValueError) as error:
        print("Error:", display_text(error))
        return
    if not result["valid"]:
        print("Error:", display_text(result["error"]))
        return
    print_email_result(result)


def main():
    parser = argparse.ArgumentParser(description="Analyze URLs or email content locally.")
    parser.add_argument("--body-file", type=Path, help="Read a UTF-8 email body from a file.")
    args = parser.parse_args()
    print("Phishing Threat Analyzer")
    print("Automated indicators are not a guarantee of safety.")
    if args.body_file is not None:
        analyze_email_flow(args.body_file)
        return
    choice = input("Choose 1 for URL or 2 for email: ").strip()
    if choice == "1":
        analyze_url_flow()
    elif choice == "2":
        analyze_email_flow()
    else:
        print("Error: Please choose 1 or 2.")


if __name__ == "__main__":
    main()
