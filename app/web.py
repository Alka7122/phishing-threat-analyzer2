from flask import Flask, render_template, request

from app.analyzers.combined_analyzer import analyze_combined_url
from app.analyzers.email_hybrid_analyzer import analyze_hybrid_email
from app.limits import MAX_EMAIL_CHARACTERS, MAX_REQUEST_BYTES, MAX_URL_LENGTH


app = Flask(__name__)
app.config.update(
    MAX_CONTENT_LENGTH=MAX_REQUEST_BYTES,
    MAX_FORM_MEMORY_SIZE=MAX_REQUEST_BYTES,
    MAX_FORM_PARTS=10,
)


@app.template_filter("verdict_label")
def verdict_label(value):
    return "No threat detected" if value == "Safe" else value


def render_index(**context):
    return render_template(
        "index.html",
        form=context.pop("form", {}),
        max_url_length=MAX_URL_LENGTH,
        max_email_characters=MAX_EMAIL_CHARACTERS,
        **context,
    )


@app.route("/", methods=["GET", "POST"])
def index():
    url_result = email_result = error = None
    form = {}
    if request.method == "POST":
        form = {
            name: request.form.get(name, "")
            for name in ("analysis_type", "url", "sender", "subject", "body")
        }
        try:
            if form["analysis_type"] == "url":
                if not form["url"].strip():
                    error = "Please enter a URL."
                else:
                    result = analyze_combined_url(form["url"].strip())
                    if result["valid"]:
                        url_result = result
                    else:
                        error = result["error"]
            elif form["analysis_type"] == "email":
                result = analyze_hybrid_email(
                    form["sender"].strip(),
                    form["subject"].strip(),
                    form["body"].strip(),
                )
                if result["valid"]:
                    email_result = result
                else:
                    error = result["error"]
            else:
                error = "Unknown analysis type."
        except (OSError, ValueError) as exception:
            error = str(exception)
    return render_index(
        form=form,
        url_result=url_result,
        email_result=email_result,
        error=error,
    )


@app.errorhandler(413)
def request_too_large(error):
    return render_index(error="Request too large. Maximum request size is 2 MiB."), 413


@app.after_request
def response_headers(response):
    if request.endpoint == "index":
        response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'"
    )
    return response


def main():
    app.run(host="127.0.0.1", port=5000, debug=False)


if __name__ == "__main__":
    main()
