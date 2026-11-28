"""Read email text and HTML link destinations without fetching any content."""

from html.parser import HTMLParser
import re
from urllib.parse import urljoin


HTML_TAG = re.compile(r"</?[a-z][a-z0-9:-]*(?:\s[^<>]*|/?)>", re.I)
URL_PATTERN = re.compile(r"https?://[^\s<>\"']+", re.I)


class _EmailHTMLParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.destinations = []
        self.text_parts = []
        self.base_url = ""
        self.hidden_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self.hidden_depth += 1
        if self.hidden_depth:
            return
        for name, value in attrs:
            if not value:
                continue
            if tag == "base" and name == "href":
                if not self.base_url:
                    self.base_url = value.strip()
            elif name in {"href", "src", "action", "formaction"}:
                self.destinations.append(value.strip())
        self.text_parts.append(" ")

    def handle_endtag(self, tag):
        if tag in {"script", "style"} and self.hidden_depth:
            self.hidden_depth -= 1
        self.text_parts.append(" ")

    def handle_data(self, data):
        if not self.hidden_depth:
            self.text_parts.append(data)


def read_email_content(text):
    """Return visible text and unique HTTP(S) destinations.

    HTML attributes are entity-decoded by HTMLParser. Plain text is left
    unchanged so literal query values are not accidentally decoded as HTML.
    """
    text = str(text or "")
    destinations = []
    if HTML_TAG.search(text):
        parser = _EmailHTMLParser()
        parser.feed(text)
        parser.close()
        visible_text = "".join(parser.text_parts)
        for value in parser.destinations:
            value = value.replace("\t", "").replace("\r", "").replace("\n", "")
            base_url = parser.base_url.replace("\t", "").replace("\r", "").replace("\n", "")
            if base_url.startswith("//"):
                base_url = "https:" + base_url
            if base_url:
                try:
                    value = urljoin(base_url, value)
                except ValueError:
                    pass  # Keep malformed absolute links for validation.
            if value.startswith("//"):
                value = "https:" + value
            if re.match(r"https?://", value, re.I):
                destinations.append(value)
    else:
        visible_text = text

    for match in URL_PATTERN.finditer(visible_text):
        url = match.group().rstrip(".,;:!?")
        for closing, opening in [(")", "("), ("]", "["), ("}", "{")]:
            while url.endswith(closing) and url.count(closing) > url.count(opening):
                url = url[:-1]
        destinations.append(url)
    return visible_text, list(dict.fromkeys(destinations))
