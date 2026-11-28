"""Validate a URL consistently before rules or feature extraction."""

import ipaddress
import re
from urllib.parse import urlparse

from app.limits import MAX_URL_LENGTH


def parse_http_url(url):
    url = str(url or "").strip()
    if not url:
        raise ValueError("Invalid URL")
    if len(url) > MAX_URL_LENGTH:
        raise ValueError(f"URL exceeds the {MAX_URL_LENGTH}-character limit.")
    if re.search(r"[\s\x00-\x1f\x7f\\]", url):
        raise ValueError("URL contains whitespace or invalid control characters.")
    if url.startswith("//"):
        url = "https:" + url
    elif "://" not in url:
        url = "https://" + url
    try:
        parsed = urlparse(url)
        if parsed.scheme.lower() not in {"http", "https"}:
            raise ValueError("Only HTTP and HTTPS URLs are supported.")
        hostname = parsed.hostname
        if not hostname:
            raise ValueError("Invalid URL")
        port = parsed.port
        if port == 0 or parsed.netloc.endswith(":"):
            raise ValueError("Invalid URL port.")
        try:
            ipaddress.ip_address(hostname)
        except ValueError:
            hostname_ascii = hostname.rstrip(".").encode("idna").decode("ascii")
            labels = hostname_ascii.split(".")
            if len(hostname_ascii) > 253 or any(
                not re.fullmatch(r"[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?", label)
                for label in labels
            ):
                raise ValueError("Invalid URL hostname.")
    except (ValueError, UnicodeError) as error:
        raise ValueError(str(error) or "Invalid URL") from error
    return url, parsed
