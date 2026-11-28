from urllib.parse import urlparse

from app.analyzers.url_analyzer import (
    SUSPICIOUS_KEYWORDS,
    count_subdomains,
    has_ip_address,
)


# Features used by the bias-reduced ML candidate.
#
# "uses_https" and "slash_count" are intentionally
# excluded because earlier experiments showed strong
# dataset-specific relationships involving them.
MODEL_FEATURES = [
    "url_length",
    "hostname_length",
    "path_length",
    "query_length",
    "dot_count",
    "hyphen_count",
    "digit_count",
    "letter_count",
    "letter_ratio",
    "digit_ratio",
    "special_char_count",
    "special_char_ratio",
    "equals_count",
    "ampersand_count",
    "percent_count",
    "path_depth",
    "tld_length",
    "has_ip_address",
    "subdomain_count",
    "has_at_symbol",
    "suspicious_keyword_count",
]


def normalize_url(url):
    """
    Add a temporary HTTPS scheme when the URL does not
    already contain a scheme.

    This is only used so urllib can parse the URL.

    It does not mean that the original URL actually
    used HTTPS.
    """

    if "://" not in url:
        return "https://" + url

    return url


def normalize_hostname(hostname):
    """
    Normalize the hostname used for ML features.

    A leading www. is removed so URLs such as:

    example.com
    https://example.com
    https://www.example.com

    produce the same hostname representation.
    """

    hostname = hostname.lower()

    if hostname.startswith("www."):
        hostname = hostname[4:]

    return hostname


def create_normalized_text(
    hostname,
    path,
    query,
):
    """
    Create the normalized URL representation used
    for structural machine-learning features.

    The scheme and leading www. prefix are excluded.
    """

    normalized_text = (
        hostname
        + path
    )

    if query:
        normalized_text += (
            "?"
            + query
        )

    return normalized_text


def calculate_ratio(
    count,
    total,
):
    """
    Safely calculate a character ratio.

    Returns 0.0 when the input text is empty.
    """

    if total == 0:
        return 0.0

    return count / total


def calculate_path_depth(path):
    """
    Count non-empty sections in the URL path.

    Examples:

    /                 -> 0
    /login            -> 1
    /login/verify     -> 2
    /a/b/c            -> 3
    """

    parts = [
        part
        for part in path.split("/")
        if part
    ]

    return len(parts)


def calculate_tld_length(hostname):
    """
    Return the length of the final hostname component.

    Examples:

    example.com -> 3
    example.org -> 3

    IP addresses and hostnames without a dot return 0.

    This is a simplified TLD feature and does not
    understand public suffixes such as co.uk.
    """

    if not hostname:
        return 0

    if has_ip_address(hostname):
        return 0

    if "." not in hostname:
        return 0

    tld = hostname.rsplit(
        ".",
        1
    )[-1]

    return len(tld)


def extract_features(url):
    """
    Extract all available features from a URL.

    Structural ML features are calculated from a
    normalized representation.

    The normalization removes:

    - the URL scheme
    - a leading www. prefix

    This reduces the influence of formatting patterns
    that were found to be strongly associated with
    labels in the dataset.

    Raw features such as uses_https and slash_count
    are still kept for experiments, but are not used
    by MODEL_FEATURES.
    """

    # --------------------------------
    # Prepare URL
    # --------------------------------

    original_url = str(
        url
    ).strip()

    parse_url = normalize_url(
        original_url
    )

    parsed_url = urlparse(
        parse_url
    )

    hostname = (
        parsed_url.hostname
        or ""
    )

    normalized_hostname = (
        normalize_hostname(
            hostname
        )
    )

    path = (
        parsed_url.path
        or ""
    )

    query = (
        parsed_url.query
        or ""
    )

    # --------------------------------
    # Create normalized representation
    # --------------------------------

    normalized_text = (
        create_normalized_text(
            normalized_hostname,
            path,
            query,
        )
    )

    normalized_lower = (
        normalized_text.lower()
    )

    text_length = len(
        normalized_text
    )

    # --------------------------------
    # Character statistics
    # --------------------------------

    letter_count = sum(
        character.isalpha()
        for character in normalized_text
    )

    digit_count = sum(
        character.isdigit()
        for character in normalized_text
    )

    special_char_count = sum(
        not character.isalnum()
        for character in normalized_text
    )

    letter_ratio = calculate_ratio(
        letter_count,
        text_length,
    )

    digit_ratio = calculate_ratio(
        digit_count,
        text_length,
    )

    special_char_ratio = calculate_ratio(
        special_char_count,
        text_length,
    )

    # --------------------------------
    # Suspicious keywords
    # --------------------------------

    suspicious_keyword_count = sum(
        1
        for keyword in SUSPICIOUS_KEYWORDS
        if keyword in normalized_lower
    )

    # --------------------------------
    # Feature dictionary
    # --------------------------------

    features = {
        # Normalized structural length.
        "url_length": text_length,

        "hostname_length": len(
            normalized_hostname
        ),

        "path_length": len(
            path
        ),

        "query_length": len(
            query
        ),

        "dot_count": normalized_text.count(
            "."
        ),

        "hyphen_count": normalized_text.count(
            "-"
        ),

        "digit_count": digit_count,

        "letter_count": letter_count,

        "letter_ratio": letter_ratio,

        "digit_ratio": digit_ratio,

        "special_char_count":
            special_char_count,

        "special_char_ratio":
            special_char_ratio,

        "equals_count": normalized_text.count(
            "="
        ),

        "ampersand_count":
            normalized_text.count(
                "&"
            ),

        "percent_count": normalized_text.count(
            "%"
        ),

        "path_depth": calculate_path_depth(
            path
        ),

        "tld_length": calculate_tld_length(
            normalized_hostname
        ),

        "has_ip_address": int(
            has_ip_address(
                normalized_hostname
            )
        ),

        "subdomain_count": count_subdomains(
            normalized_hostname
        ),

        "has_at_symbol": int(
            "@" in parsed_url.netloc
        ),

        "suspicious_keyword_count":
            suspicious_keyword_count,

        # --------------------------------
        # Experimental / diagnostic features
        # --------------------------------
        #
        # These remain in the generated feature
        # dataset so we can compare models, but they
        # are deliberately excluded from MODEL_FEATURES.

        "slash_count": original_url.count(
            "/"
        ),

        "uses_https": int(
            original_url.lower().startswith(
                "https://"
            )
        ),
    }

    return features


def extract_model_features(url):
    """
    Extract exactly the features expected by the
    bias-reduced ML candidate.

    MODEL_FEATURES controls both which features are
    included and their order.
    """

    all_features = extract_features(
        url
    )

    return {
        feature_name: all_features[
            feature_name
        ]
        for feature_name in MODEL_FEATURES
    }


if __name__ == "__main__":
    test_urls = [
        "example.com",
        "https://example.com",
        "https://www.example.com",
        (
            "https://example.com/"
            "login/verify-account"
            "?user=test&id=123"
        ),
        (
            "http://192.0.2.1/"
            "login/verify-account"
        ),
    ]

    for test_url in test_urls:
        print("\nURL:")
        print(test_url)

        print("\nAll features:")
        print(
            extract_features(
                test_url
            )
        )

        print("\nModel features:")
        print(
            extract_model_features(
                test_url
            )
        )

        print(
            "\n"
            + "-" * 50
        )