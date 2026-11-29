"""Turn a filing's raw bytes into text, detecting the encoding instead of assuming it."""

import codecs
import logging
from dataclasses import dataclass

from bs4 import UnicodeDammit

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DecodedFiling:
    text: str
    encoding: str
    # True when some bytes were replaced with "�". We keep going rather
    # than fail: a few garbled characters still leave most of a 10-K usable.
    has_undecodable_characters: bool


def decode_filing(raw_bytes: bytes) -> DecodedFiling:
    # UnicodeDammit checks a byte-order mark, then the charset the file
    # declares, then guesses; SEC filings come as ASCII, UTF-8 or
    # windows-1252, so the encoding cannot be assumed.
    detection = UnicodeDammit(raw_bytes, is_html=True)
    declared_encoding = _known_encoding_name(detection.declared_html_encoding)

    if declared_encoding and declared_encoding != _known_encoding_name(detection.original_encoding):
        # UnicodeDammit abandons the declared charset if even one byte is
        # invalid in it, and falls back to windows-1252, which silently
        # garbles every non-ASCII character ("’" becomes "â€™"). Trusting the
        # declaration and replacing only the bad bytes loses far less.
        # A byte-order mark never reaches here: with one, UnicodeDammit does
        # not read the declaration, so declared_encoding is None.
        return _decode_with_replacement(raw_bytes, declared_encoding)

    if detection.contains_replacement_characters:
        _warn_undecodable(detection.original_encoding)
    return DecodedFiling(
        text=detection.unicode_markup,
        encoding=detection.original_encoding,
        has_undecodable_characters=detection.contains_replacement_characters,
    )


def _known_encoding_name(encoding: str | None) -> str | None:
    """Python's canonical name for an encoding, or None if it is missing or unknown."""
    if encoding is None:
        return None
    try:
        return codecs.lookup(encoding).name
    except LookupError:
        return None


def _decode_with_replacement(raw_bytes: bytes, encoding: str) -> DecodedFiling:
    _warn_undecodable(encoding)
    return DecodedFiling(
        text=raw_bytes.decode(encoding, errors="replace"),
        encoding=encoding,
        has_undecodable_characters=True,
    )


def _warn_undecodable(encoding: str) -> None:
    logger.warning(
        "Some characters in the filing could not be decoded as %s "
        "and were replaced with '�'.",
        encoding,
    )
