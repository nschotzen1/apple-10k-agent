import codecs
from pathlib import Path

from ingestion.parsing.decoding import decode_filing

FILING_PATH = Path(__file__).parent.parent / "data" / "apple_10k_2026.htm"
UNICODE_REPLACEMENT_CHARACTER = "�"


def test_real_filing_is_detected_as_its_declared_ascii():
    # EDGAR's original declares encoding='ASCII' and writes characters like
    # "’" as HTML entities; a browser "Save as" re-encodes it as windows-1252.
    decoded = decode_filing(FILING_PATH.read_bytes())

    assert decoded.encoding == "ascii"


def test_windows_1252_filing_keeps_curly_apostrophe():
    # 0x92 is "’" in windows-1252 and invalid in UTF-8.
    html = b'<html><head><meta charset="windows-1252"></head><body>Company\x92s risks</body></html>'

    decoded = decode_filing(html)

    assert decoded.encoding == "windows-1252"
    assert "Company’s risks" in decoded.text


def test_real_filing_decodes_without_replacement_characters():
    decoded = decode_filing(FILING_PATH.read_bytes())

    assert UNICODE_REPLACEMENT_CHARACTER not in decoded.text
    assert "Apple Inc." in decoded.text


def test_utf8_filing_keeps_non_ascii_characters():
    html = '<html><head><meta charset="utf-8"></head><body>Company’s risks</body></html>'

    decoded = decode_filing(html.encode("utf-8"))

    assert decoded.encoding == "utf-8"
    assert "Company’s risks" in decoded.text


def test_real_filing_has_no_undecodable_characters():
    decoded = decode_filing(FILING_PATH.read_bytes())

    assert decoded.has_undecodable_characters is False


def test_undecodable_bytes_are_flagged_and_warned_about(caplog):
    # 0xFF is never valid in UTF-8, and the file declares UTF-8.
    html_with_bad_byte = b'<html><head><meta charset="utf-8"></head><body>Revenue \xff rose</body></html>'

    decoded = decode_filing(html_with_bad_byte)

    assert decoded.has_undecodable_characters is True
    assert "could not be decoded" in caplog.text


def test_one_bad_byte_does_not_garble_the_rest_of_a_utf8_filing():
    html = '<html><head><meta charset="utf-8"></head><body>Company’s revenue — up</body></html>'
    html_with_bad_byte = html.encode("utf-8").replace(b"revenue", b"revenue \xff")

    decoded = decode_filing(html_with_bad_byte)

    assert decoded.encoding == "utf-8"
    assert "Company’s revenue � — up" in decoded.text


def test_unknown_declared_charset_falls_back_to_detection():
    html = b'<html><head><meta charset="not-a-real-charset"></head><body>Total net sales</body></html>'

    decoded = decode_filing(html)

    assert "Total net sales" in decoded.text
    assert decoded.has_undecodable_characters is False


def test_byte_order_mark_wins_over_a_wrong_declared_charset():
    html = '<html><head><meta charset="windows-1252"></head><body>Company’s risks</body></html>'
    utf8_byte_order_mark = codecs.BOM_UTF8

    decoded = decode_filing(utf8_byte_order_mark + html.encode("utf-8"))

    assert "Company’s risks" in decoded.text
    assert decoded.has_undecodable_characters is False
