"""Every number in the README, the image captions and the key-numbers image comes from results/results.json."""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from build_results import PLACEHOLDER, render, templates  # noqa: E402

RESULTS = ROOT / "results" / "results.json"
TEMPLATE = ROOT / "docs" / "templates" / "README.md"

# Numbers allowed in the template outside placeholders: identifiers and dates, not results.
ALLOWED = re.compile(r"""
    DS1110-2221DF004 | D3C1216-100126A02[12] | A02[12] | KH-4B | KH-9 | z[12] | zt[123] | T30R[UT]V | L2A | WorldDEM-30 | 2010-2014 | 2014-2018
    | \bF1\b | 95th | Declass\ [123] | [Ss]teps?\ [1-9](–[1-9])? | \b(1970|1980|1984|2026)\b | 3\.1[12] | CC\ BY\ 4\.0 | GLO-30 | S2 | Sentinel-2 | 4-fold | 95%
    | [Ff]old\ [0-3] | \b1\ m\b | 10\ m | \b5\ m\b | 1\.8\ m | \.\[dl\] | \b[1-9]\.\ (?=[A-Z]) | _c\b | _f | _b | _a021_c(_local)?
""", re.X)


def _results():
    if not RESULTS.exists():
        pytest.skip("results/results.json not built")
    return json.loads(RESULTS.read_text(encoding="utf-8"))


def test_readme_is_the_rendered_template():
    res = _results()
    assert (ROOT / "README.md").read_text(encoding="utf-8") == render(TEMPLATE.read_text(encoding="utf-8"), res)


def test_template_has_no_typed_numbers():
    text = TEMPLATE.read_text(encoding="utf-8")
    text = re.sub(r"```.*?```", "", text, flags=re.S)            # commands and paths
    text = re.sub(r"`[^`]*`", "", text)                           # inline code: paths, file names, attributes
    text = re.sub(r"\([^)]*\.(png|md|csv|json|yaml)\)", "", text)  # links
    text = PLACEHOLDER.sub("", text)
    text = ALLOWED.sub("", text)
    left = re.findall(r"\d[\d.,]*", text)
    assert not left, f"numbers typed in the README template: {left}"


def test_every_placeholder_resolves():
    res = _results()
    for m in PLACEHOLDER.finditer(TEMPLATE.read_text(encoding="utf-8")):
        render(m.group(0), res)


def test_key_numbers_image_rows_are_templates():
    import make_readme_images as M

    for k, v in M.KEY_ROWS:
        for t in (k, v):
            rest = PLACEHOLDER.sub("", t)
            rest = re.sub(r"\bF1\b|\b5 m\b|\b10 m\b|\b(1970|1980|2026)\b|Sentinel-2|HEXAGON|CORONA|95%", "", rest)
            assert not re.search(r"\d", rest), f"typed number in key-numbers row: {t!r}"


def test_render_formats():
    res = {"a": {"b": 0.9954, "n": 1073, "l": [0.091, 0.58]}}
    assert render("{{a.b:.1%}} of {{a.n:,}} ({{a.l.0:.2f}}-{{a.l.1:.2f}})", res) == "99.5% of 1,073 (0.09-0.58)"


def test_every_template_target_is_rendered():
    res = _results()
    for src, dst in templates().items():
        assert dst.read_text(encoding="utf-8") == render(src.read_text(encoding="utf-8"), res, tex=dst.suffix == ".tex"), dst
