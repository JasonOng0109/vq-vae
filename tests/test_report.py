"""docs/report.md is generated from docs/report.template.md; the template types no result by hand."""
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import make_report as mr  # noqa: E402

TEMPLATE = (ROOT / "docs/report.template.md").read_text()
FORBIDDEN = ("novel", "powerful", "clearly", "proves")
# Thresholds and design constants quoted from docs/prereg.md (and grid sizes); not results.
ALLOWED = {"0.90", "90%", "0.03", "25%", "0.5", "+0.5", "50%", "10%", "0.01", "0.3", "2", "0.4", "0.8", "1.6",
           "3.2", "4.8", "6.4", "0.10", "1%", "95%", "16", "21", "201", "256", "64", "32"}
NUM = re.compile(r"(?<![\w.])[+-]?\d+(?:\.\d+)?%?")
EXEMPT = [r"\{\{[^}]*\}\}", r"<!--.*?-->", r"`[^`]*`", r"arXiv:\d{4}\.\d{4,5}", r"10\.\d{4,}/\S+",
          r"\b\d{4}-\d{2}-\d{2}\b", r"\b(19|20)\d\d\b", r"\b\d+x\d+\b", r"\b\d+-d\b", r"^\d+\. "]


def body(text):
    """Template text before the References section (references hold bibliographic numbers)."""
    return text.split("\n## References")[0]


def test_template_types_no_result_by_hand():
    text = body(TEMPLATE)
    for code in re.findall(r"`([^`]*)`", text):
        assert not re.search(r"\d\.\d\d", code), f"number inside code span: {code}"
    for pat in EXEMPT:
        text = re.sub(pat, " ", text, flags=re.M | re.S)
    bad = [t for t in NUM.findall(text) if t not in ALLOWED and not re.fullmatch(r"\d", t)]
    assert not bad, f"numbers typed by hand: {bad}"


def test_every_placeholder_resolves_and_report_is_current():
    out = mr.render(TEMPLATE, mr.load_context())
    assert "{{" not in out
    assert (ROOT / "docs/report.md").read_text() == out, "run: uv run python scripts/make_report.py"


def test_missing_placeholder_fails():
    with pytest.raises(KeyError):
        mr.render("{{exp.planted.0.no_such_key}}", mr.load_context())


def test_title_and_section_order():
    heads = re.findall(r"^## (.+)$", TEMPLATE, flags=re.M)
    assert TEMPLATE.splitlines()[1] == ("# Latent nudges in a VQ-VAE as explanations for a chest X-ray "
                                        "classifier: an empirical test")
    assert heads == ["Summary", "Background", "Method", "Data", "Pre-registered criteria", "Results",
                     "Sanity checks", "Limits", "What to do next", "References"]


@pytest.mark.parametrize("path", ["docs/report.template.md", "docs/report.md"])
def test_no_selling_words(path):
    words = set(re.findall(r"[a-z]+", (ROOT / path).read_text().lower()))
    assert not words & set(FORBIDDEN)


def test_sentences_have_at_most_25_words():
    long = []
    for ln in body(TEMPLATE).splitlines():
        if not ln.strip() or ln.startswith(("|", "#", "![", "<!--")):
            continue
        ln = re.sub(r"<!--.*?-->", " ", re.sub(r"\{\{[^}]*\}\}", "X", ln)).replace("**", "")
        for s in re.split(r"(?<=[.!?:])\s+(?=[A-Z`*(])", ln):
            if len(s.split()) > 25:
                long.append(s)
    assert not long, long


def test_conditional_blocks_and_partial_supplementary_runs():
    ctx = mr.load_context()
    ctx["supp"] = {"planted": {"0": {"variants": {"AE": {"x": 0.25}}}}}
    text = ("<!-- if:supp.planted.0.variants.AE -->A<!-- if2:supp.planted.0.variants.V1-requant -->B"
            "<!-- else2 -->C<!-- end2 --><!-- else -->D<!-- end -->")
    assert mr.render(text, ctx) == "AC"
    assert mr.render("{{supp.planted.0.variants.AE.x}} {{supp.planted.1.variants.AE.x}}", ctx) == "0.250 not finished"
    with pytest.raises(KeyError):
        mr.render("{{exp.planted.9.variants}}", ctx)
