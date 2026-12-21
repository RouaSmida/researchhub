"""Text cleaning of load_raw.py: HTML goes away, sentences that use < and > stay."""

from __future__ import annotations

import pytest

pytest.importorskip("ftfy", reason="pipeline packages not installed")

from pipeline.load_raw import clean_text  # noqa: E402


@pytest.mark.parametrize(("raw", "clean"), [
    ("computer programmers.<br /> <br /> The book", "computer programmers. The book"),
    ("one<BR>two<P>three</p>", "one two three"),
    ("the <i>E. coli</i> genome", "the E. coli genome"),
    ("H<sub>2</sub>O and <FONT SIZE='-1'>x</FONT>", "H2O and x"),
    ("&lt;p&gt;escaped tag&lt;/p&gt;", "escaped tag"),
    ("cats &amp; dogs, 1998&amp;#8211;2001", "cats & dogs, 1998–2001"),
    ("&agr;-helix and &Dgr;G", "α-helix and ΔG"),
    ('see <A HREF="http://example.org/">this page</A>', "see this page"),
    ("before <!-- hidden --> after", "before after"),
])
def test_html_is_removed(raw, clean):
    assert clean_text(raw) == clean


@pytest.mark.parametrize("sentence", [
    "significant (p < 0.05) but not for n > 30",
    "lower (<fifth percentile) than in those with high HDL-C (>80 mg/dl)",
    "the vector <w(t1), w(t2)> of weights",
    "if a <b and c> d then stop",
])
def test_real_angle_brackets_stay(sentence):
    assert clean_text(sentence) == sentence
