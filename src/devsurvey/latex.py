"""LaTeX sources of the paper (for arXiv and for double-blind journal review), built from the paper's HTML.

The HTML in ``reports/paper/`` is the single source of the text and numbers. This module cleans it for typesetting
(real captions, wrapped tables, no duplicated title) and converts it with pandoc. Two variants are written:

* ``reports/paper/latex/arxiv/``: named author, plain ``article`` class.
* ``reports/paper/latex/anonymous/``: no author, for double-blind review (TMLR style file added when available).

    python -m devsurvey.latex
"""

from __future__ import annotations

import html as htmllib
import re
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

from . import config as C

PAPER_HTML = C.ROOT / "reports" / "paper" / "developer-ai-sentiment-paper.html"
OUT = C.ROOT / "reports" / "paper" / "latex"
TITLE = "What predicts a developer's attitude toward AI tools?"
SUBTITLE = "A selection-corrected machine-learning study of the Stack Overflow Developer Survey 2026"
AUTHOR = "Chandra Poluru"
AFFILIATION = "MS, Computer Science, Artificial Intelligence and Machine Learning"
EMAIL = "poluruc@gmail.com"
TMLR_STYLE_URL = "https://raw.githubusercontent.com/JmlrOrg/tmlr-style-file/main/tmlr.sty"


class _ColumnWidths(HTMLParser):
    """Collect, per table, the longest text in each column so wide tables can be given proportional widths."""

    def __init__(self) -> None:
        super().__init__()
        self.tables: list[list[int]] = []
        self._col = -1
        self._in_cell = False
        self._buf = ""

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.tables.append([])
        elif tag == "tr":
            self._col = -1
        elif tag in ("td", "th"):
            self._col += 1
            self._in_cell, self._buf = True, ""

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._in_cell:
            widths = self.tables[-1]
            while len(widths) <= self._col:
                widths.append(1)
            widths[self._col] = max(widths[self._col], min(len(self._buf.strip()), 60))
            self._in_cell = False

    def handle_data(self, data):
        if self._in_cell:
            self._buf += data


def _colgroup(widths: list[int]) -> str:
    """Relative widths, with a floor so short numeric columns stay readable."""
    weights = [max(w, 10) for w in widths]
    total = sum(weights)
    return "<colgroup>" + "".join(f'<col style="width:{100 * w / total:.1f}%">' for w in weights) + "</colgroup>"


def clean_html(html: str) -> str:
    """Make the HTML typeset-friendly: real table captions and column widths, no title block, no manual numbering."""
    body = html.split("</style>", 1)[1]
    body = re.sub(r"<h1>.*?</h1>", "", body, count=1, flags=re.S)
    body = re.sub(r'<div class="meta">.*?</div>', "", body, count=1, flags=re.S)
    abstract = re.search(r'<div class="abstract">(.*?)</div>', body, flags=re.S)
    body = re.sub(r'<div class="abstract">.*?</div>', "", body, count=1, flags=re.S)
    # table captions: "<table>...</table><p class="cap">Table N. text</p>" -> caption inside the table
    body = re.sub(
        r'(<table[^>]*>)(.*?</table>)\s*<p class="cap">Table \d+\.\s*(.*?)</p>',
        lambda m: f"{m.group(1)}<caption>{m.group(3)}</caption>{m.group(2)}",
        body,
        flags=re.S,
    )
    body = re.sub(r"(<figcaption>)Figure \d+\.\s*", r"\1", body)
    scan = _ColumnWidths()
    scan.feed(body)
    tables = iter(scan.tables)
    body = re.sub(r"(<table[^>]*>)(<caption>.*?</caption>)?", lambda m: m.group(0) + _colgroup(next(tables)), body)
    abstract_text = re.sub(r"^\s*<b>Abstract\.</b>\s*", "", abstract.group(1)) if abstract else ""
    return f'<div id="abstract">{abstract_text}</div>' + body


def _pandoc(html_path: Path, tex_path: Path, *, author: str | None) -> None:
    cmd = [
        "pandoc", str(html_path), "-f", "html", "-t", "latex", "-s", "-o", str(tex_path),
        "-V", "documentclass=article", "-V", "fontsize=11pt", "-V", "geometry:margin=1in", "-V", "colorlinks=true",
        "-M", f"title={TITLE}", "-M", f"subtitle={SUBTITLE}",
    ]  # fmt: skip
    if author:
        cmd += ["-M", f"author={author}"]
    subprocess.run(cmd, check=True, capture_output=True)


def _fix_tex(tex: str, abstract_html: str) -> str:
    """Pandoc leaves a few rough edges: put the abstract in an abstract environment and number figures by LaTeX."""
    abstract = htmllib.unescape(re.sub(r"<[^>]+>", "", abstract_html))
    for char in "%&#_$":  # LaTeX specials: an unescaped % would silently comment out the rest of the line
        abstract = abstract.replace(char, "\\" + char)
    tex = tex.replace(
        "\\begin{document}\n\\maketitle",
        "\\begin{document}\n\\maketitle\n\\begin{abstract}\n" + abstract + "\n\\end{abstract}\n",
        1,
    )
    return tex.replace(
        "\\usepackage{longtable,booktabs,array}", "\\usepackage{longtable,booktabs,array}\n\\usepackage{float}"
    )


WITHHELD = "[link withheld for double-blind review]"


def anonymise(html: str) -> str:
    """Remove everything that identifies the author: repository and site links, names, the Zenodo record."""
    html = re.sub(r"https?://github\.com/poluru155/[\w.-]*|github\.com/poluru155/[\w.-]*", WITHHELD, html)
    html = re.sub(r"https?://poluru155\.github\.io/[\w./-]*", WITHHELD, html)
    html = re.sub(r"10\.5281/zenodo\.\d+", WITHHELD, html)
    return html.replace(EMAIL, "").replace(AUTHOR, "the author")


def build(variant: str, author: str | None) -> Path:
    folder = OUT / variant
    (folder / "figures").mkdir(parents=True, exist_ok=True)
    html = clean_html(PAPER_HTML.read_text(encoding="utf-8")).replace("../figures/", "figures/")
    if author is None:
        html = anonymise(html)
    abstract = re.search(r'<div id="abstract">(.*?)</div>', html, flags=re.S)
    for name in set(re.findall(r"figures/([a-z0-9_]+\.png)", html)):
        shutil.copy(C.FIGURES / name, folder / "figures" / name)
    page = folder / "paper.html"
    page.write_text(re.sub(r'<div id="abstract">.*?</div>', "", html, count=1, flags=re.S), encoding="utf-8")
    tex_path = folder / "paper.tex"
    _pandoc(page, tex_path, author=author)
    tex_path.write_text(
        _fix_tex(tex_path.read_text(encoding="utf-8"), abstract.group(1) if abstract else ""), encoding="utf-8"
    )
    page.unlink()
    return tex_path


def build_tmlr() -> Path:
    """TMLR variant: the anonymous source with the journal's style file (downloaded, not redistributed here)."""
    folder = OUT / "tmlr"
    shutil.copytree(OUT / "anonymous" / "figures", folder / "figures", dirs_exist_ok=True)
    tex = (OUT / "anonymous" / "paper.tex").read_text(encoding="utf-8")
    tex = re.sub(
        r"\\documentclass\[[^\]]*\]\{article\}", r"\\documentclass[10pt]{article}\n\\usepackage{tmlr}", tex, count=1
    )
    tex = re.sub(r"\\usepackage\[margin=1in\]\{geometry\}\n?", "", tex)
    tex = re.sub(
        r"\\author\{[^}]*\}", r"\\author{\\name Anonymous Authors \\email anonymous@example.org}", tex, count=1
    )
    if "\\author{" not in tex:
        tex = tex.replace("\\date{", "\\author{\\name Anonymous Authors \\email anonymous@example.org}\n\\date{", 1)
    (folder / "paper.tex").write_text(tex, encoding="utf-8")
    style = folder / "tmlr.sty"
    if not style.exists():
        subprocess.run(["curl", "-sSL", "-o", str(style), TMLR_STYLE_URL], check=True)
    return folder / "paper.tex"


ACM_PREAMBLE = r"""\documentclass[sigconf,review,anonymous]{acmart}
\usepackage{booktabs,array,calc}
\settopmatter{printacmref=false}
\renewcommand\footnotetextcopyrightpermission[1]{}
\setcopyright{none}
\acmConference[EASE 2027]{International Conference on Evaluation and Assessment in Software Engineering}
{June 2027}{Hanoi, Vietnam}
\acmYear{2027}
\makeatletter
\newsavebox\pandoc@box
\newcommand*\pandocbounded[1]{\sbox\pandoc@box{#1}%
  \Gscale@div\@tempa{\textheight}{\dimexpr\ht\pandoc@box+\dp\pandoc@box\relax}%
  \Gscale@div\@tempb{\linewidth}{\wd\pandoc@box}%
  \ifdim\@tempb\p@<\@tempa\p@\let\@tempa\@tempb\fi
  \ifdim\@tempa\p@<\p@\scalebox{\@tempa}{\usebox\pandoc@box}\else\usebox{\pandoc@box}\fi}
\makeatother
\providecommand{\tightlist}{\setlength{\itemsep}{0pt}\setlength{\parskip}{0pt}}
\setcounter{secnumdepth}{-1}
\begin{document}
\title{@@TITLE@@}
\author{Anonymous Author(s)}
\affiliation{\institution{Anonymous}\country{Anonymous}}
\begin{abstract}
@@ABSTRACT@@
\end{abstract}
\ccsdesc[500]{Computing methodologies~Machine learning}
\ccsdesc[300]{General and reference~Empirical studies}
\keywords{developer survey, AI tools, non-response bias, calibration, sensitivity analysis}
\maketitle
"""


def build_acm() -> Path:
    """EASE 2027 variant: ACM ``sigconf`` double-anonymous source (tables turned into plain tabulars)."""
    folder = OUT / "acm"
    (folder / "figures").mkdir(parents=True, exist_ok=True)
    html = anonymise(clean_html(PAPER_HTML.read_text(encoding="utf-8")).replace("../figures/", "figures/"))
    abstract = re.search(r'<div id="abstract">(.*?)</div>', html, flags=re.S)
    for name in set(re.findall(r"figures/([a-z0-9_]+\.png)", html)):
        shutil.copy(C.FIGURES / name, folder / "figures" / name)
    page = folder / "paper.html"
    page.write_text(re.sub(r'<div id="abstract">.*?</div>', "", html, count=1, flags=re.S), encoding="utf-8")
    body_path = folder / "body.tex"
    lua = Path(__file__).with_name("acm_tables.lua")
    subprocess.run(
        ["pandoc", str(page), "-f", "html", "-t", "latex", "--shift-heading-level-by=-1", "--lua-filter", str(lua),
         "-o", str(body_path)],
        check=True, capture_output=True,
    )  # fmt: skip
    text = htmllib.unescape(re.sub(r"<[^>]+>", "", abstract.group(1) if abstract else ""))
    for char in "%&#_$":
        text = text.replace(char, "\\" + char)
    head = ACM_PREAMBLE.replace("@@TITLE@@", TITLE.replace("'", "\\textquotesingle{}")).replace("@@ABSTRACT@@", text)
    tex = head + body_path.read_text(encoding="utf-8") + "\n\\end{document}\n"
    (folder / "paper.tex").write_text(tex, encoding="utf-8")
    page.unlink()
    body_path.unlink()
    return folder / "paper.tex"


def package() -> dict[str, str]:
    """Upload-ready archives: arXiv takes sources only (it compiles them); TMLR also needs its style file."""
    out = {}
    stage = OUT / "_stage_arxiv"
    shutil.rmtree(stage, ignore_errors=True)
    shutil.copytree(OUT / "arxiv", stage, ignore=shutil.ignore_patterns("*.pdf"))
    out["arxiv"] = shutil.make_archive(str(OUT / "arxiv-upload"), "gztar", stage)
    shutil.rmtree(stage)
    out["tmlr"] = shutil.make_archive(str(OUT / "tmlr-upload"), "zip", OUT / "tmlr")
    return out


def compile_pdf(tex_path: Path) -> bool:
    if not shutil.which("tectonic"):
        return False
    result = subprocess.run(["tectonic", tex_path.name], cwd=tex_path.parent, capture_output=True, text=True)
    return result.returncode == 0


def run() -> dict:
    out = {}
    for variant, author in (("arxiv", f"{AUTHOR}, {AFFILIATION}, {EMAIL}"), ("anonymous", None)):
        tex = build(variant, author)
        out[variant] = {"tex": str(tex), "pdf_built": compile_pdf(tex)}
    tmlr = build_tmlr()
    out["tmlr"] = {"tex": str(tmlr), "pdf_built": compile_pdf(tmlr)}
    out["packages"] = package()
    return out


if __name__ == "__main__":
    print(run())
