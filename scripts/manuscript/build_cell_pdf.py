"""Compile MANUSCRIPT.md + figures + captions into a Cell-style PDF mock-up.

No LaTeX, pandoc or HTML-to-PDF engine is available on this machine, so the
document is composed directly with PyMuPDF: a small line-breaking layout engine
over the base-14 fonts, with the existing figure PDFs embedded as vector content
via show_pdf_page (so figures stay vector, not rasterised).

Cell Press conventions approximated here: running title block, author line and
affiliations, Summary, Highlights, two-column body, figures placed in-flow with
captions set beneath them in small type, and STAR Methods as a trailing section.

WHAT IS AND IS NOT REAL. The text and every number come from MANUSCRIPT.md
(and the STAR Methods from PAPER.md). Citations are author-year in the text;
the reference list is REFS, keyed by first author and year, and holds exactly
the works cited in the text, Methods and legends (check_citations fails the
build otherwise), set alphabetically as Cell does.

Writes AnchorDynamics2026_Cell_mockup.pdf
"""

from spatial_manifolds.common.config import file_path as _configured_file

from spatial_manifolds.common import paths as _paths
import json as _json
import os
import re

import pymupdf

FIG = str(_paths.WORK_ROOT)
SRC = _configured_file('manuscript_md', root=FIG)
OUT = _configured_file('anchordynamics2026_cell_mockup_pdf_2', root=FIG)

PW, PH = 595.0, 842.0          # A4 points
MARGIN_X, MARGIN_TOP, MARGIN_BOT = 48.0, 56.0, 50.0
GUTTER = 18.0
COLW = (PW - 2 * MARGIN_X - GUTTER) / 2

BODY, BODY_LEAD = 8.6, 11.0
CAP, CAP_LEAD = 7.2, 9.0
H1, H2 = 11.5, 9.2
# AVENIR NEXT for every display element -- title, authors, section heads, figure
# caption titles, highlights, running head. Cell Press set display matter in a
# humanist geometric sans, which Helvetica/Arial is not; Avenir Next is much
# closer. Faces are split out of the macOS TrueType Collection by
# extract_avenir.py, because PyMuPDF loads ONE face from a file and a .ttc gives
# it only face 0 -- ask it for Regular and you silently get Bold.
#
# BODY STAYS SERIF. Cell research articles set running text in a serif; an
# all-Avenir body would read as a different template, not a closer one.
_FD = os.path.join(FIG, 'fonts')
AVR, AVD, AVB, AVI = 'avr', 'avd', 'avb', 'avi'
_FONTFILES = {AVR: os.path.join(_FD, _configured_file("avenirnext_regular_ttf")),
              AVD: os.path.join(_FD, _configured_file("avenirnext_demibold_ttf")),
              AVB: os.path.join(_FD, _configured_file("avenirnext_bold_ttf")),
              AVI: os.path.join(_FD, _configured_file("avenirnext_italic_ttf"))}
_HAVE_AV = all(os.path.exists(f) for f in _FONTFILES.values())
if not _HAVE_AV:
    AVR, AVD, AVB, AVI = 'helv', 'hebo', 'hebo', 'heit'

# EVERYTHING is Avenir Next -- body included, not just display. (An earlier
# version kept the body in Times on the reasoning that Cell sets running text in
# a serif; the brief here is to use the one face throughout the document, with
# the figure PDFs deliberately left in their own Arial.) The SERIF names are
# retained so existing call sites keep working.
SERIF, SERIF_I, SERIF_B = ((AVR, AVI, AVD) if _HAVE_AV
                           else ('tiro', 'tiit', 'tibo'))
SANS, SANS_B = (AVR, AVD) if _HAVE_AV else ('helv', 'hebo')
AR, ARB = SANS, SANS_B

_MEASURE = {}
if _HAVE_AV:
    for _n, _f in _FONTFILES.items():
        _MEASURE[_n] = pymupdf.Font(fontfile=_f)


def text_len(t, font, size):
    """Metrics for embedded faces; get_text_length only knows the base-14."""
    f = _MEASURE.get(font)
    return f.text_length(t, size) if f else pymupdf.get_text_length(t, font, size)


RULE = (0.70, 0.12, 0.12)      # Cell Press red

TITLE = 'Entorhinal grid codes are gated by attention'
AUTHORS = ('Harry Clark,^1 Wolf de Wulf,^1 Chris Halcrow,^1 '
           'and Matthew F. Nolan^1,2,*')
AFFIL = ['^1Centre for Discovery Brain Sciences, University of Edinburgh, Edinburgh, UK',
         '^2Simons Initiative for the Developing Brain, University of Edinburgh, Edinburgh, UK',
         '*Correspondence: mattnolanSed.ac.uk']

JOURNAL = 'Cell'
CELL_BLUE = (0.00, 0.42, 0.71)
GREY = (0.58, 0.58, 0.58)
# "Grid cells and fast-spiking interneurons express it" read as exclusive,
# which Figure 3D no longer supports: every class exceeds its own null and
# those two lead by about a factor of two.
IN_BRIEF = (
    'Clark et al. show that the anchoring of entorhinal spatial firing to a '
    'task reference frame is a property of the population rather than of single '
    'cells. Every cell class follows this state, grid cells and fast-spiking '
    'interneurons most strongly, yet synaptically connected pairs share it no '
    'more than matched unconnected pairs. Among the structures recorded, MEC '
    'stands out: elsewhere the labels largely record behaviour. It tracks '
    'engagement, indexed by pupil '
    'constriction, and predicts success when the reward zone must be found by '
    'path integration. The grid attractor keeps running when the state is lost: '
    'what the state sets is whether it is corrected to the task.')
CITATION = [
    'Clark et al., 2026, manuscript draft',
    'Style mock-up compiled from MANUSCRIPT.md - not a published article',
]

# Cell allows four bullets of at most 85 characters. The previous list ran to
# five, two of them over the limit, and one -- "grid cells and fast-spiking
# interneurons follow it; spatial coding in general does not" -- stated the
# claim the signed-null correction retired. Dropped to make room: the
# connectivity null and the cerebellum. Both are in the In brief and the
# abstract; neither fits in 85 characters without losing its qualifier, and a
# highlight that drops the qualifier on a null is worse than no highlight.
HIGHLIGHTS = [
    'Anchoring of entorhinal firing to the task frame is a population state',
    'Grid cells and fast-spiking interneurons follow it most strongly',
    'Pupil constriction tracks the state, identifying it as focused engagement',
    'The grid attractor survives the loss of anchoring; it is left uncorrected',
]
# A fifth candidate, over Cell's four, for the regional result:
# 'Other structures' labels mostly record behaviour; MEC carries the state'

# Figure order, source file, and the caption shown beneath it.
FIGURES = _json.loads((_paths.REPO_ROOT / _configured_file('paper_manuscript_captions_json')).read_text())['FIGURES']

# Supplemental figures, in the order their main figure appears.
SUPPLEMENTS = _json.loads((_paths.REPO_ROOT / _configured_file('paper_manuscript_captions_json')).read_text())['SUPPLEMENTS']

# Every work cited in the text, keyed by first author's surname + year, which
# is what cite_keys() reads out of an author-year citation. Each entry was
# checked against the published record (the PDF where the authors' library has
# it). check_citations() fails the build on a citation with no entry here, and
# warns on an entry nothing cites, so the list cannot drift from the text again.
REFS = _json.loads((_paths.REPO_ROOT / _configured_file('paper_manuscript_references_json')).read_text())

# one author-year citation: 'Kropff et al., 2015', 'Clark and Nolan, 2024',
# 'International Brain Laboratory, 2022'; and the narrative form
# 'Hardcastle et al. (2017)'
_AUTH = r"[A-Z][A-Za-zÀ-ſ'\-]+(?: et al\.| and [A-Z][A-Za-zÀ-ſ'\-]+| Brain Laboratory)?"
CITE_ONE = re.compile(rf'({_AUTH}),? ((?:19|20)\d\d)[a-z]?')
CITE_PAREN = re.compile(rf'\(((?:{_AUTH}),? (?:19|20)\d\d[a-z]?'
                        rf'(?:; (?:{_AUTH}),? (?:19|20)\d\d[a-z]?)*)\)')
CITE_NARR = re.compile(rf'({_AUTH}) \(((?:19|20)\d\d)[a-z]?\)')


def cite_key(author, year):
    return author.split()[0] + year


def cite_keys(t):
    """The REFS keys cited in t, in order of first appearance."""
    out = []
    for m in re.finditer(f'{CITE_PAREN.pattern}|{CITE_NARR.pattern}', t):
        if m.group(1):
            ks = [cite_key(a, y) for a, y in CITE_ONE.findall(m.group(1))]
        else:
            ks = [cite_key(m.group(2), m.group(3))]
        out += [k for k in ks if k not in out]
    return out


def check_citations(texts):
    """Fail on a citation with no reference; warn on a reference nothing cites."""
    cited = []
    for t in texts:
        cited += [k for k in cite_keys(t) if k not in cited]
    missing = [k for k in cited if k not in REFS]
    if missing:
        raise SystemExit(f'cited but not in REFS: {missing}')
    unused = [k for k in REFS if k not in cited]
    if unused:
        print(f'  ! in REFS but never cited: {unused}')
    print(f'  references: {len(cited)} cited, all resolved')
    return cited


GREEK = {'ρ': 'rho', 'σ': 'sigma', 'λ': 'lambda', 'α': 'alpha', 'β': 'beta',
         'χ': 'chi', 'Χ': 'chi', 'μ': 'u', 'Δ': 'delta', 'π': 'pi', 'θ': 'theta'}
SUPS = {'⁻': '-', '⁰': '0', '¹': '1', '²': '2', '³': '3', '⁴': '4', '⁵': '5',
        '⁶': '6', '⁷': '7', '⁸': '8', '⁹': '9'}


SUP_ON, SUP_OFF = '\x01', '\x02'
SUP_SCALE, SUP_RISE = .66, .32      # of the body size


def join_line(words):
    """A wrapped line as plain text, markers stripped.

    wrap() returns the words of a line, not a string, because measurement and
    justification both need them separately. Callers that just want to stamp a
    line go through here -- drawing the list itself silently stacked every word
    at one point, which is what broke the cover page.
    """
    if isinstance(words, str):
        words = [words]
    return ' '.join(words).replace(SUP_ON, '').replace(SUP_OFF, '')


def runs(word):
    """Split a word into (text, superscript?) runs at the markers."""
    out, sup = [], False
    for part in word.replace(SUP_OFF, SUP_ON).split(SUP_ON):
        if part:
            out.append((part, sup))
        sup = not sup
    return out or [('', False)]


def run_len(word, font, size):
    return sum(text_len(t, font, size * (SUP_SCALE if sup else 1.0))
               for t, sup in runs(word))


def clean(t):
    """Markdown and unicode down to what the base-14 fonts can actually set."""
    t = re.sub(r'\*\*(.+?)\*\*', r'\1', t)
    t = re.sub(r'(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)', r'\1', t)
    t = t.replace('`', '')
    # Superscripts are MARKED, not flattened. They used to come out as the
    # literal '10^-6', which is a typesetting failure visible on every page;
    # the markers survive wrapping and are set raised and smaller at draw time.
    t = re.sub(r'([A-Za-z0-9])([⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)',
               lambda m: m.group(1) + SUP_ON
               + ''.join(SUPS.get(c, c) for c in m.group(2)) + SUP_OFF, t)
    t = re.sub(r'\^\{?(-?\d+)\}?', lambda m: SUP_ON + m.group(1) + SUP_OFF, t)
    for a, b in {**GREEK, **SUPS}.items():
        t = t.replace(a, b)
    for a, b in {'—': '-', '–': '-', '×': 'x', '≈': '~', '≥': '>=', '≤': '<=',
                 '“': '"', '”': '"', '‘': "'", '’': "'", '·': '.', '√': 'sqrt',
                 '±': '+/-', '→': '->', '…': '...'}.items():
        t = t.replace(a, b)
    return t


class Doc:
    def __init__(self):
        self.d = pymupdf.open()
        self.page = None
        self.col = 0
        self.y = 0.0
        self.full = True          # front matter runs the page width
        self.pending = []         # span figures waiting for the next page top
        self.col_top = MARGIN_TOP  # where columns start on the CURRENT page
        self.new_page(first=True)

    def col_rect(self):
        # In full-width mode the "column" is the whole measure. Without this the
        # masthead paragraphs wrap at the full width but overflow into column 2,
        # which overprinted the body text on the first build.
        if self.full:
            return MARGIN_X, PW - MARGIN_X
        x = MARGIN_X + self.col * (COLW + GUTTER)
        return x, x + COLW

    def new_page(self, first=False):
        self.page = self.d.new_page(width=PW, height=PH)
        if _HAVE_AV:
            for _n, _f in _FONTFILES.items():
                self.page.insert_font(fontname=_n, fontfile=_f)
        self.col = 0
        self.col_top = MARGIN_TOP      # only page 1 reserves room for the masthead
        self.y = MARGIN_TOP
        if not first:
            self.page.draw_line(pymupdf.Point(MARGIN_X, MARGIN_TOP - 16),
                                pymupdf.Point(PW - MARGIN_X, MARGIN_TOP - 16),
                                color=(.75, .75, .75), width=.4)
            self.page.insert_text(pymupdf.Point(MARGIN_X, MARGIN_TOP - 21),
                                  'Clark et al.  |  Article', fontname=SANS,
                                  fontsize=6.4, color=(.45, .45, .45))

    def space(self, h):
        if self.y + h > PH - MARGIN_BOT:
            self.next_col()

    def next_col(self):
        if self.full:
            self.new_page()
            return
        if self.col == 0:
            self.col = 1
            self.y = self.col_top
        else:
            self.new_page()
            self._flush_pending()

    def _flush_pending(self):
        """Set one queued span figure across the top of this fresh page.

        Figures used to be placed the moment their heading appeared, and
        _figure_span began with new_page() -- so a heading could be written, the
        page immediately abandoned, and the figure started on the next one. That
        is what left page 3 holding nothing but a two-line heading. Queuing
        instead lets the text fill the page it is on, and the figure opens the
        next page with the text continuing beneath it.
        """
        if not self.pending or self.col != 0 or self.y > self.col_top + 1:
            return
        lab, path, ttl, cap = self.pending.pop(0)
        src = pymupdf.open(path)
        self._place_span(lab, src, ttl, cap)
        src.close()

    def wrap(self, text, font, size, width):
        """Greedy wrap, measuring superscript runs at their own size."""
        sp = text_len(' ', font, size)
        lines, cur, cw = [], [], 0.0
        for w in text.split():
            ww = run_len(w, font, size)
            if cur and cw + sp + ww > width:
                lines.append(cur); cur, cw = [w], ww
            else:
                cw += (sp if cur else 0) + ww
                cur.append(w)
        if cur:
            lines.append(cur)
        return lines

    def draw_line(self, words, x, width, font, size, color, justify=False):
        """One line of words, optionally justified, superscripts raised.

        Justification spreads the slack between words rather than scaling the
        glyphs. The last line of a paragraph is never stretched, and neither
        is a line whose slack would open gaps wider than a third of the
        measure -- a short line forced by a long word looks broken that way.
        """
        sp = text_len(' ', font, size)
        nat = sum(run_len(t, font, size) for t in words) + sp * (len(words) - 1)
        extra = 0.0
        if justify and len(words) > 1:
            slack = width - nat
            if 0 < slack < width / 3.0:
                extra = slack / (len(words) - 1)
        for w in words:
            for t, sup in runs(w):
                fs = size * (SUP_SCALE if sup else 1.0)
                yy = self.y - size * SUP_RISE if sup else self.y
                self.page.insert_text(pymupdf.Point(x, yy), t, fontname=font,
                                      fontsize=fs, color=color)
                x += text_len(t, font, fs)
            x += sp + extra

    def para(self, text, font=SERIF, size=BODY, lead=BODY_LEAD, indent=0.0,
             color=(0, 0, 0), gap=3.0, width=None, justify=True):
        x0, x1 = self.col_rect()
        w = width if width else (x1 - x0)
        wrapped = self.wrap(clean(text), font, size, w - indent)
        for i, ln in enumerate(wrapped):
            if self.y + lead > PH - MARGIN_BOT:
                self.next_col()
                x0, x1 = self.col_rect()
                if width is None:
                    w = x1 - x0
            self.draw_line(ln, x0 + indent, w - indent, font, size, color,
                           justify=justify and i < len(wrapped) - 1)
            self.y += lead
        self.y += gap

    def heading(self, text, size=H2, font=SANS_B, color=(0, 0, 0), pre=6.0):
        # Reserve room for the heading AND three lines of the text that follows.
        # Checking only the heading's own height lets it sit alone at the foot of
        # a column with its section starting in the next one.
        need = pre + 2 * (size + 2.0) + 3 * BODY_LEAD
        if self.y + need > PH - MARGIN_BOT:
            self.next_col()
        self.y += pre
        self.para(text, font=font, size=size, lead=size + 2.0, color=color, gap=2.5)

    def figure(self, label, path, title, caption):
        """Place a figure. Wide or large multi-panel figures span both columns.

        A 11.8 x 11.1 in figure set into a 2.3 in column is unreadable, and Cell
        runs figures of that kind across the measure. Spanning figures are placed
        at the top of a fresh page with the caption beneath them, and the
        two-column text resumes below -- which is also how the journal sets them.
        """
        src = pymupdf.open(path)
        r = src[0].rect
        span = (r.width / r.height) > 1.25 or r.width / 72.0 > 8.5
        if span:
            self._figure_span(label, src, title, caption)
        else:
            self._figure_col(label, src, title, caption)
        src.close()

    def _figure_col(self, label, src, title, caption):
        r = src[0].rect
        x0, x1 = self.col_rect()
        w = x1 - x0
        h = w * (r.height / r.width)
        maxh = PH - MARGIN_BOT - MARGIN_TOP - 110
        if h > maxh:
            h = maxh
            w = h * (r.width / r.height)
        if self.y + h + 5 * CAP_LEAD > PH - MARGIN_BOT:
            self.next_col()
            x0, x1 = self.col_rect()
        self.page.show_pdf_page(pymupdf.Rect(x0, self.y, x0 + w, self.y + h), src, 0)
        self.y += h + 6
        self.para(f'{label}. {title}', font=ARB, size=CAP + .5,
                  lead=CAP_LEAD + .6, gap=1.6)
        self.para(caption, font=SERIF, size=CAP, lead=CAP_LEAD, gap=6.0)

    def _figure_span(self, label, src, title, caption):
        self.new_page()
        self._place_span(label, src, title, caption)

    def _place_span(self, label, src, title, caption):
        r = src[0].rect
        full = PW - 2 * MARGIN_X
        w = full
        h = w * (r.height / r.width)
        maxh = PH * 0.52
        if h > maxh:
            h = maxh
            w = h * (r.width / r.height)
        x = MARGIN_X + (full - w) / 2
        self.page.show_pdf_page(pymupdf.Rect(x, self.y, x + w, self.y + h), src, 0)
        self.y += h + 8
        self.full = True
        self.para(f'{label}. {title}', font=ARB, size=CAP + .5,
                  lead=CAP_LEAD + .6, gap=1.6)
        self.para(caption, font=SERIF, size=CAP, lead=CAP_LEAD, gap=8.0)
        self.full = False
        self.col_top = self.y          # text resumes beneath the figure
        self.col = 0

    def _supp_figure(self, label, src, title, caption):
        """A supplementary figure: on its own page, with its caption beneath it
        when it fits at full width in the usual 52% of the page; otherwise the
        figure takes the whole page and its caption starts the next one."""
        r = src[0].rect
        full = PW - 2 * MARGIN_X
        h_at_full = full * (r.height / r.width)
        if h_at_full <= PH * 0.52:
            self._figure_span(label, src, title, caption)
            return
        self.new_page()
        avail = PH - MARGIN_BOT - self.y
        w, h = full, h_at_full
        if h > avail:
            h = avail
            w = h * (r.width / r.height)
        x = MARGIN_X + (full - w) / 2
        self.page.show_pdf_page(pymupdf.Rect(x, self.y, x + w, self.y + h), src, 0)
        self.new_page()
        self.full = True
        self.para(f'{label}. {title}', font=ARB, size=CAP + .5,
                  lead=CAP_LEAD + .6, gap=1.6)
        self.para(caption, font=SERIF, size=CAP, lead=CAP_LEAD, gap=8.0)
        self.full = False
        self.col_top = self.y
        self.col = 0


def parse_methods(path):
    """STAR Methods from PAPER.md, with the editorial apparatus stripped.

    MANUSCRIPT.md deliberately carries no Methods -- it points at PAPER.md, which
    holds them alongside correction notes, warnings and TODOs in blockquotes.
    Those are working-draft matter, not manuscript text, so every '>' line is
    dropped here rather than typeset into the article.

    FILENAMES ARE STRIPPED TOO. PAPER.md names the script behind each analysis,
    which is exactly what it is for -- it is the record of why the analyses are
    what they are. A manuscript does not cite its own source files, so every
    reference to a .py or .ipynb is removed on the way into the document, along
    with the parentheses or backticks left holding it. PAPER.md keeps them.
    """
    def _strip_files(t):
        """Drop source-file references on the way into the manuscript.

        PAPER.md records which script produced each analysis as an
        "Implementation: ..." sentence. That belongs to the working draft; a
        manuscript does not cite its own source files. The leading sentence is
        removed and anything substantive after it is kept, because some of
        those paragraphs continue into real methods text.
        """
        if re.match(r'\*{0,2}Implementation[.:]', t):
            parts = re.split(r'(?<=\.)\s+(?=[A-Z])', t, maxsplit=1)
            t = parts[1] if len(parts) > 1 else ''
        t = re.sub(r'\s*\((?:see\s+)?`?[\w./-]+\.(?:py|ipynb)`?\s*\)', '', t)
        t = re.sub(r'`?\b[\w./-]*[\w-]\.(?:py|ipynb)`?', '', t)
        t = re.sub(r'\(\s*[,;]?\s*\)', '', t)
        t = re.sub(r'\s{2,}', ' ', t)
        t = re.sub(r'\s+([,.;:])', r'\1', t)
        t = re.sub(r'(?:^|\s)(?:in|with|using|via|from)\s*(?=[,.;:])', '', t)
        t = re.sub(r',\s*(?=[,.;:])', '', t)          # the comma the file left behind
        t = re.sub(r'\s{2,}', ' ', t)
        return t.strip(' ,;')

    if not os.path.exists(path):
        return []
    src = open(path).read()
    try:
        body = src[src.index('## Methods'):src.index('## Open items')]
    except ValueError:
        return []
    out, buf = [], []

    def flush():
        if buf:
            out.append(('p', _strip_files(' '.join(' '.join(buf).split()))))
            buf.clear()

    for raw in body.split('\n'):
        t = raw.rstrip()
        if t.strip().startswith('>') or t.strip().startswith('|'):
            continue                      # editorial notes and tables
        if t.startswith('## '):
            flush(); out.append(('h1', 'STAR METHODS')); continue
        if t.startswith('### '):
            flush(); out.append(('h2', t[4:].strip())); continue
        if not t.strip():
            flush(); continue
        buf.append(t.strip())
    flush()
    # drop the placeholder section and anything left empty
    return [(k, v) for k, v in out
            if v and not v.startswith('[MISSING]') and '[MISSING]' not in v[:12]]


def parse(md):
    """MANUSCRIPT.md -> ordered (kind, text) blocks, editorial matter dropped."""
    body = md.split('## Editorial notes')[0]
    out = []
    for raw in body.split('\n\n'):
        t = raw.strip()
        if not t or t.startswith('*Manuscript draft') or t == '---':
            continue
        if t.startswith('# '):
            continue
        if t.startswith('## '):
            out.append(('h1', t[3:].strip()))
        elif t.startswith('### '):
            out.append(('h2', t[4:].strip()))
        else:
            out.append(('p', ' '.join(t.split('\n'))))
    return out


def main():
    md = open(SRC).read()
    blocks = parse(md)
    doc = Doc()
    p = doc.page

    # the Summary is the first body paragraph of MANUSCRIPT.md; it is set on the
    # opener page and must not be repeated when the two-column body runs
    summary = next(t for k, t in blocks if k == 'p')

    # ---- COVER PAGE (Cell Press front matter) ------------------------------
    full = PW - 2 * MARGIN_X
    doc.y = MARGIN_TOP
    p.insert_text(pymupdf.Point(MARGIN_X, doc.y + 20), JOURNAL,
                  fontname=AVB, fontsize=26, color=CELL_BLUE)
    p.insert_text(pymupdf.Point(PW - MARGIN_X - 42, doc.y + 6), 'Article',
                  fontname=AVD, fontsize=12, color=GREY)
    doc.y += 44
    doc.para(TITLE, font=AVD, size=15.0, lead=18.0, gap=14, width=full)

    # two columns: graphical abstract on the left, author matter on the right
    gx0, gx1 = MARGIN_X, MARGIN_X + full * 0.58
    rx0 = MARGIN_X + full * 0.64
    top = doc.y

    doc.para('Graphical abstract', font=AVD, size=9.5, lead=12, gap=4,
             color=CELL_BLUE, width=gx1 - gx0)
    ga = _configured_file("graphical_abstract_pdf", root=FIG)
    ga_bottom = doc.y
    if os.path.exists(ga):
        src = pymupdf.open(ga)
        r = src[0].rect
        gw = gx1 - gx0
        gh = gw * (r.height / r.width)
        maxh = 352
        if gh > maxh:
            gh = maxh; gw = gh * (r.width / r.height)
        p.draw_rect(pymupdf.Rect(gx0, doc.y, gx0 + gw, doc.y + gh),
                    color=(0, 0, 0), width=.8)
        p.show_pdf_page(pymupdf.Rect(gx0 + 3, doc.y + 3, gx0 + gw - 3,
                                     doc.y + gh - 3), src, 0)
        ga_bottom = doc.y + gh
        src.close()

    # right column
    doc.y = top
    rw = MARGIN_X + full - rx0
    saved_col = doc.col

    def rpara(txt, font=SERIF, size=8.0, lead=10.0, gap=3.0, color=(0, 0, 0)):
        for ln in doc.wrap(clean(txt), font, size, rw):
            p.insert_text(pymupdf.Point(rx0, doc.y), join_line(ln), fontname=font,
                          fontsize=size, color=color)
            doc.y += lead
        doc.y += gap

    rpara('Authors', font=AVD, size=9.5, lead=12, gap=3, color=CELL_BLUE)
    rpara(AUTHORS.replace('^', '').replace(',*', ''), size=8.4, lead=10.6, gap=9)
    rpara('Correspondence', font=AVD, size=9.5, lead=12, gap=3, color=CELL_BLUE)
    rpara('mattnolanSed.ac.uk', size=8.4, lead=10.6, gap=9, color=CELL_BLUE)
    rpara('In brief', font=AVD, size=9.5, lead=12, gap=3, color=CELL_BLUE)
    rpara(IN_BRIEF, size=8.0, lead=10.2, gap=4)

    # highlights, under the graphical abstract
    doc.y = max(ga_bottom, doc.y) + 16
    doc.para('Highlights', font=AVD, size=9.5, lead=12, gap=5,
             color=CELL_BLUE, width=full)
    for h in HIGHLIGHTS:
        by = doc.y
        p.draw_circle(pymupdf.Point(MARGIN_X + 3, by - 3), 2.1,
                      color=None, fill=CELL_BLUE)
        for ln in doc.wrap(clean(h), SERIF, 8.4, full - 16):
            p.insert_text(pymupdf.Point(MARGIN_X + 14, doc.y), join_line(ln),
                          fontname=SERIF, fontsize=8.4)
            doc.y += 10.6
        doc.y += 4

    # footer
    fy = PH - MARGIN_BOT - 4
    for i, line in enumerate(reversed(CITATION)):
        p.insert_text(pymupdf.Point(MARGIN_X, fy - i * 10), line,
                      fontname=SERIF, fontsize=7.4, color=(.25, .25, .25))
    p.insert_text(pymupdf.Point(PW - MARGIN_X - 62, fy), 'CellPress',
                  fontname=AVD, fontsize=11, color=CELL_BLUE)

    # ---- PAGE 2: article opener --------------------------------------------
    doc.new_page()
    p = doc.page
    doc.full = True
    doc.y = MARGIN_TOP
    p.insert_text(pymupdf.Point(MARGIN_X, doc.y + 14), JOURNAL,
                  fontname=AVB, fontsize=18, color=CELL_BLUE)
    p.insert_text(pymupdf.Point(PW - MARGIN_X - 86, doc.y + 4), 'CellPress',
                  fontname=AVD, fontsize=11, color=CELL_BLUE)
    p.insert_text(pymupdf.Point(PW - MARGIN_X - 86, doc.y + 15), 'OPEN ACCESS',
                  fontname=AVR, fontsize=6.6, color=GREY)
    doc.y += 34
    doc.para('Article', font=AVD, size=11, lead=13, gap=5, color=GREY, width=full)
    doc.para(TITLE, font=AVD, size=16.0, lead=19.0, gap=9, width=full)
    doc.para(AUTHORS.replace('^', ''), font=SERIF, size=8.6, lead=10.8,
             gap=2, width=full)
    for a in AFFIL:
        doc.para(a.replace('^', ''), font=SERIF, size=7.0, lead=8.4, gap=0.5,
                 width=full, color=(.3, .3, .3))
    doc.y += 10
    doc.para('SUMMARY', font=AVD, size=9.0, lead=11, gap=4, color=RULE, width=full)
    doc.para(summary, font=SERIF, size=8.3, lead=10.6, gap=8, width=full,
             color=CELL_BLUE)
    p.draw_line(pymupdf.Point(MARGIN_X, doc.y), pymupdf.Point(PW - MARGIN_X, doc.y),
                color=(.75, .75, .75), width=.5)
    doc.y += 12
    top_of_cols = doc.y

    # ---- body, two columns -------------------------------------------------
    doc.full = False
    doc.col_top = top_of_cols      # page 1 only; new_page() resets to MARGIN_TOP
    doc.col = 0
    doc.y = top_of_cols
    seen_summary = False
    figs = list(FIGURES)
    # Figures otherwise drip one per section heading, in order. That is right for
    # the Results but wrong for the speculative model figure, which argues a
    # hypothesis and has to sit with the section that states it rather than
    # landing mid-Results wherever the drip reaches. PINNED holds a figure back
    # until its heading appears; if that heading never appears it falls through
    # to the end-of-document placement below rather than being dropped.
    PINNED = {'Figure 10': 'ideas and speculation'}
    for kind, text in blocks:
        if kind == 'p' and not seen_summary and text == summary:
            seen_summary = True
            continue
        if kind == 'h1':
            if text.lower().startswith('summary'):
                continue
            doc.heading(text.upper(), size=H1, font=SANS_B, color=RULE, pre=9)
        elif kind == 'h2':
            doc.heading(text, size=H2, font=SANS_B, pre=7)
        else:
            doc.para(text)
        # drip the figures through the Results so they are not all at the end
        if kind == 'h2' and figs:
            for _i, (lab, path, ttl, cap) in enumerate(figs):
                want = PINNED.get(lab)
                if want and want not in text.lower():
                    continue        # held for its own heading; try the next one
                src = _configured_file('path', root=FIG, path=path)
                if os.path.exists(src):
                    doc.pending.append((lab, src, ttl, cap))
                    figs.pop(_i)
                break

    # anything still queued or unplaced, set now
    for lab, path, ttl, cap in figs:
        src = _configured_file('path', root=FIG, path=path)
        if os.path.exists(src):
            doc.pending.append((lab, src, ttl, cap))
    while doc.pending:
        lab, src, ttl, cap = doc.pending.pop(0)
        d_ = pymupdf.open(src)
        doc._figure_span(lab, d_, ttl, cap)
        d_.close()

    # ---- STAR Methods ------------------------------------------------------
    meth = parse_methods(_configured_file('paper_md', root=FIG))
    for kind, text in meth:
        if kind == 'h1':
            doc.heading(text, size=H1, font=SANS_B, color=RULE, pre=10)
        elif kind == 'h2':
            doc.heading(text, size=H2 - .4, font=SANS_B, pre=6)
        else:
            doc.para(text, size=BODY - .3, lead=BODY_LEAD - .5)
    print(f'  STAR Methods: {sum(1 for k, _ in meth if k == "h2")} subsections')

    # ---- AI declaration ----------------------------------------------------
    doc.heading('DECLARATION OF GENERATIVE AI AND AI-ASSISTED TECHNOLOGIES',
                size=H1 - 1.5, font=SANS_B, color=RULE, pre=10)
    doc.para("During the preparation of this work the authors used Claude (Anthropic) to write and debug analysis code, to compute the statistics reported here from the authors' own recordings, to generate the figures, and to draft and revise manuscript text. The scientific questions, experimental design, data collection and analysis decisions were the authors'. Every reported result was produced by code that the authors reviewed, and the authors reviewed and edited all generated text. The authors take full responsibility for the content of this publication.")

    # ---- references --------------------------------------------------------
    doc.heading('REFERENCES', size=H1, font=SANS_B, color=RULE, pre=10)
    cited = check_citations([t for _, t in blocks] + [t for _, t in meth] +
                            [' '.join(map(str, f)) for f in FIGURES + SUPPLEMENTS])
    for k in sorted(cited, key=lambda k: REFS[k].lower()):
        doc.para(REFS[k], size=7.4, lead=9.2, gap=2.0, indent=6)

    # ---- supplemental figures ----------------------------------------------
    doc.heading('SUPPLEMENTAL FIGURES', size=H1, font=SANS_B, color=RULE, pre=10)
    doc.para('Supplemental figures are referenced from the Results and are '
             'presented here in the order their main figure appears.',
             font=SERIF_I, size=7.4, lead=9.2, gap=4)
    n_supp = 0
    for lab, path, ttl, cap in SUPPLEMENTS:
        src = _configured_file('path', root=FIG, path=path)
        if not os.path.exists(src):
            print(f'  ! {path} missing, skipped')
            continue
        doc.pending.append((lab, src, ttl, cap))
        n_supp += 1
    while doc.pending:
        lab, src, ttl, cap = doc.pending.pop(0)
        d_ = pymupdf.open(src)
        doc._supp_figure(lab, d_, ttl, cap)
        d_.close()
    print(f'  supplemental figures: {n_supp}')

    doc.d.save(OUT, deflate=True)
    print(f'wrote {OUT}  ({doc.d.page_count} pages)')
    import shrink_pdf                     # under 25 MB, and a smaller copy
    shrink_pdf.fit(OUT)


if __name__ == '__main__':
    main()
