"""The Extra analyses PDF: material removed from the AnchorDynamics2026 paper.

Analyses taken out of the manuscript on 2026-11-01 but kept because they may
serve another paper: the open-field decomposition of each structure's cells
(XGBoost, the paper's former Figure S5), the laminar sampling of the
mediolateral results (former S8), the region-by-region example sessions
(former S11 and S12), and the Methods of every analysis that used boosted
trees. Text comes from EXTRA.md; the layout, fonts and reference list are the
Cell mock-up's own (build_cell_pdf.py), so the two documents match.

Writes AnchorDynamics2026_Extra_analyses.pdf
Usage:  python build_extra_pdf.py
"""

from spatial_manifolds.common.config import file_path as _configured_file

from spatial_manifolds.common import paths as _paths
import os

import pymupdf

HERE = str(_paths.WORK_ROOT)
import build_cell_pdf as B                                        # noqa: E402

OUT = _configured_file("here_anchordynamics2026_extra_analyses_pdf", HERE=HERE)

EXTRA_FIGURES = __import__('json').loads((_paths.REPO_ROOT / _configured_file('paper_manuscript_extra_captions_json')).read_text())


def main():
    src = open(_configured_file('here_extra_md', HERE=HERE)).read()
    intro = src.split('## Methods')[0].split('\n\n', 1)[1].strip()
    doc = B.Doc()
    doc.y = B.MARGIN_TOP
    doc.full = True
    doc.para('Extra analyses', font=B.AVD, size=15.0, lead=18.0, gap=10)
    doc.para(B.TITLE, font=B.SERIF_I, size=8.5, lead=11, gap=8)
    doc.para(intro, size=B.BODY, lead=B.BODY_LEAD, gap=8)
    doc.full = False
    doc.col_top = doc.y
    meth = B.parse_methods(_configured_file('here_extra_md', HERE=HERE))
    for kind, text in meth:
        if kind == 'h1':
            doc.heading('METHODS', size=B.H1, font=B.SANS_B, color=B.RULE, pre=10)
        elif kind == 'h2':
            doc.heading(text, size=B.H2 - .4, font=B.SANS_B, pre=6)
        else:
            doc.para(text, size=B.BODY - .3, lead=B.BODY_LEAD - .5)
    cited = set()
    for t in [t for _, t in meth] + [' '.join(f) for f in EXTRA_FIGURES]:
        cited |= {k for k in B.cite_keys(t) if k in B.REFS}
    doc.heading('REFERENCES', size=B.H1, font=B.SANS_B, color=B.RULE, pre=10)
    for k in sorted(cited, key=lambda k: B.REFS[k].lower()):
        doc.para(B.REFS[k], size=7.4, lead=9.2, gap=2.0, indent=6)
    doc.heading('FIGURES', size=B.H1, font=B.SANS_B, color=B.RULE, pre=10)
    for lab, path, ttl, cap in EXTRA_FIGURES:
        p = f'{HERE}/{path}'
        if not os.path.exists(p):
            print(f'  ! {path} missing, skipped')
            continue
        d_ = pymupdf.open(p)
        doc._supp_figure(lab, d_, ttl, cap)
        d_.close()
    doc.d.save(OUT, deflate=True)
    print(f'  methods: {sum(1 for k, _ in meth if k == "h2")} sections; references: {len(cited)}; '
          f'figures: {len(EXTRA_FIGURES)}')
    print(f'wrote {OUT}  ({doc.d.page_count} pages)')


if __name__ == '__main__':
    main()
