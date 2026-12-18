"""Build a submission-ready .docx from the Markdown manuscript.

Pandoc converts every ``$...$`` / ``$$...$$`` TeX fragment into a native Word
equation (OMML), so the resulting document satisfies the "standard Word equation"
requirement without any post-hoc formula editing.

Two typographic profiles are supported.  A name ending in ``_zh`` selects the
Chinese profile, which adds the two-character first-line indent, wider leading
and 10 pt captions that Chinese journals expect; everything else (figure and
table alignment, table font size, header bolding) is shared.
"""
from __future__ import annotations

import os
import sys

import pypandoc


def _is_math_only(par) -> bool:
    from docx.oxml.ns import qn

    has_math = bool(par._p.findall(".//" + qn("m:oMath")))
    return has_math and not par.text.strip()


def style(docx_path: str, cjk: bool = False) -> None:
    from docx import Document
    from docx.shared import Pt, Cm
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.oxml.ns import qn

    doc = Document(docx_path)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10.5)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    pf = normal.paragraph_format
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    pf.line_spacing = 1.5 if cjk else 1.25
    if cjk:
        pf.first_line_indent = Pt(21)          # two 10.5 pt characters

    for name, size, bold in (("Heading 1", 14, True), ("Heading 2", 12, True),
                             ("Heading 3", 11, True), ("Title", 16, True)):
        try:
            st = doc.styles[name]
            st.font.name = "Times New Roman"
            st.font.size = Pt(size)
            st.font.bold = bold
            st.font.color.rgb = None
            st.element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
        except KeyError:
            pass

    # body styles actually used by pandoc: no extra space, keep the indent
    for name in ("Body Text", "First Paragraph", "Compact"):
        try:
            st = doc.styles[name]
            st.paragraph_format.space_before = Pt(3)
            st.paragraph_format.space_after = Pt(3)
            if cjk:
                st.paragraph_format.first_line_indent = Pt(21)
        except KeyError:
            pass

    # captions: centred, smaller, never indented
    for name, size in (("Image Caption", 9), ("Table Caption", 9),
                       ("Captioned Figure", 9)):
        try:
            st = doc.styles[name]
            st.font.name = "Times New Roman"
            st.font.size = Pt(size)
            st.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
            st.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
            st.paragraph_format.first_line_indent = Pt(0)
            st.paragraph_format.space_before = Pt(3)
            st.paragraph_format.space_after = Pt(6)
        except KeyError:
            pass

    for sec in doc.sections:
        sec.left_margin = Cm(2.2)
        sec.right_margin = Cm(2.2)
        sec.top_margin = Cm(2.5)
        sec.bottom_margin = Cm(2.5)

    for p in doc.paragraphs:
        name = p.style.name
        if name.startswith("Heading"):
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.first_line_indent = Pt(0)
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(4)
            continue
        if name.startswith("Title"):
            p.paragraph_format.first_line_indent = Pt(0)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            continue
        if _is_math_only(p):                    # display equations: centred
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Pt(0)
            continue
        # bold standalone caption lines ("**TABLE II. ...**" / "**表 II. ...**")
        txt = p.text.strip()
        if txt and p.runs and all(r.bold for r in p.runs if r.text.strip()):
            if txt.startswith(("TABLE", "Fig.", "表", "图")):
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.first_line_indent = Pt(0)
                p.paragraph_format.space_before = Pt(8)
                p.paragraph_format.space_after = Pt(3)
                for r in p.runs:
                    r.font.size = Pt(9)

    # tables: centred, compact font, bold header, first column left-aligned
    from docx.oxml import OxmlElement

    for t in doc.tables:
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        # pandoc emits a mix of auto-width and 100%-width tables depending on the
        # dash counts in the markdown separator row; force one policy so all seven
        # tables in the paper look the same.
        tblPr = t._tbl.tblPr
        tblW = tblPr.find(qn("w:tblW"))
        if tblW is None:
            tblW = OxmlElement("w:tblW")
            tblPr.append(tblW)
        tblW.set(qn("w:type"), "auto")
        tblW.set(qn("w:w"), "0")
        layout = tblPr.find(qn("w:tblLayout"))
        if layout is not None:
            tblPr.remove(layout)
        t.autofit = True
        for ri, row in enumerate(t.rows):
            for ci, cell in enumerate(row.cells):
                for p in cell.paragraphs:
                    p.paragraph_format.first_line_indent = Pt(0)
                    p.paragraph_format.space_before = Pt(1)
                    p.paragraph_format.space_after = Pt(1)
                    if ci == 0:
                        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                    else:
                        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    for r in p.runs:
                        r.font.size = Pt(9)
                        if ri == 0:
                            r.font.bold = True

    doc.save(docx_path)


def build(name: str) -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    md = os.path.join(here, f"{name}.md")
    out = os.path.join(here, f"{name}.docx")
    if not os.path.exists(md):
        raise SystemExit(f"missing {md}")

    # exact-name reference file first (e.g. a translated edition), then the
    # shared per-paper file that several editions of the same paper reuse.
    refs = None
    for cand in (f"refs_{name}.md", f"refs_{name.split('_')[0]}.md"):
        p = os.path.join(here, cand)
        if os.path.exists(p):
            refs = p
            break

    text = open(md, encoding="utf-8").read()
    if refs:
        text += "\n\n" + open(refs, encoding="utf-8").read()

    tmp = os.path.join(here, f"_{name}_merged.md")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)

    pypandoc.convert_file(
        tmp, "docx", outputfile=out,
        extra_args=["--from=markdown+tex_math_dollars+pipe_tables",
                    "--resource-path=" + here,
                    "--columns=120"])
    style(out, cjk=name.endswith("_zh"))
    os.remove(tmp)
    return out


if __name__ == "__main__":
    names = sys.argv[1:] or ["paper1_observability"]
    for n in names:
        print("built:", build(n))
