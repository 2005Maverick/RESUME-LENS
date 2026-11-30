"""python-docx helpers: styles, numbered headings, captions with SEQ fields, tables, equations."""
from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

FIG = Path(__file__).resolve().parent / "figures"
BODY_FONT, HEAD_FONT = "Times New Roman", "Times New Roman"
ACCENT = RGBColor(0x11, 0x11, 0x11)  # near-black (headings, rules, cover band)
ACCENT_HEX = "111111"
HEADER_FILL = "EDEDED"  # light grey table-header shading
CALLOUT_FILL = "F5F5F5"
MUTED = RGBColor(0x52, 0x51, 0x4E)
TEXT_W_CM = 15.9  # A4 21.0 - 2 x 2.54 margins


def _set_font(style, name, size, bold=False, color=None, italic=False):
    style.font.name = name
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.italic = italic
    if color is not None:
        style.font.color.rgb = color
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:  # lxml elements with no children are falsy: never use `or` here
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(a), name)
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):  # theme fonts win otherwise
        if rfonts.get(qn(a)) is not None:
            del rfonts.attrib[qn(a)]


def new_document() -> Document:
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Cm(2.54))
    sec.header_distance = sec.footer_distance = Cm(1.25)
    st = doc.styles
    _set_font(st["Normal"], BODY_FONT, 11.5)
    pf = st["Normal"].paragraph_format
    pf.space_after = Pt(6)
    pf.line_spacing = 1.2
    for lvl, size, before, after in [(1, 16, 18, 8), (2, 13, 12, 5), (3, 11.5, 9, 3)]:
        s = st[f"Heading {lvl}"]
        _set_font(s, HEAD_FONT, size, bold=True, color=ACCENT, italic=(lvl == 3))
        s.paragraph_format.space_before = Pt(before)
        s.paragraph_format.space_after = Pt(after)
        s.paragraph_format.keep_with_next = True
        s.paragraph_format.line_spacing = 1.1
    _set_font(st["Title"], HEAD_FONT, 24, bold=True, color=ACCENT)
    _set_font(st["Caption"], BODY_FONT, 9.5, color=MUTED)
    st["Caption"].paragraph_format.space_after = Pt(10)
    for name in ("List Bullet", "List Number"):
        _set_font(st[name], BODY_FONT, 11.5)
        st[name].paragraph_format.space_after = Pt(3)
    return doc


def para(doc, text="", align="justify", indent=True, size=None, bold=False, italic=False,
         color=None, after=None, before=None, style=None, keep_next=False):
    """Paragraph with **bold** and *italic* inline markup."""
    p = doc.add_paragraph(style=style)
    p.alignment = {"justify": WD_ALIGN_PARAGRAPH.JUSTIFY, "center": WD_ALIGN_PARAGRAPH.CENTER,
                   "left": WD_ALIGN_PARAGRAPH.LEFT, "right": WD_ALIGN_PARAGRAPH.RIGHT}[align]
    if indent and align == "justify" and style is None:
        p.paragraph_format.first_line_indent = Cm(0.6)
    if after is not None:
        p.paragraph_format.space_after = Pt(after)
    if before is not None:
        p.paragraph_format.space_before = Pt(before)
    if keep_next:
        p.paragraph_format.keep_with_next = True
    add_runs(p, text, size=size, bold=bold, italic=italic, color=color)
    return p


def add_runs(p, text, size=None, bold=False, italic=False, color=None):
    import re
    for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|\[\[[^\]]+\]\])", text):
        if not part:
            continue
        r = p.add_run()
        if part.startswith("**"):
            r.text, r.bold = part[2:-2], True
        elif part.startswith("[["):  # placeholder the team must fill in
            r.text = part[2:-2]
            r.font.highlight_color = WD_COLOR_INDEX.YELLOW
        elif part.startswith("*"):
            r.text, r.italic = part[1:-1], True
        else:
            r.text = part
        if bold:
            r.bold = True
        if italic:
            r.italic = True
        if size:
            r.font.size = Pt(size)
        if color is not None:
            r.font.color.rgb = color
    return p


class Numbering:
    """Manual chapter.section numbering + figure/table/equation counters."""

    def __init__(self):
        self.ch = 0
        self.sec = 0
        self.sub = 0
        self.eq = 0

    def h1(self, doc, title, numbered=True, page_break=True):
        if page_break:
            doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
        if numbered:
            self.ch += 1
            self.sec = 0
            self.eq = 0
            title = f"{self.ch}  {title}"
        return doc.add_heading(title, level=1)

    def h2(self, doc, title):
        self.sec += 1
        self.sub = 0
        return doc.add_heading(f"{self.ch}.{self.sec}  {title}", level=2)

    def h3(self, doc, title):
        self.sub += 1
        return doc.add_heading(f"{self.ch}.{self.sec}.{self.sub}  {title}", level=3)


def _field(run, instr: str, placeholder: str = "1"):
    for tag, attrs in [("w:fldChar", {"w:fldCharType": "begin"}), ("w:instrText", None),
                       ("w:fldChar", {"w:fldCharType": "separate"}), ("w:t", None),
                       ("w:fldChar", {"w:fldCharType": "end"})]:
        el = OxmlElement(tag)
        if attrs:
            for k, v in attrs.items():
                el.set(qn(k), v)
        if tag == "w:instrText":
            el.set(qn("xml:space"), "preserve")
            el.text = f" {instr} "
        if tag == "w:t":
            el.text = placeholder
        run._r.append(el)


def caption(doc, kind: str, text: str):
    """'Figure n. text' / 'Table n. text' using SEQ fields (feeds List of Figures/Tables)."""
    p = doc.add_paragraph(style="Caption")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(f"{kind} ")
    r.bold = True
    r2 = p.add_run()
    r2.bold = True
    _field(r2, f"SEQ {kind} \\* ARABIC")
    r3 = p.add_run(". ")
    r3.bold = True
    add_runs(p, text)
    if kind == "Table":
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_after = Pt(4)
    return p


def figure(doc, name: str, text: str, width_cm: float = TEXT_W_CM):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(6)
    p.add_run().add_picture(str(FIG / name), width=Cm(width_cm))
    caption(doc, "Figure", text)


def _shade(cell, hex_fill):
    tcpr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcpr.append(shd)


def _borders(table, color="9A9994"):
    tbl = table._tbl
    pr = tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for edge, val, sz in [("top", "single", 8), ("bottom", "single", 8), ("insideH", "single", 2),
                          ("left", "nil", 0), ("right", "nil", 0), ("insideV", "nil", 0)]:
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), val)
        if val != "nil":
            e.set(qn("w:sz"), str(sz))
            e.set(qn("w:color"), color)
        b.append(e)
    pr.append(b)


def table(doc, caption_text, header, rows, widths_cm, align=None, size=9.5, bold_rows=(),
          highlight_col=None):
    """Booktabs-style table: caption above, shaded header, thin rules, repeat header row."""
    caption(doc, "Table", caption_text)
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    _borders(t)
    align = align or ["left"] + ["center"] * (len(header) - 1)
    amap = {"left": WD_ALIGN_PARAGRAPH.LEFT, "center": WD_ALIGN_PARAGRAPH.CENTER,
            "right": WD_ALIGN_PARAGRAPH.RIGHT}
    for ri, row in enumerate([header] + rows):
        tr = t.rows[ri]
        if ri == 0:
            trpr = tr._tr.get_or_add_trPr()
            h = OxmlElement("w:tblHeader")
            h.set(qn("w:val"), "true")
            trpr.append(h)
        cant = OxmlElement("w:cantSplit")
        tr._tr.get_or_add_trPr().append(cant)
        for ci, val in enumerate(row):
            c = tr.cells[ci]
            c.width = Cm(widths_cm[ci])
            c.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p = c.paragraphs[0]
            p.alignment = amap[align[ci]]
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.first_line_indent = Cm(0)
            add_runs(p, str(val), size=size, bold=(ri == 0 or (ri - 1) in bold_rows))
            if ri < len(rows):  # keep the whole (short) table on one page with its caption
                p.paragraph_format.keep_with_next = True
            if ri == 0:
                _shade(c, HEADER_FILL)
            elif highlight_col is not None and ci == highlight_col:
                _shade(c, CALLOUT_FILL)
    for ci, w in enumerate(widths_cm):
        for cell in t.columns[ci].cells:
            cell.width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def equation(doc, num: Numbering, name: str, height_cm: float = 1.0, width_cm: float | None = None):
    """Centred equation image with a right-aligned (ch.n) number."""
    num.eq += 1
    t = doc.add_table(rows=1, cols=2)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    widths = (14.4, 1.5)
    for i, w in enumerate(widths):
        t.rows[0].cells[i].width = Cm(w)
        t.columns[i].cells[0].width = Cm(w)
    p = t.rows[0].cells[0].paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    if width_cm:
        run.add_picture(str(FIG / f"{name}.png"), width=Cm(width_cm))
    else:
        run.add_picture(str(FIG / f"{name}.png"), height=Cm(height_cm))
    q = t.rows[0].cells[1].paragraphs[0]
    q.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    q.add_run(f"({num.ch}.{num.eq})")
    t.rows[0].cells[1].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return f"({num.ch}.{num.eq})"


def bullets(doc, items, numbered=False):
    for it in items:
        p = doc.add_paragraph(style="List Number" if numbered else "List Bullet")
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        add_runs(p, it)


def toc(doc, kind="toc"):
    p = doc.add_paragraph()
    instr = {"toc": 'TOC \\o "1-3" \\h \\z \\u', "fig": 'TOC \\h \\z \\c "Figure"',
             "tab": 'TOC \\h \\z \\c "Table"'}[kind]
    _field(p.add_run(), instr, "Right-click and choose Update Field to build this list.")


def header_footer(doc, header_text: str):
    sec = doc.sections[-1]
    sec.different_first_page_header_footer = True
    hp = sec.header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    add_runs(hp, header_text, size=8.5, italic=True, color=MUTED)
    pbdr = OxmlElement("w:pBdr")
    bot = OxmlElement("w:bottom")
    for k, v in (("w:val", "single"), ("w:sz", "4"), ("w:space", "1"), ("w:color", "BFBFBF")):
        bot.set(qn(k), v)
    pbdr.append(bot)
    hp._p.get_or_add_pPr().append(pbdr)
    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = fp.add_run()
    r.font.size = Pt(9.5)
    _field(r, "PAGE")


def cover_border(doc, color=ACCENT_HEX):
    """Double-line page border on the first page only (classic report cover)."""
    sect_pr = doc.sections[0]._sectPr
    b = OxmlElement("w:pgBorders")
    b.set(qn("w:offsetFrom"), "page")
    b.set(qn("w:display"), "firstPage")
    for edge in ("top", "left", "bottom", "right"):
        e = OxmlElement(f"w:{edge}")
        for k, v in (("w:val", "thinThickSmallGap"), ("w:sz", "18"), ("w:space", "24"), ("w:color", color)):
            e.set(qn(k), v)
        b.append(e)
    # pgBorders must come after pgMar/pgSz in sectPr; insert before cols if present
    cols = sect_pr.find(qn("w:cols"))
    if cols is not None:
        cols.addprevious(b)
    else:
        sect_pr.append(b)


def band(doc, text: str, fill=ACCENT_HEX, size=10.5):
    """Full-width coloured band with white spaced capitals."""
    t = doc.add_table(rows=1, cols=1)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    c = t.rows[0].cells[0]
    c.width = Cm(TEXT_W_CM)
    _shade(c, fill)
    p = c.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(5)
    p.paragraph_format.space_after = Pt(5)
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(size)
    r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    rpr = r._r.get_or_add_rPr()
    sp = OxmlElement("w:spacing")
    sp.set(qn("w:val"), "24")  # letter-spacing (twentieths of a point)
    rpr.append(sp)
    pr = t._tbl.tblPr
    bd = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "nil")
        bd.append(e)
    pr.append(bd)


def rule(doc, color=ACCENT_HEX, size=12, after=6):
    """Horizontal rule as a paragraph bottom border."""
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(after)
    pbdr = OxmlElement("w:pBdr")
    bot = OxmlElement("w:bottom")
    for k, v in (("w:val", "single"), ("w:sz", str(size)), ("w:space", "1"), ("w:color", color)):
        bot.set(qn(k), v)
    pbdr.append(bot)
    p._p.get_or_add_pPr().append(pbdr)
    return p


def front_heading(doc, text: str):
    """Looks like Heading 1 but stays out of the table of contents."""
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(18)
    p.paragraph_format.space_after = Pt(10)
    add_runs(p, text, size=16, bold=True, color=ACCENT)
    return p


def page_break(doc):
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def callout(doc, title: str, text: str, fill=CALLOUT_FILL, edge=ACCENT_HEX):
    """Shaded single-cell box for key findings."""
    t = doc.add_table(rows=1, cols=1)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    c = t.rows[0].cells[0]
    c.width = Cm(TEXT_W_CM - 0.4)
    _shade(c, fill)
    pr = t._tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for edge_name in ("top", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge_name}")
        e.set(qn("w:val"), "nil")
        b.append(e)
    left = OxmlElement("w:left")
    for k, v in (("w:val", "single"), ("w:sz", "24"), ("w:color", edge)):
        left.set(qn(k), v)
    b.append(left)
    pr.append(b)
    p = c.paragraphs[0]
    p.paragraph_format.space_before = Pt(3)
    add_runs(p, title, bold=True, size=10.5, color=ACCENT)
    q = c.add_paragraph()
    q.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    q.paragraph_format.space_after = Pt(4)
    add_runs(q, text, size=10.5)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


__all__ = ["new_document", "para", "add_runs", "Numbering", "caption", "figure", "table", "equation",
           "bullets", "toc", "header_footer", "page_break", "callout", "front_heading", "cover_border",
           "band", "rule", "ACCENT_HEX", "WD_SECTION", "Cm", "Pt",
           "ACCENT", "MUTED", "WD_ALIGN_PARAGRAPH"]
