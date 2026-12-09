"""Thư viện dựng tài liệu Word theo định dạng của bài mẫu (Times New Roman 13, lề 3/2 cm, hình/bảng có chú thích)."""
import copy
import re
import subprocess
import tempfile
import zipfile
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor, Emu
from lxml import etree

FONT = "Times New Roman"
CAP_COLOR = RGBColor(0x44, 0x54, 0x6A)
TEXT_W = 16.0  # cm, chiều rộng vùng chữ


def _set_font(style_or_run, name=FONT, size=None, bold=None, italic=None, color=None):
    f = style_or_run.font
    f.name = name
    rpr = style_or_run.element.get_or_add_rPr() if hasattr(style_or_run.element, "get_or_add_rPr") else None
    if rpr is not None:
        rf = rpr.find(qn("w:rFonts"))
        if rf is None:
            rf = OxmlElement("w:rFonts")
            rpr.insert(0, rf)
        for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            rf.set(qn(a), name)
        for a in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
            if rf.get(qn(a)) is not None:
                del rf.attrib[qn(a)]
    if size:
        f.size = Pt(size)
    if bold is not None:
        f.bold = bold
    if italic is not None:
        f.italic = italic
    if color is not None:
        f.color.rgb = color


_OMML_CACHE = {}


def omml(latex):
    """Chuyển công thức LaTeX thành OMML (phương trình gốc của Word) bằng pandoc."""
    if latex in _OMML_CACHE:
        return copy.deepcopy(_OMML_CACHE[latex])
    with tempfile.TemporaryDirectory() as td:
        md = Path(td) / "e.md"
        md.write_text("$$" + latex + "$$\n", encoding="utf-8")
        out = Path(td) / "e.docx"
        subprocess.run(["pandoc", str(md), "-o", str(out)], check=True)
        xml = zipfile.ZipFile(out).read("word/document.xml")
    root = etree.fromstring(xml)
    ns = {"m": "http://schemas.openxmlformats.org/officeDocument/2006/math"}
    el = root.find(".//m:oMathPara", ns)
    _OMML_CACHE[latex] = el
    return copy.deepcopy(el)


class Builder:
    def __init__(self, labels=None, pages=None, toc=None):
        self.doc = Document()
        self.labels = labels if labels is not None else {}
        self.pages = pages or {}
        self.toc_prev = toc or []
        self.toc = []  # (level, text)
        self.figs = []  # (n, caption)
        self.tabs = []
        self.fig_n = 0
        self.tab_n = 0
        self.new_labels = {}
        self._setup()

    # ------------------------------------------------------------------ cấu hình
    def _setup(self):
        d = self.doc
        s = d.sections[0]
        s.page_width, s.page_height = Cm(21.0), Cm(29.7)
        s.left_margin, s.right_margin = Cm(3.0), Cm(2.0)
        s.top_margin, s.bottom_margin = Cm(2.5), Cm(2.2)
        s.footer_distance = Cm(1.1)
        st = d.styles
        n = st["Normal"]
        _set_font(n, size=13)
        pf = n.paragraph_format
        pf.line_spacing = 1.3
        pf.space_after = Pt(6)
        pf.space_before = Pt(0)
        pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        for name, size, bold, italic, left, before, after in (
            ("Heading 1", 13, True, False, 0, 14, 6),
            ("Heading 2", 13, True, True, 0, 10, 6),
            ("Heading 3", 13, False, True, 0.63, 8, 4),
        ):
            h = st[name]
            _set_font(h, size=size, bold=bold, italic=italic, color=RGBColor(0, 0, 0))
            h.paragraph_format.left_indent = Cm(left)
            h.paragraph_format.space_before = Pt(before)
            h.paragraph_format.space_after = Pt(after)
            h.paragraph_format.keep_with_next = True
            h.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
            h.paragraph_format.line_spacing = 1.2
        lb = st["List Bullet"]
        _set_font(lb, size=13)
        lb.paragraph_format.left_indent = Cm(1.9)
        lb.paragraph_format.first_line_indent = Cm(-0.63)
        lb.paragraph_format.space_after = Pt(3)
        lb.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        # số trang chân trang, trang bìa không có số
        sect = s._sectPr
        tp = OxmlElement("w:titlePg")
        sect.append(tp)
        fp = s.footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        self._field(fp, "PAGE", size=12)

    def _field(self, par, instr, size=12):
        r = par.add_run()
        _set_font(r, size=size)
        for t, txt in (("begin", None), (None, instr), ("separate", None), ("t", "1"), ("end", None)):
            if t in ("begin", "separate", "end"):
                e = OxmlElement("w:fldChar")
                e.set(qn("w:fldCharType"), t)
                r._r.append(e)
            elif t is None:
                e = OxmlElement("w:instrText")
                e.set(qn("xml:space"), "preserve")
                e.text = f" {txt} "
                r._r.append(e)
            else:
                e = OxmlElement("w:t")
                e.text = txt
                r._r.append(e)

    # ------------------------------------------------------------------ văn bản
    TOKEN = re.compile(r"(\*\*.+?\*\*|__.+?__|\^\[.+?\]\^|~.+?~)")

    def runs(self, par, text, size=None, italic=None, bold=None, color=None):
        for part in self.TOKEN.split(text):
            if not part:
                continue
            kw = dict(size=size, italic=italic, bold=bold, color=color)
            if part.startswith("**"):
                part, kw["bold"] = part[2:-2], True
            elif part.startswith("__"):
                part, kw["italic"] = part[2:-2], True
            elif part.startswith("^["):
                part = "[" + part[2:-2] + "]"
                r = par.add_run(part)
                _set_font(r, size=size, italic=italic, bold=bold, color=color)
                r.font.superscript = True
                continue
            elif part.startswith("~"):
                part = part[1:-1]
                r = par.add_run(part)
                _set_font(r, size=size, italic=italic, bold=bold, color=color)
                r.font.subscript = True
                continue
            r = par.add_run(part)
            _set_font(r, size=kw["size"], italic=kw["italic"], bold=kw["bold"], color=kw["color"])
        return par

    def p(self, text, indent=True, align=None, keep_next=False, space_after=None, size=None, left=None):
        par = self.doc.add_paragraph()
        if indent:
            par.paragraph_format.first_line_indent = Cm(1.27)
        if left is not None:
            par.paragraph_format.left_indent = Cm(left)
        if align is not None:
            par.alignment = align
        if keep_next:
            par.paragraph_format.keep_with_next = True
        if space_after is not None:
            par.paragraph_format.space_after = Pt(space_after)
        self.runs(par, text, size=size)
        return par

    def lead(self, text):
        """Dòng dẫn (thụt 1,27 cm, không thụt dòng đầu)."""
        return self.p(text, indent=False, left=1.27, keep_next=True)

    def bul(self, text):
        par = self.doc.add_paragraph(style="List Bullet")
        self.runs(par, text)
        return par

    def h(self, level, text):
        par = self.doc.add_heading(level=level)
        r = par.add_run(text)
        _set_font(r, size=13, bold=(level < 3), italic=(level >= 2), color=RGBColor(0, 0, 0))
        self.toc.append((level, text))
        return par

    def sub(self, text):
        """Tiêu đề nhỏ không vào mục lục (ví dụ: a. Tiền xử lý)."""
        par = self.doc.add_paragraph()
        par.paragraph_format.left_indent = Cm(1.27)
        par.paragraph_format.keep_with_next = True
        par.paragraph_format.space_before = Pt(6)
        self.runs(par, text, italic=True)
        return par

    def eq(self, latex):
        par = self.doc.add_paragraph()
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        par.paragraph_format.space_after = Pt(6)
        par.paragraph_format.line_spacing = 1.0
        par._p.append(omml(latex))
        return par

    def pagebreak(self):
        from docx.enum.text import WD_BREAK

        par = self.doc.add_paragraph()
        par.paragraph_format.space_after = Pt(0)
        par.add_run().add_break(WD_BREAK.PAGE)

    # ------------------------------------------------------------------ hình, bảng
    def ref(self, label):
        return self.labels.get(label, "?")

    def caption(self, kind, n, text, keep_next=False):
        par = self.doc.add_paragraph()
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        par.paragraph_format.space_after = Pt(10)
        par.paragraph_format.space_before = Pt(2)
        par.paragraph_format.keep_with_next = keep_next
        par.paragraph_format.line_spacing = 1.1
        r = par.add_run(f"{kind} {n}: ")
        _set_font(r, size=12, italic=True, color=CAP_COLOR)
        self.runs(par, text, size=12, italic=True, color=CAP_COLOR)
        return par

    def fig(self, path, caption, label=None, width=15.0, max_h=None):
        self.fig_n += 1
        n = self.fig_n
        if label:
            self.new_labels[label] = n
        from PIL import Image

        w, h = Image.open(path).size
        wcm = width
        if max_h and wcm * h / w > max_h:
            wcm = max_h * w / h
        par = self.doc.add_paragraph()
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        par.paragraph_format.keep_with_next = True
        par.paragraph_format.space_after = Pt(2)
        par.paragraph_format.space_before = Pt(4)
        par.paragraph_format.line_spacing = 1.0
        par.add_run().add_picture(str(path), width=Cm(wcm))
        self.caption("Hình", n, caption)
        self.figs.append((n, re.sub(r"\^\[(.+?)\]\^", r"[\1]", caption)))
        return n

    def table(self, header, rows, widths, caption, label=None, align=None, bold_cells=(), size=11.5, first_left=True):
        self.tab_n += 1
        n = self.tab_n
        if label:
            self.new_labels[label] = n
        self.caption("Bảng", n, caption, keep_next=True)
        self.tabs.append((n, re.sub(r"\^\[(.+?)\]\^", r"[\1]", caption)))
        t = self.doc.add_table(rows=1 + len(rows), cols=len(header))
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        tblPr = t._tbl.tblPr
        borders = parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            + "".join(f'<w:{b} w:val="single" w:sz="4" w:space="0" w:color="7F7F7F"/>' for b in ("top", "left", "bottom", "right", "insideH", "insideV"))
            + "</w:tblBorders>"
        )
        tblPr.append(borders)
        mar = parse_xml(f'<w:tblCellMar {nsdecls("w")}><w:top w:w="40" w:type="dxa"/><w:left w:w="80" w:type="dxa"/><w:bottom w:w="40" w:type="dxa"/><w:right w:w="80" w:type="dxa"/></w:tblCellMar>')
        tblPr.append(mar)
        align = align or (["left"] + ["center"] * (len(header) - 1))
        amap = {"left": WD_ALIGN_PARAGRAPH.LEFT, "center": WD_ALIGN_PARAGRAPH.CENTER, "right": WD_ALIGN_PARAGRAPH.RIGHT}
        for ri, row in enumerate([header] + rows):
            tr = t.rows[ri]
            trPr = tr._tr.get_or_add_trPr()
            cs = OxmlElement("w:cantSplit")
            trPr.append(cs)
            if ri == 0:
                th = OxmlElement("w:tblHeader")
                trPr.append(th)
            for ci, val in enumerate(row):
                c = tr.cells[ci]
                c.width = Cm(widths[ci])
                par = c.paragraphs[0]
                par.paragraph_format.space_after = Pt(0)
                par.paragraph_format.line_spacing = 1.1
                par.paragraph_format.first_line_indent = Cm(0)
                par.alignment = amap[align[ci]] if ri else WD_ALIGN_PARAGRAPH.CENTER
                b = ri == 0 or (ri, ci) in bold_cells
                self.runs(par, str(val), size=size, bold=b if b else None)
                if ri == 0:
                    tcPr = c._tc.get_or_add_tcPr()
                    tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="D9E2F3"/>'))
                c.vertical_alignment = 1
            if ri < len(rows):
                for c in tr.cells:
                    for par in c.paragraphs:
                        par.paragraph_format.keep_with_next = True
        sp = self.doc.add_paragraph()
        sp.paragraph_format.space_after = Pt(4)
        sp.paragraph_format.line_spacing = 0.6
        return n

    # ------------------------------------------------------------------ bìa
    def anchor_background(self, par, path):
        """Ảnh khung viền nằm sau chữ, phủ kín trang A4."""
        run = par.add_run()
        run.add_picture(str(path), width=Cm(21.0), height=Cm(29.7))
        inline = run._r.find(".//" + qn("wp:inline"))
        graphic = inline.find(qn("a:graphic"))
        docpr = inline.find(qn("wp:docPr"))
        cx, cy = Cm(21.0), Cm(29.7)
        anchor = parse_xml(
            f'<wp:anchor {nsdecls("wp", "a")} distT="0" distB="0" distL="0" distR="0" simplePos="0" relativeHeight="0" behindDoc="1" locked="0" layoutInCell="1" allowOverlap="1">'
            '<wp:simplePos x="0" y="0"/>'
            '<wp:positionH relativeFrom="page"><wp:posOffset>0</wp:posOffset></wp:positionH>'
            '<wp:positionV relativeFrom="page"><wp:posOffset>0</wp:posOffset></wp:positionV>'
            f'<wp:extent cx="{int(cx)}" cy="{int(cy)}"/><wp:effectExtent l="0" t="0" r="0" b="0"/><wp:wrapNone/></wp:anchor>'
        )
        anchor.append(copy.deepcopy(docpr))
        anchor.append(parse_xml(f'<wp:cNvGraphicFramePr {nsdecls("wp")}/>'))
        anchor.append(copy.deepcopy(graphic))
        inline.getparent().replace(inline, anchor)

    # ------------------------------------------------------------------ mục lục
    def toc_line(self, text, page, level, bold=False, italic=False):
        par = self.doc.add_paragraph()
        pf = par.paragraph_format
        pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pf.left_indent = Cm(0.65 * (level - 1))
        pf.space_after = Pt(1.5)
        pf.line_spacing = 1.15
        pf.tab_stops.add_tab_stop(Cm(TEXT_W), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        r = par.add_run(f"{text}\t{page}")
        _set_font(r, size=12.5, bold=bold, italic=italic)
        return par

    def title_center(self, text, size=16):
        par = self.doc.add_paragraph()
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        par.paragraph_format.space_after = Pt(8)
        par.paragraph_format.keep_with_next = True
        r = par.add_run(text)
        _set_font(r, size=size, bold=True)
        return par

    def save(self, path):
        self.doc.save(str(path))
