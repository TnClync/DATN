#!/usr/bin/env python
"""Convert docs/Bao_cao_day_du.md -> docs/Bao_cao_TDTU.docx matching TDTU template format.

Uses docs/TemplateBaoCaoMonHoc_KhoaCNTT.dotx.docx as base for styles/numbering/theme.
Builds title pages, front matter, and body with section breaks and page numbering.
"""
import re
import sys
import os
import zipfile
from pathlib import Path

from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("docs/Bao_cao_day_du.md")
DST = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("docs/Bao_cao_TDTU.docx")
TEMPLATE = Path("docs/assets/TemplateBaoCaoMonHoc_KhoaCNTT.dotx.docx")
TEMPLATE_DOCX = Path("/tmp/opencode/template.docx")

os.makedirs("/tmp/opencode", exist_ok=True)
with zipfile.ZipFile(str(TEMPLATE)) as zin, zipfile.ZipFile(str(TEMPLATE_DOCX), "w", zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        data = zin.read(item.filename)
        if item.filename == "[Content_Types].xml":
            data = data.decode("utf-8").replace(
                "application/vnd.openxmlformats-officedocument.wordprocessingml.template.main+xml",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml",
            ).encode("utf-8")
        zout.writestr(item, data)

doc = Document(str(TEMPLATE_DOCX))

# Clear body but keep sectPr
body = doc.element.body
sectPr = body.find(qn("w:sectPr"))
for child in list(body):
    if child is not sectPr:
        body.remove(child)

# ---------- helpers ----------
def S(name):
    try:
        return doc.styles[name]
    except KeyError:
        return doc.styles["Normal"]

BODY = "Nội dung văn bản"
TABLE_S = "Bảng biểu - nội dung"
TITLE_S = "Tiêu đề các trang mở đầu"


def set_run_font(r, font="Times New Roman", size=None, bold=None, italic=None, color=None):
    r.font.name = font
    rPr = r._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    for k in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rFonts.set(qn(k), font)
    if size is not None:
        r.font.size = Pt(size)
    if bold is not None:
        r.bold = bold
    if italic is not None:
        r.italic = italic
    if color is not None:
        r.font.color.rgb = color


def add_runs(paragraph, text, base_size=None, base_bold=False, font="Times New Roman"):
    TOKEN_RE = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`)")
    for part in TOKEN_RE.split(text):
        if not part:
            continue
        bold = base_bold
        content = part
        if part.startswith("**") and part.endswith("**"):
            bold = True
            content = part[2:-2]
        elif part.startswith("`") and part.endswith("`"):
            content = part[1:-1]
        r = paragraph.add_run(content)
        set_run_font(r, font=font, size=base_size, bold=bold)


def clear_para(p):
    for c in list(p._element):
        if c.tag != qn("w:pPr"):
            p._element.remove(c)


def add_image(path, width_cm=16.0):
    pth = Path(path)
    if not pth.is_absolute():
        pth = SRC.parent / pth
    if pth.exists():
        pic_para = doc.add_paragraph(style="Body Text")
        pic_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pic_para.paragraph_format.space_before = Pt(0)
        pic_para.paragraph_format.space_after = Pt(0)
        pic_para.paragraph_format.first_line_indent = Cm(0)
        run = pic_para.add_run()
        run.add_picture(str(pth), width=Cm(width_cm))
        return pic_para
    print("WARNING: missing image", pth)
    return None


def add_page_field(paragraph):
    fld1 = OxmlElement("w:fldChar"); fld1.set(qn("w:fldCharType"), "begin")
    it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = " PAGE   \\* MERGEFORMAT "
    fld2 = OxmlElement("w:fldChar"); fld2.set(qn("w:fldCharType"), "separate")
    t = OxmlElement("w:t"); t.text = "1"
    fld3 = OxmlElement("w:fldChar"); fld3.set(qn("w:fldCharType"), "end")
    r = paragraph.add_run()
    set_run_font(r, size=10)
    r._r.extend([fld1, it, fld2, t, fld3])


def set_sect_props(sectPr_el, pg_fmt=None, pg_start=None, title_pg=False):
    pgSz = sectPr_el.find(qn("w:pgSz"))
    if pgSz is None:
        pgSz = OxmlElement("w:pgSz"); sectPr_el.append(pgSz)
    pgSz.set(qn("w:w"), "11906"); pgSz.set(qn("w:h"), "16838")
    pgMar = sectPr_el.find(qn("w:pgMar"))
    if pgMar is None:
        pgMar = OxmlElement("w:pgMar"); sectPr_el.append(pgMar)
    for k, v in [("w:top", "1985"), ("w:right", "1134"), ("w:bottom", "1701"), ("w:left", "1985"), ("w:header", "720"), ("w:footer", "720"), ("w:gutter", "0")]:
        pgMar.set(qn(k), v)
    # pgNumType
    for old in sectPr_el.findall(qn("w:pgNumType")):
        sectPr_el.remove(old)
    if pg_fmt is not None or pg_start is not None:
        pg = OxmlElement("w:pgNumType")
        if pg_fmt is not None:
            pg.set(qn("w:fmt"), pg_fmt)
        if pg_start is not None:
            pg.set(qn("w:start"), str(pg_start))
        sectPr_el.append(pg)
    # titlePg
    for old in sectPr_el.findall(qn("w:titlePg")):
        sectPr_el.remove(old)
    if title_pg:
        sectPr_el.append(OxmlElement("w:titlePg"))


def insert_sect_break_para(pg_fmt=None, pg_start=None):
    """Paragraph that ends current section with given properties."""
    p = doc.add_paragraph()
    pPr = p._element.get_or_add_pPr()
    sp = OxmlElement("w:sectPr")
    set_sect_props(sp, pg_fmt=pg_fmt, pg_start=pg_start)
    pPr.append(sp)
    return p


def setup_section_headers():
    sections = list(doc.sections)
    # 0: title pages (no page number)
    # 1: front matter (roman)
    # 2: body (decimal)
    for idx, sec in enumerate(sections):
        try:
            hdr = sec.header
            hdr.is_linked_to_previous = False
            p = hdr.paragraphs[0] if hdr.paragraphs else hdr.add_paragraph()
            clear_para(p)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            if idx >= 1:  # front matter and body
                add_page_field(p)
        except Exception as e:
            print("WARN header", idx, e)


# ---------- Title pages ----------
def para_center(text, bold=True, size=14, spb=None, spa=None, line=None, style=None):
    p = doc.add_paragraph(style=style)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if text:
        r = p.add_run(text)
        set_run_font(r, size=size, bold=bold)
    pf = p.paragraph_format
    if spb is not None: pf.space_before = Pt(spb)
    if spa is not None: pf.space_after = Pt(spa)
    if line is not None: pf.line_spacing = line
    return p


def write_title_page(cover=1):
    para_center("VIETNAM GENERAL CONFEDERATION OF LABOUR", bold=False, size=14, spb=4.55)
    para_center("TON DUC THANG UNIVERSITY", bold=True, size=14, spb=0.15)
    para_center("FACULTY OF INFORMATION TECHNOLOGY", bold=True, size=14, spb=0.2)

    p = doc.add_paragraph(style="Body Text")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0.35)

    logo = Path("docs/assets/tdtu_logo.png")
    if not logo.exists():
        logo = SRC.parent / "tdtu_logo.png"
    if logo.exists():
        pic = doc.add_paragraph(style="Body Text")
        pic.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pic.paragraph_format.space_before = Pt(0)
        pic.paragraph_format.space_after = Pt(0)
        pic.add_run().add_picture(str(logo), width=Cm(4.13))

    for _ in range(3):
        doc.add_paragraph(style="Body Text")

    for name in ["[STUDENT NAME 1] - [STUDENT ID]", "[STUDENT NAME 2] - [STUDENT ID]"]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(name)
        set_run_font(r, size=14, bold=True)

    for _ in range(3):
        doc.add_paragraph(style="Body Text")

    para_center("DEEP HYBRID RECOMMENDER FOR AMAZON PRODUCT RECOMMENDATION", bold=True, size=24 if cover == 1 else 22, line=1.38)
    p = doc.add_paragraph(style="Body Text")

    para_center("GRADUATION THESIS REPORT", bold=True, size=22, line=1.38)

    if cover == 2:
        for _ in range(2):
            doc.add_paragraph(style="Body Text")
        para_center("Supervisor", bold=False, size=14)
        p = doc.add_paragraph(style="Body Text")
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run("[Supervisor Name], PhD")
        set_run_font(r, size=14, bold=True)

    for _ in range(4):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0.5)
    r = p.add_run("HO CHI MINH CITY, YEAR …")
    set_run_font(r, size=14, bold=True)


# ---------- Front matter ----------
def fm_title(text, size=16):
    """Front matter section title (centered, bold)."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text)
    set_run_font(r, size=size, bold=True)
    return p


def fm_para(text, align=WD_ALIGN_PARAGRAPH.JUSTIFY, size=13, bold=False, right=False, indent=None):
    p = doc.add_paragraph(style=BODY)
    if text:
        add_runs(p, text, base_size=size, base_bold=bold)
    if align is not None:
        p.alignment = align
    if right:
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    pf = p.paragraph_format
    pf.line_spacing = 1.5
    if indent is not None:
        pf.first_line_indent = Cm(indent)
    else:
        pf.first_line_indent = Cm(0) if (right or align == WD_ALIGN_PARAGRAPH.CENTER) else Cm(1.0)
    return p


def _add_toc_entry(text, level):
    level = min(max(level, 1), 3)
    style_name = f"toc {level}"
    try:
        p = doc.add_paragraph(style=style_name)
    except Exception:
        p = doc.add_paragraph(style=BODY)
    pf = p.paragraph_format
    pf.first_line_indent = Cm(0)
    pf.left_indent = Cm(0 if level == 1 else 1.0 if level == 2 else 2.0)
    pf.space_before = Pt(8) if level == 1 else Pt(0)
    pf.space_after = Pt(4)
    pf.line_spacing = 1.5
    r = p.add_run(text)
    set_run_font(r, size=13)


def _add_list_entry(text):
    try:
        p = doc.add_paragraph(style="table of figures")
    except Exception:
        p = doc.add_paragraph(style=BODY)
    pf = p.paragraph_format
    pf.first_line_indent = Cm(0)
    pf.left_indent = Cm(0)
    pf.space_before = Pt(0)
    pf.space_after = Pt(6)
    pf.line_spacing = 1.5
    r = p.add_run(text)
    set_run_font(r, size=13)


def write_front_matter(toc_items=None, figures=None, tables=None):
    toc_items = toc_items or []
    figures = figures or []
    tables = tables or []

    # ACKNOWLEDGMENTS
    fm_title("ACKNOWLEDGMENTS")
    fm_para("")
    fm_para("We would like to express our sincere gratitude to our supervisor, instructors, and all those who supported and guided us throughout the completion of this thesis. ....................................................................................................................................................................................................................................................................................................................................................................................................................")
    fm_para("")
    fm_para("Ho Chi Minh City, date ... month ... year 20..", align=WD_ALIGN_PARAGRAPH.CENTER, indent=0)
    fm_para("Authors", align=WD_ALIGN_PARAGRAPH.CENTER, indent=0)
    fm_para("(Signature and full name)", align=WD_ALIGN_PARAGRAPH.CENTER, indent=0)

    # DECLARATION
    doc.add_page_break()
    fm_title("WORK COMPLETED AT TON DUC THANG UNIVERSITY")
    fm_para("I hereby declare that this is my own research work conducted under the scientific guidance of [Supervisor Name], PhD. The research content and results presented in this thesis are truthful and accurate. Where comments, evaluations, or data from other authors or organizations are used, proper citations and source acknowledgments are provided.")
    fm_para("If any fraud is discovered, I take full responsibility for the content of this thesis. Ton Duc Thang University is not responsible for any copyright or intellectual property violations related to this work.")
    fm_para("Ho Chi Minh City, date ... month ... year 20..", align=WD_ALIGN_PARAGRAPH.JUSTIFY, indent=0)
    fm_para("Author", align=WD_ALIGN_PARAGRAPH.CENTER, indent=0)
    fm_para("(Signature and full name)", align=WD_ALIGN_PARAGRAPH.CENTER, indent=0)

    # ABSTRACT
    doc.add_page_break()
    fm_title("THESIS TITLE")
    fm_title("ABSTRACT")
    fm_para("")
    fm_para("This thesis builds a Deep Hybrid Recommender for Amazon product recommendation using implicit feedback. The system combines four signal branches (ALS, BPR, LightGCN, SBERT) through two fusion architectures: Early Fusion V3 (main deployment model, Recall@10 = 0.9004) and RGH v4 (research architecture, HR@10 = 0.7983 vs. LightGCN 0.7415). Results are validated with bootstrap CI95, Wilcoxon signed-rank, and McNemar exact tests per user. The report clearly states the limitations of sampled metrics and CF coverage (62.29% of users).")

    # TABLE OF CONTENTS
    doc.add_page_break()
    p = doc.add_paragraph(style=BODY)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format
    pf.first_line_indent = Cm(0)
    pf.space_before = Pt(0)
    pf.space_after = Pt(12)
    pf.line_spacing = 1.5
    r = p.add_run("TABLE OF CONTENTS")
    set_run_font(r, size=14, bold=True)
    if toc_items:
        for level, text in toc_items:
            _add_toc_entry(text, level)
    else:
        p = doc.add_paragraph(style=BODY)
        p.paragraph_format.first_line_indent = Cm(0)
        r = p.add_run("(No entries)")
        set_run_font(r, size=13)

    # LIST OF FIGURES
    dm_heading("LIST OF FIGURES", new_page=True)
    if figures:
        for text in figures:
            _add_list_entry(text)
    else:
        p = doc.add_paragraph(style=BODY)
        p.paragraph_format.first_line_indent = Cm(0)
        r = p.add_run("(No figures)")
        set_run_font(r, size=13)

    # LIST OF TABLES
    dm_heading("LIST OF TABLES", new_page=True)
    if tables:
        for text in tables:
            _add_list_entry(text)
    else:
        p = doc.add_paragraph(style=BODY)
        p.paragraph_format.first_line_indent = Cm(0)
        r = p.add_run("(No tables)")
        set_run_font(r, size=13)

    # LIST OF ABBREVIATIONS
    dm_heading("LIST OF ABBREVIATIONS", new_page=True)
    doc.add_paragraph()
    abbrevs = [
        ("ALS", "Alternating Least Squares"),
        ("BPR", "Bayesian Personalized Ranking"),
        ("LightGCN", "Light Graph Convolution Network"),
        ("SBERT", "Sentence-BERT"),
        ("BLaIR", "Benchmark LLMs as semantic encoders"),
        ("RGH", "CF-Anchored Residual Gated Hybrid"),
        ("DCN-V2", "Deep & Cross Network V2"),
        ("HR@K", "Hit Rate @ K"),
        ("NDCG@K", "Normalized Discounted Cumulative Gain @ K"),
        ("MRR", "Mean Reciprocal Rank"),
        ("CI95", "Confidence Interval 95%"),
        ("FAISS", "Facebook AI Similarity Search"),
    ]
    table = doc.add_table(rows=len(abbrevs), cols=2)
    table.style = "Table Grid"
    for i, (abbr, full) in enumerate(abbrevs):
        c0, c1 = table.cell(i, 0), table.cell(i, 1)
        c0.paragraphs[0].style = S(TABLE_S)
        c1.paragraphs[0].style = S(TABLE_S)
        c0.paragraphs[0].paragraph_format.first_line_indent = Cm(0)
        c1.paragraphs[0].paragraph_format.first_line_indent = Cm(0)
        add_runs(c0.paragraphs[0], abbr, base_size=11, base_bold=True)
        add_runs(c1.paragraphs[0], full, base_size=11)


def dm_heading(text, new_page=False):
    """DANH MỤC ... headings: Heading 1 centered, numbering suppressed."""
    if new_page:
        doc.add_page_break()
    p = doc.add_paragraph(text, style="Heading 1")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format
    pf.space_before = Pt(12)
    pf.space_after = Pt(6)
    pf.line_spacing = 1.5
    pPr = p._element.get_or_add_pPr()
    # remove existing numPr if any then add numId 0
    for old in pPr.findall(qn("w:numPr")):
        pPr.remove(old)
    numPr = OxmlElement("w:numPr")
    ilvl = OxmlElement("w:ilvl"); ilvl.set(qn("w:val"), "0")
    numId = OxmlElement("w:numId"); numId.set(qn("w:val"), "0")
    numPr.append(ilvl); numPr.append(numId)
    pPr.append(numPr)
    return p


def collect_doc_items(md_path):
    """Collect TOC headings, figure captions, and labeled table entries from markdown."""
    lines = md_path.read_text(encoding="utf-8").splitlines()
    start = 0
    for idx, line in enumerate(lines):
        s = line.strip()
        if re.match(r'^#\s+CHAPTER\s+1\b', s, re.IGNORECASE) or re.match(r'^#\s+CHƯƠNG\s+1\b', s, re.IGNORECASE):
            start = idx
            break
    toc = []
    figures = []
    tables = []
    in_code = False
    for line in lines[start:]:
        s = line.strip()
        if s.startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        # figure captions: *Figure X — ...*
        if s.startswith("*Figure ") and s.endswith("*") and len(s) > 3:
            figures.append(s[1:-1].strip())
            continue
        m = re.match(r"^(#{1,4})\s+(.*)$", s)
        if not m:
            continue
        level = len(m.group(1))
        raw = m.group(2).strip()
        up = raw.upper()
        if level == 1 and ("BÁO CÁO CHI TIẾT" in raw or "ĐỒ ÁN TỐT NGHIỆP" in raw or "GRADUATION THESIS" in up or "DETAILED REPORT" in up):
            continue

        disp_level = level
        disp_text = strip_md_number(raw)
        if level == 1:
            is_appendix = bool(re.match(r'^(?:PHỤ LỤC|APPENDIX)\b', raw, re.IGNORECASE))
            is_reference = up.startswith('TÀI LIỆU THAM KHẢO') or up.startswith('REFERENCES')
            is_subnumbered = bool(re.match(r'^\d+\.\s+', raw))
            is_defense_title = up.startswith('KỊCH BẢN BẢO VỆ') or up.startswith('DEFENSE SCRIPT')
            is_chapter = bool(re.match(r'^(?:CHƯƠNG|CHAPTER)\s+\d+\b', raw, re.IGNORECASE))
            if is_subnumbered:
                disp_level = 2
                disp_text = re.sub(r'^\d+\.\s+', '', raw).strip()
            elif is_defense_title:
                disp_level = 2
                disp_text = strip_md_number(raw)
            elif is_chapter or is_appendix or is_reference:
                disp_level = 1
                disp_text = raw
            else:
                disp_level = 1
                disp_text = strip_md_number(raw)
        toc.append((disp_level, disp_text))

        # identifiable table labels: numbered "Table ..." headings or appendix A.1/A.2 sections
        if re.search(r'\bTable\s+\d', raw, re.IGNORECASE):
            tables.append(disp_text)
        elif re.match(r'^A\.\d\b', raw):
            tables.append(raw)

    def dedupe(seq):
        seen = set()
        out = []
        for x in seq:
            if x in seen:
                continue
            seen.add(x)
            out.append(x)
        return out

    return toc, dedupe(figures), dedupe(tables)


# ---------- Body markdown ----------
def strip_md_number(text):
    t = text.strip()
    t = re.sub(r'^(?:CHƯƠNG|CHAPTER)\s+\d+\s*[—–\-:]\s*', '', t, flags=re.IGNORECASE)
    t = re.sub(r'^\d+\.\d+\.\d+\.\d+\s+', '', t)
    t = re.sub(r'^\d+\.\d+\.\d+\s+', '', t)
    t = re.sub(r'^\d+\.\d+\s+', '', t)
    t = re.sub(r'^\d+\.\s+', '', t)
    return t.strip()


def add_heading_body(text, level, raw_text=None, is_first_body_h1=False):
    raw = (raw_text or text).strip()
    t = strip_md_number(text)
    if level == 1:
        # Appendices / references / special unnumbered top-level headings
        is_appendix = bool(re.match(r'^(?:PHỤ LỤC|APPENDIX)\b', raw, re.IGNORECASE))
        up = raw.upper()
        is_reference = up.startswith('TÀI LIỆU THAM KHẢO') or up.startswith('REFERENCES')
        # Sub-sections inside Appendix H mis-leveled as H1 in markdown (e.g. "0. CORE MESSAGE...", "1. STRUCTURE...")
        is_subnumbered = bool(re.match(r'^\d+\.\s+', raw))
        is_defense_title = up.startswith('KỊCH BẢN BẢO VỆ') or up.startswith('DEFENSE SCRIPT')
        if is_subnumbered:
            t2 = re.sub(r'^\d+\.\s+', '', raw).strip()
            p = doc.add_paragraph(t2, style="Heading 2")
        elif is_defense_title:
            p = doc.add_paragraph(t, style="Heading 2")
        else:
            if not is_first_body_h1:
                doc.add_page_break()
            p = doc.add_paragraph(t, style="Heading 1")
            if is_appendix or is_reference:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                pPr = p._element.get_or_add_pPr()
                for old_np in pPr.findall(qn("w:numPr")):
                    pPr.remove(old_np)
                numPr = OxmlElement("w:numPr")
                ilvl = OxmlElement("w:ilvl"); ilvl.set(qn("w:val"), "0")
                numId = OxmlElement("w:numId"); numId.set(qn("w:val"), "0")
                numPr.append(ilvl); numPr.append(numId)
                pPr.append(numPr)
    elif level == 2:
        p = doc.add_paragraph(t, style="Heading 2")
    elif level == 3:
        p = doc.add_paragraph(t, style="Heading 3")
    else:
        p = doc.add_paragraph(t, style="Heading 4")

    pf = p.paragraph_format
    style_name = p.style.name if p.style else ""
    if style_name == "Heading 1":
        pf.space_before = Pt(0) if not is_first_body_h1 else Pt(12)
        pf.space_after = Pt(12)
    elif style_name == "Heading 2":
        pf.space_before = Pt(12)
        pf.space_after = Pt(6)
    elif style_name == "Heading 3":
        pf.space_before = Pt(10)
        pf.space_after = Pt(4)
    elif style_name == "Heading 4":
        pf.space_before = Pt(8)
        pf.space_after = Pt(4)
    pf.line_spacing = 1.5
    return p


def add_bullet(text):
    p = doc.add_paragraph(style=BODY)
    p.paragraph_format.left_indent = Cm(0.6)
    p.paragraph_format.first_line_indent = Cm(0)
    add_runs(p, "\u2022  " + text, base_size=13)
    return p


def add_number_item(num, text):
    p = doc.add_paragraph(style=BODY)
    p.paragraph_format.left_indent = Cm(0.6)
    p.paragraph_format.first_line_indent = Cm(0)
    r = p.add_run(num + ".  ")
    set_run_font(r, size=13, bold=True)
    add_runs(p, text, base_size=13)
    return p


def render_table(rows):
    if not rows:
        return
    n_cols = max(len(r) for r in rows)
    for row in rows:
        while len(row) < n_cols:
            row.append("")
    table = doc.add_table(rows=len(rows), cols=n_cols)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for ri, row in enumerate(rows):
        for ci, val in enumerate(row[:n_cols]):
            cell = table.cell(ri, ci)
            cell.paragraphs[0].style = S(TABLE_S)
            cell.paragraphs[0].paragraph_format.first_line_indent = Cm(0)
            add_runs(cell.paragraphs[0], val, base_size=11, base_bold=(ri == 0))
            if ri == 0:
                for r in cell.paragraphs[0].runs:
                    r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
                    r.bold = True
                shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:fill"), "0F2B4C")
                cell._tc.get_or_add_tcPr().append(shd)
            elif ri % 2 == 0:
                shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:fill"), "F5F1E6")
                cell._tc.get_or_add_tcPr().append(shd)


def parse_and_write(md_path):
    lines = md_path.read_text(encoding="utf-8").splitlines()
    # skip markdown front matter / cover / executive summary / toc before CHAPTER 1 / CHƯƠNG 1
    start = 0
    for idx, line in enumerate(lines):
        s = line.strip()
        if re.match(r'^#\s+CHAPTER\s+1\b', s, re.IGNORECASE) or re.match(r'^#\s+CHƯƠNG\s+1\b', s, re.IGNORECASE):
            start = idx
            break
    i = start
    in_code = False
    code_buf = []
    table_buf = []
    first_body_h1 = True

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if stripped.startswith("```"):
            if in_code:
                for cl in code_buf:
                    p = doc.add_paragraph(cl if cl else " ", style=BODY)
                    p.paragraph_format.first_line_indent = Cm(0)
                    for r in p.runs:
                        set_run_font(r, font="Consolas", size=9)
                code_buf = []; in_code = False
            else:
                in_code = True
            i += 1; continue

        if in_code:
            code_buf.append(line); i += 1; continue

        if table_buf and not stripped.startswith("|"):
            render_table(table_buf); table_buf = []

        if not stripped:
            i += 1; continue
        if stripped.startswith("<!--"):
            i += 1; continue
        if stripped == "---":
            i += 1; continue

        if stripped.startswith("|"):
            if re.match(r"^\|?\s*:?-{3,}", stripped):
                i += 1; continue
            table_buf.append([c.strip() for c in stripped.strip("|").split("|")])
            i += 1; continue

        m = re.match(r"^!\[[^\]]*\]\(([^)]+)\)$", stripped)
        if m:
            add_image(m.group(1), width_cm=16.0)
            i += 1; continue

        if stripped.startswith("*") and stripped.endswith("*") and not stripped.startswith("**") and len(stripped) > 3:
            p = doc.add_paragraph(stripped[1:-1], style="caption")
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for r in p.runs:
                r.italic = True
                set_run_font(r, size=10, italic=True, color=RGBColor(0x59, 0x5F, 0x6B))
            i += 1; continue

        m = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if m:
            level = len(m.group(1))
            htext = m.group(2)
            # skip duplicate cover title if any
            up = htext.upper()
            if level == 1 and ("BÁO CÁO CHI TIẾT" in htext or "ĐỒ ÁN TỐT NGHIỆP" in htext or "GRADUATION THESIS" in up or "DETAILED REPORT" in up):
                i += 1; continue
            is_real_body_h1 = False
            if level == 1:
                raw = htext.strip()
                upraw = raw.upper()
                is_subnumbered = bool(re.match(r'^\d+\.\s+', raw))
                is_defense_title = upraw.startswith('KỊCH BẢN BẢO VỆ') or upraw.startswith('DEFENSE SCRIPT')
                if not (is_subnumbered or is_defense_title):
                    is_real_body_h1 = True
            add_heading_body(htext, level, raw_text=htext, is_first_body_h1=(is_real_body_h1 and first_body_h1))
            if is_real_body_h1:
                first_body_h1 = False
            i += 1; continue

        if stripped.startswith(">"):
            p = doc.add_paragraph(stripped[1:].strip(), style=BODY)
            p.paragraph_format.left_indent = Cm(0.6)
            p.paragraph_format.first_line_indent = Cm(0)
            for r in p.runs:
                r.italic = True
            i += 1; continue

        m = re.match(r"^[-*]\s+(.*)$", stripped)
        if m:
            add_bullet(m.group(1)); i += 1; continue

        m = re.match(r"^(\d+)\.\s+(.*)$", stripped)
        if m:
            add_number_item(m.group(1), m.group(2)); i += 1; continue

        p = doc.add_paragraph(style=BODY)
        add_runs(p, stripped, base_size=13)
        i += 1

    if table_buf:
        render_table(table_buf)


# ---------- Build ----------
# Collect TOC/figure/table entries from markdown
toc_items, figures, tables = collect_doc_items(SRC)

# Section 0: title pages (no page numbers)
write_title_page(cover=1)
write_title_page(cover=2)
insert_sect_break_para(pg_fmt=None, pg_start=None)

# Section 1: front matter (lowerRoman starting at 1)
write_front_matter(toc_items=toc_items, figures=figures, tables=tables)
insert_sect_break_para(pg_fmt="lowerRoman", pg_start=1)

# Section 2: body (decimal starting at 1) - properties go to body sectPr
body_sectPr = body.find(qn("w:sectPr"))
if body_sectPr is not None:
    set_sect_props(body_sectPr, pg_fmt="decimal", pg_start=1)

parse_and_write(SRC)

# Headers per section
setup_section_headers()

doc.core_properties.title = "Graduation Thesis — Deep Hybrid Recommender"
doc.core_properties.author = "DATN — Deep Hybrid Recommender"
doc.save(str(DST))
print("saved", DST)
