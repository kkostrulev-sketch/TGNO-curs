"""Вспомогательные функции оформления Word-отчёта (python-docx)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Sequence

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

DARK = "1F3864"
ACCENT = "2E75B6"
HEADER_BG = "1F3864"
SUBHEADER_BG = "DCE6F1"
ZEBRA = "F5F8FC"
CODE_BG = "F3F4F6"
QUOTE_BG = "EEF4FB"
MUTED = RGBColor(0x59, 0x59, 0x59)
CONTENT_WIDTH_CM = 17.4


def _rgb(hex_color: str) -> RGBColor:
    return RGBColor.from_string(hex_color)


def set_run_font(run: Any, name: str = "Calibri", size: float | None = None, **kwargs: Any) -> None:
    """Задаёт шрифт запуску, включая rFonts для кириллицы."""
    run.font.name = name
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(attr), name)
    if size is not None:
        run.font.size = Pt(size)
    if kwargs.get("bold") is not None:
        run.bold = bool(kwargs["bold"])
    if kwargs.get("italic") is not None:
        run.italic = bool(kwargs["italic"])
    if kwargs.get("color") is not None:
        run.font.color.rgb = _rgb(str(kwargs["color"]))


def shade_cell(cell: Any, fill: str) -> None:
    """Заливает ячейку таблицы цветом ``fill`` (hex без #)."""
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell: Any, top: int = 50, bottom: int = 50, left: int = 80, right: int = 80) -> None:
    """Задаёт внутренние отступы ячейки в twips."""
    tc_pr = cell._tc.get_or_add_tcPr()
    mar = tc_pr.find(qn("w:tcMar"))
    if mar is None:
        mar = OxmlElement("w:tcMar")
        tc_pr.append(mar)
    for tag, value in (("top", top), ("bottom", bottom), ("start", left), ("end", right)):
        node = mar.find(qn(f"w:{tag}"))
        if node is None:
            node = OxmlElement(f"w:{tag}")
            mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_repeat_header(row: Any) -> None:
    """Повторяет строку-заголовок таблицы на следующей странице."""
    tr_pr = row._tr.get_or_add_trPr()
    node = OxmlElement("w:tblHeader")
    node.set(qn("w:val"), "true")
    tr_pr.append(node)


def set_col_widths(table: Any, widths_cm: Sequence[float]) -> None:
    """Фиксирует ширины колонок таблицы (в сантиметрах)."""
    table.autofit = False
    for row in table.rows:
        for idx, width in enumerate(widths_cm):
            if idx < len(row.cells):
                row.cells[idx].width = Cm(width)


def _add_page_field(paragraph: Any) -> None:
    """Вставляет поле Word ``PAGE`` в параграф."""
    run = paragraph.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = "1"
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_sep)
    run._r.append(text)
    run._r.append(fld_end)


def setup_document() -> Document:
    """Создаёт документ A4 с полями, стилями и колонтитулами."""
    doc = Document()
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.left_margin = Cm(1.7)
    section.right_margin = Cm(1.7)
    section.top_margin = Cm(1.6)
    section.bottom_margin = Cm(1.6)
    section.header_distance = Cm(0.8)
    section.footer_distance = Cm(0.8)
    section.different_first_page_header_footer = True

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = RGBColor(0x1F, 0x1F, 0x1F)
    normal.paragraph_format.space_after = Pt(4)
    normal.paragraph_format.line_spacing = 1.1
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    normal.element.rPr.rFonts.set(qn("w:cs"), "Calibri")

    for name, size, color, before, after in (
        ("Heading 1", 16, DARK, 14, 6),
        ("Heading 2", 12.5, ACCENT, 10, 4),
        ("Heading 3", 11, DARK, 8, 3),
    ):
        style = styles[name]
        style.font.name = "Calibri"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = _rgb(color)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True
        rpr = style.element.get_or_add_rPr()
        rfonts = rpr.find(qn("w:rFonts"))
        if rfonts is None:
            rfonts = OxmlElement("w:rFonts")
            rpr.append(rfonts)
        for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            rfonts.set(qn(attr), "Calibri")

    # Колонтитулы для всех страниц, кроме титульной.
    header_p = section.header.paragraphs[0]
    header_p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    h_run = header_p.add_run("Тикет-Разбор · структурированное извлечение полей из обращений")
    set_run_font(h_run, size=8, color="808080")

    footer_p = section.footer.paragraphs[0]
    footer_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    f_run = footer_p.add_run("Тикет-Разбор · курсовой проект · стр. ")
    set_run_font(f_run, size=8, color="808080")
    _add_page_field(footer_p)
    for run in footer_p.runs:
        set_run_font(run, size=8, color="808080")
    return doc


def h(doc: Document, text: str, level: int = 1) -> Any:
    """Добавляет заголовок."""
    return doc.add_heading(text, level=level)


def p(doc: Document, text: str = "", *, bold: bool = False, italic: bool = False,
      size: float | None = None, color: str | None = None, align: str | None = None,
      space_after: float | None = None) -> Any:
    """Добавляет абзац с простым форматированием."""
    paragraph = doc.add_paragraph()
    if align == "center":
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif align == "right":
        paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    if space_after is not None:
        paragraph.paragraph_format.space_after = Pt(space_after)
    run = paragraph.add_run(text)
    set_run_font(run, size=size, bold=bold, italic=italic, color=color)
    return paragraph


def rich(doc: Document, parts: Iterable[tuple[str, str]], *, style: str | None = None) -> Any:
    """Абзац из фрагментов ``(текст, режим)``: b — жирный, i — курсив, c — код."""
    paragraph = doc.add_paragraph(style=style)
    for text, mode in parts:
        run = paragraph.add_run(text)
        if mode == "c":
            set_run_font(run, name="Consolas", size=9, color="7A2E0E")
        elif mode == "b":
            set_run_font(run, bold=True)
        elif mode == "i":
            set_run_font(run, italic=True)
        else:
            set_run_font(run)
    return paragraph


def bullets(doc: Document, items: Iterable[Any], *, numbered: bool = False) -> None:
    """Маркированный или нумерованный список; элемент — строка или (лид, текст)."""
    for item in items:
        paragraph = doc.add_paragraph(style="List Number" if numbered else "List Bullet")
        paragraph.paragraph_format.space_after = Pt(2)
        if isinstance(item, tuple):
            lead, tail = item
            r1 = paragraph.add_run(lead)
            set_run_font(r1, bold=True)
            r2 = paragraph.add_run(tail)
            set_run_font(r2)
        else:
            set_run_font(paragraph.add_run(str(item)))


def add_table(
    doc: Document,
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
    *,
    widths: Sequence[float] | None = None,
    font_size: float = 8.4,
    header_size: float | None = None,
    align_right_from: int | None = None,
    first_col_bold: bool = False,
    header_bg: str = HEADER_BG,
) -> Any:
    """Добавляет компактную таблицу с заливкой заголовка и зеброй."""
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    header = table.rows[0]
    set_repeat_header(header)
    for idx, title in enumerate(headers):
        cell = header.cells[idx]
        shade_cell(cell, header_bg)
        set_cell_margins(cell)
        cell.text = ""
        paragraph = cell.paragraphs[0]
        paragraph.paragraph_format.space_after = Pt(0)
        if align_right_from is not None and idx >= align_right_from:
            paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        run = paragraph.add_run(str(title))
        set_run_font(run, size=header_size or font_size, bold=True, color="FFFFFF")

    for r_idx, row in enumerate(rows):
        cells = table.add_row().cells
        for c_idx, value in enumerate(row):
            cell = cells[c_idx]
            set_cell_margins(cell)
            if r_idx % 2 == 1:
                shade_cell(cell, ZEBRA)
            text = "—" if value is None else str(value)
            lines = text.split("\n")
            cell.text = ""
            for l_idx, line in enumerate(lines):
                paragraph = cell.paragraphs[0] if l_idx == 0 else cell.add_paragraph()
                paragraph.paragraph_format.space_after = Pt(0)
                paragraph.paragraph_format.space_before = Pt(0)
                paragraph.paragraph_format.line_spacing = 1.0
                if align_right_from is not None and c_idx >= align_right_from:
                    paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                run = paragraph.add_run(line)
                set_run_font(run, size=font_size, bold=(first_col_bold and c_idx == 0))
    if widths:
        set_col_widths(table, widths)
    doc.add_paragraph().paragraph_format.space_after = Pt(1)
    return table


def add_code(doc: Document, code: str, *, caption: str | None = None, font_size: float = 8.0) -> None:
    """Вставляет блок кода в одноклеточную таблицу с серой заливкой."""
    if caption:
        p(doc, caption, italic=True, size=8.5, color=MUTED, space_after=2)
    table = doc.add_table(rows=1, cols=1)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = table.rows[0].cells[0]
    shade_cell(cell, CODE_BG)
    set_cell_margins(cell, top=70, bottom=70, left=110, right=110)
    cell.text = ""
    lines = code.strip("\n").splitlines()
    for idx, line in enumerate(lines):
        paragraph = cell.paragraphs[0] if idx == 0 else cell.add_paragraph()
        paragraph.paragraph_format.space_after = Pt(0)
        paragraph.paragraph_format.space_before = Pt(0)
        paragraph.paragraph_format.line_spacing = 1.0
        run = paragraph.add_run(line if line else " ")
        set_run_font(run, name="Consolas", size=font_size, color="1F2328")
    set_col_widths(table, [CONTENT_WIDTH_CM])
    doc.add_paragraph().paragraph_format.space_after = Pt(1)


def add_quote(doc: Document, text: str, *, label: str | None = None, fill: str = QUOTE_BG) -> None:
    """Вставляет выделенный блок-цитату (например, текст обращения)."""
    table = doc.add_table(rows=1, cols=1)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = table.rows[0].cells[0]
    shade_cell(cell, fill)
    set_cell_margins(cell, top=60, bottom=60, left=110, right=110)
    cell.text = ""
    if label:
        lp = cell.paragraphs[0]
        lp.paragraph_format.space_after = Pt(2)
        set_run_font(lp.add_run(label), size=8.5, bold=True, color=ACCENT)
        paragraph = cell.add_paragraph()
    else:
        paragraph = cell.paragraphs[0]
    paragraph.paragraph_format.space_after = Pt(0)
    set_run_font(paragraph.add_run(text), size=9.5, italic=True)
    set_col_widths(table, [CONTENT_WIDTH_CM])
    doc.add_paragraph().paragraph_format.space_after = Pt(1)


def add_image(doc: Document, path: Path, caption: str | None = None, width_cm: float = 17.0) -> bool:
    """Вставляет изображение с подписью; возвращает False, если файла нет."""
    if not path.exists():
        print(f"[warn] нет изображения: {path}", flush=True)
        return False
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_after = Pt(2)
    paragraph.add_run().add_picture(str(path), width=Cm(min(width_cm, CONTENT_WIDTH_CM)))
    if caption:
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.paragraph_format.space_after = Pt(8)
        set_run_font(cap.add_run(caption), size=8.5, italic=True, color=MUTED)
    return True


def page_break(doc: Document) -> None:
    """Разрыв страницы."""
    doc.add_page_break()
