"""Render the reports of a chat into a single PDF document."""

import re
from datetime import datetime, timezone
from typing import Iterator, List, Optional, Tuple

from fpdf import FPDF

_UNICODE_REPLACEMENTS = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u2026": "...",
    "\u2022": "-",
    "\u2192": "->",
    "\u00a0": " ",
    "\u200b": "",
    "\t": "    ",
}


def _latin(text: str) -> str:
    """Make text safe for the PDF core fonts."""
    value = str(text or "")
    for old, new in _UNICODE_REPLACEMENTS.items():
        value = value.replace(old, new)
    return value.encode("latin-1", "replace").decode("latin-1")


def _link_label(match: re.Match) -> str:
    label, target = match.group(1), match.group(2)
    if target.startswith("#"):
        return label
    return f"{label} ({target})"


def _inline(text: str) -> str:
    value = str(text or "")
    value = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", value)
    value = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", _link_label, value)
    value = re.sub(
        r"\*\*(.*?)\*\*|__(.*?)__",
        lambda m: m.group(1) if m.group(1) is not None else m.group(2),
        value,
    )
    value = re.sub(r"\*(.*?)\*", r"\1", value)
    value = re.sub(r"(?<![\w])_(.*?)_(?![\w])", r"\1", value)
    value = re.sub(r"`([^`]+)`", r"\1", value)
    return _latin(value)


def _unwrap_markdown(markdown: str) -> str:
    text = str(markdown or "").strip()
    open_fence = re.match(r"^```(?:markdown|md)?[ \t]*\r?\n", text, flags=re.IGNORECASE)
    if not open_fence:
        return text
    rest = text[open_fence.end():]
    close_fence = re.search(r"\r?\n```[ \t]*$", rest)
    if not close_fence:
        return rest.strip()
    return rest[: close_fence.start()].strip()


def _iter_blocks(markdown: str) -> Iterator[Tuple[str, object]]:
    text = _unwrap_markdown(markdown)
    in_fence = False
    code_lines: List[str] = []

    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        stripped = line.strip()
        if in_fence:
            if stripped.startswith("```"):
                yield "code", "\n".join(code_lines)
                code_lines = []
                in_fence = False
            else:
                code_lines.append(_latin(line))
            continue
        if stripped.startswith("```"):
            in_fence = True
            continue
        if not stripped:
            yield "space", ""
            continue
        if re.match(r"^(-{3,}|\*{3,}|_{3,})$", stripped):
            yield "rule", ""
            continue
        heading = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if heading:
            yield "heading", (len(heading.group(1)), _inline(heading.group(2)))
            continue
        if stripped.startswith(">"):
            yield "quote", _inline(re.sub(r"^>\s?", "", stripped))
            continue
        bullet = re.match(r"^(\s*)[-*+]\s+(.*)$", line)
        if bullet:
            yield "bullet", _inline(bullet.group(2))
            continue
        numbered = re.match(r"^(\s*)(\d+)\.\s+(.*)$", line)
        if numbered:
            yield "numbered", f"{numbered.group(2)}. {_inline(numbered.group(3))}"
            continue
        yield "text", _inline(stripped)

    if code_lines:
        yield "code", "\n".join(code_lines)


class _ReportPDF(FPDF):
    def __init__(self, footer_label: str):
        super().__init__(format="A4")
        self.footer_label = footer_label

    def footer(self):
        self.set_y(-14)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(120, 120, 120)
        self.cell(
            0,
            4,
            f"{self.footer_label}  |  Page {self.page_no()}/{{nb}}",
            align="C",
        )
        self.set_text_color(30, 30, 30)


def _render_markdown(pdf: FPDF, markdown: str) -> None:
    paragraph: List[str] = []

    def flush_paragraph() -> None:
        nonlocal paragraph
        if not paragraph:
            return
        pdf.set_font("Helvetica", "", 10.5)
        pdf.set_text_color(30, 30, 30)
        pdf.multi_cell(0, 5.4, " ".join(paragraph), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1.2)
        paragraph = []

    for kind, value in _iter_blocks(markdown):
        if kind == "text":
            paragraph.append(str(value))
            continue
        flush_paragraph()

        if kind == "space":
            continue
        if kind == "heading":
            level, heading_text = value
            size = 14 if level <= 2 else 12
            pdf.ln(1.4)
            pdf.set_font("Helvetica", "B", size)
            pdf.set_text_color(30, 30, 30)
            pdf.multi_cell(0, size * 0.55, heading_text, new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1.0)
        elif kind == "rule":
            y = pdf.get_y() + 1
            pdf.set_draw_color(190, 190, 190)
            pdf.line(pdf.l_margin, y, pdf.w - pdf.r_margin, y)
            pdf.ln(4)
        elif kind == "quote":
            pdf.set_left_margin(pdf.l_margin + 5)
            pdf.set_font("Helvetica", "I", 10)
            pdf.set_text_color(80, 80, 80)
            pdf.multi_cell(0, 5.2, str(value), new_x="LMARGIN", new_y="NEXT")
            pdf.set_left_margin(pdf.l_margin - 5)
            pdf.set_text_color(30, 30, 30)
            pdf.ln(1.0)
        elif kind in ("bullet", "numbered"):
            prefix = "- " if kind == "bullet" else ""
            pdf.set_left_margin(pdf.l_margin + 5)
            pdf.set_font("Helvetica", "", 10.5)
            pdf.multi_cell(
                0, 5.2, f"{prefix}{value}", new_x="LMARGIN", new_y="NEXT"
            )
            pdf.set_left_margin(pdf.l_margin - 5)
            pdf.ln(0.4)
        elif kind == "code":
            pdf.set_left_margin(pdf.l_margin + 4)
            pdf.set_font("Courier", "", 8.5)
            pdf.set_text_color(50, 50, 50)
            pdf.multi_cell(0, 4.2, str(value), new_x="LMARGIN", new_y="NEXT")
            pdf.set_left_margin(pdf.l_margin - 4)
            pdf.set_text_color(30, 30, 30)
            pdf.ln(1.2)

    flush_paragraph()


def build_chat_pdf(
    chat: dict,
    turns: List[dict],
    generated_at: Optional[str] = None,
) -> bytes:
    """Build one PDF that contains the given chat turns in order."""
    topic = _latin(chat.get("topic") or "Research chat")
    selected = list(turns or [])
    total = len(chat.get("messages") or []) or len(selected)
    stamp = generated_at or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    pdf = _ReportPDF(footer_label=topic[:60])
    pdf.alias_nb_pages()
    pdf.set_title(topic)
    pdf.set_margins(18, 18, 18)
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 20)
    pdf.set_text_color(30, 30, 30)
    pdf.multi_cell(0, 9, topic, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1)

    meta_parts = [f"Research chat export - {len(selected)} of {total} report(s)"]
    if chat.get("created_at"):
        meta_parts.append(f"started {chat['created_at']}")
    meta_parts.append(f"exported {stamp}")
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(110, 110, 110)
    pdf.multi_cell(
        0, 5, _latin(" - ".join(meta_parts)), new_x="LMARGIN", new_y="NEXT"
    )
    pdf.set_text_color(30, 30, 30)

    for index, turn in enumerate(selected, start=1):
        if index > 1:
            pdf.add_page()
        pdf.ln(4)
        pdf.set_font("Helvetica", "B", 14)
        pdf.multi_cell(
            0, 7, f"Report {index}", new_x="LMARGIN", new_y="NEXT"
        )
        question = turn.get("question") or chat.get("topic") or ""
        pdf.set_font("Helvetica", "B", 11)
        pdf.multi_cell(
            0, 5.6, _latin(question), new_x="LMARGIN", new_y="NEXT"
        )
        if turn.get("created_at"):
            pdf.set_font("Helvetica", "", 8.5)
            pdf.set_text_color(110, 110, 110)
            pdf.multi_cell(
                0,
                4.5,
                _latin(str(turn["created_at"])),
                new_x="LMARGIN",
                new_y="NEXT",
            )
            pdf.set_text_color(30, 30, 30)
        pdf.ln(1.5)

        _render_markdown(pdf, turn.get("report") or "")

        citations = turn.get("citations") or []
        if citations:
            pdf.ln(1.5)
            pdf.set_font("Helvetica", "B", 11)
            pdf.multi_cell(0, 5.4, "Sources", new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", "", 9)
            for source in citations:
                title = source.get("title") or source.get("url") or ""
                url = str(source.get("url") or "")
                label = _latin(f"[{source.get('id', '?')}] {title}")
                line = f"{label} - {_latin(url)}" if url else label
                pdf.multi_cell(
                    0, 4.6, line, new_x="LMARGIN", new_y="NEXT"
                )
            pdf.ln(1.2)

    return bytes(pdf.output())
