"""Uploaded resume file -> plain text in the shape the C7 rule parser expects (one entry or bullet per line)."""
import io
import re

BULLET_GLYPHS = re.compile(r"^\s*[●■◆◇○▪▫►▸➢➤✓✔☐□⦿∙·•◦‣⁃]\s*", re.M)
MAX_BYTES = 8 * 1024 * 1024


class ResumeError(ValueError):
    pass


def _pdf(data: bytes) -> str:
    from pypdf import PdfReader
    r = PdfReader(io.BytesIO(data))
    pages = []
    for p in r.pages[:12]:
        try:
            pages.append(p.extract_text(extraction_mode="layout") or "")
        except Exception:
            pages.append(p.extract_text() or "")
    return "\n".join(pages)


def _docx(data: bytes) -> str:
    import docx
    d = docx.Document(io.BytesIO(data))
    lines = []
    for p in d.paragraphs:
        t = p.text.strip()
        if not t:
            lines.append("")
            continue
        style = (p.style.name or "").lower() if p.style is not None else ""
        lines.append(("- " + t) if "list" in style else t)
    for tbl in d.tables:
        for row in tbl.rows:
            lines.append(" | ".join(c.text.strip() for c in row.cells if c.text.strip()))
    return "\n".join(lines)


def clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace(" ", " ")
    text = BULLET_GLYPHS.sub("- ", text)
    lines = [re.sub(r"[ \t]{2,}", "  ", ln).rstrip() for ln in text.split("\n")]
    lines = [ln.strip() if not ln.lstrip().startswith("- ") else "- " + ln.lstrip()[2:].strip() for ln in lines]
    out = "\n".join(lines)
    out = re.sub(r"\n{3,}", "\n\n", out).strip()
    # a resume never starts with our own header block: make sure a first line like "Email: x@y" is not read as one
    return "\n" + out


def extract(filename: str, data: bytes) -> str:
    if len(data) > MAX_BYTES:
        raise ResumeError("That file is over 8 MB. Please upload a smaller PDF, DOCX or text file.")
    name = (filename or "").lower()
    try:
        if name.endswith(".pdf") or data[:5] == b"%PDF-":
            text = _pdf(data)
        elif name.endswith(".docx"):
            text = _docx(data)
        elif name.endswith((".txt", ".md", ".text")) or not name:
            text = data.decode("utf-8", errors="replace")
        else:
            raise ResumeError("Please upload a PDF, DOCX or plain-text resume.")
    except ResumeError:
        raise
    except Exception as e:
        raise ResumeError(f"Couldn't read that file ({type(e).__name__}). Try another format, or paste the text.")
    text = clean(text)
    if len(text.split()) < 40:
        raise ResumeError("I could only read a few words from that file. If it's a scanned PDF, try a DOCX or paste "
                          "the text instead.")
    return text
