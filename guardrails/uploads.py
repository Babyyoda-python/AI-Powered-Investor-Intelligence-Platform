"""Upload guardrails: only well-named, real PDFs within the size limit are
stored, and only inside the upload directory."""

import os
import re
import tempfile
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import BinaryIO

from guardrails.inputs import InputRejected, validate_year

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "50"))
CHUNK_BYTES = 1024 * 1024
PDF_MAGIC = b"%PDF-"

# Ingestion derives the company and fiscal year from the file name,
# so it must look like 2024_Apple.pdf or 2024_AnnualReport_Apple.pdf.
_NAME_RE = re.compile(r"^(\d{4})_([A-Za-z0-9][A-Za-z0-9.&\-]*(?:_[A-Za-z0-9][A-Za-z0-9.&\-]*)*)\.pdf$", re.IGNORECASE)


def safe_pdf_name(filename: str | None) -> str:
    """Return a safe file name, or raise InputRejected.

    Any directory part (POSIX or Windows) is dropped, which blocks path
    traversal such as "../../app.py". Spaces become underscores.
    """
    if not filename:
        raise InputRejected("The upload has no file name.")
    name = PureWindowsPath(PurePosixPath(filename).name).name.strip().replace(" ", "_")
    if not name.lower().endswith(".pdf"):
        raise InputRejected("Only PDF files can be uploaded.")
    match = _NAME_RE.match(name)
    if not match:
        raise InputRejected(
            "Name the file <year>_<Company>.pdf, for example 2024_Apple.pdf "
            "(letters, digits, . & - and underscores only)."
        )
    validate_year(match.group(1))
    return match.group(1) + "_" + match.group(2) + ".pdf"


def save_pdf_upload(source: BinaryIO, filename: str | None, upload_dir: str | Path) -> Path:
    """Validate and store an uploaded PDF; return its path inside upload_dir.

    The file is streamed to a temporary file in the same directory, checked
    for the PDF signature and size limit, then renamed into place, so a
    rejected or partial upload never replaces an existing report.
    """
    name = safe_pdf_name(filename)
    directory = Path(upload_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    target = (directory / name).resolve()
    if target.parent != directory:  # defence in depth; safe_pdf_name already prevents this
        raise InputRejected("Invalid file name.")

    limit = MAX_UPLOAD_MB * 1024 * 1024
    fd, tmp_name = tempfile.mkstemp(dir=directory, suffix=".part")
    try:
        size = 0
        with os.fdopen(fd, "wb") as out:
            first = True
            while chunk := source.read(CHUNK_BYTES):
                if first:
                    if not chunk.startswith(PDF_MAGIC):
                        raise InputRejected("The file is not a valid PDF.")
                    first = False
                size += len(chunk)
                if size > limit:
                    raise InputRejected(f"Files are limited to {MAX_UPLOAD_MB} MB.", status_code=413)
                out.write(chunk)
        if size == 0:
            raise InputRejected("The file is empty.")
        os.replace(tmp_name, target)
        return target
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
