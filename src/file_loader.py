"""
file_loader.py - read CSV, Excel, PDF and TXT files into one common table.

Every file type ends up as a table with the columns:  source_file | file_type | text
so the rest of the system only ever works with the `text` column.
Works with a file path (notebooks) AND with a Streamlit uploaded file (the app).
"""
import io
import re
from pathlib import Path
import pandas as pd
import pdfplumber


def get_bytes_and_name(source):
    """Return (file_bytes, file_name) for a path, raw bytes or a Streamlit UploadedFile."""
    if hasattr(source, "getvalue"):                 # Streamlit UploadedFile
        return source.getvalue(), source.name
    if isinstance(source, (bytes, bytearray)):
        return bytes(source), "uploaded_file"
    path = Path(source)
    return path.read_bytes(), path.name


def read_pdf_text(data):
    """Read all text from a PDF (given as bytes). Returns (text, warning)."""
    pages = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text is None:                   # page without a text layer (scanned image)
                page_text = ""
            pages.append(page_text)
    full_text = "\n".join(pages)

    warning = ""
    if len(full_text.strip()) < 50:
        warning = "No readable text found. This PDF may be a scanned image and would need OCR."
    return full_text, warning


def read_pdf_table_rows(data):
    """If the PDF is a big table (like the OSHA list), return one text per row; otherwise []."""
    date_pattern = re.compile(r"^\d{1,2}/\d{1,2}/\d{4}$")        # a date like 9/28/2015
    descriptions = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for page in pdf.pages:
            for table in page.extract_tables():
                for row in table:
                    if row and row[0] and date_pattern.match(row[0].strip()) and len(row) > 3:
                        description = re.sub(r"\s+", " ", str(row[3])).strip()
                        descriptions.append(description)
    if len(descriptions) >= 5:                                    # fewer than 5 rows: not a real table
        return descriptions
    return []


def guess_text_column(table):
    """Find which column of a CSV/Excel table holds the incident text."""
    name_hints = ["narrative", "description", "summary", "finding", "text", "details"]
    for column in table.columns:
        for hint in name_hints:
            if hint in str(column).lower():
                return column
    best_column = None
    best_length = 0
    for column in table.columns:
        if table[column].dtype == object:
            average_length = table[column].astype(str).str.len().mean()
            if average_length > best_length:
                best_length = average_length
                best_column = column
    return best_column


def read_any_file(source):
    """Read CSV / Excel / PDF / TXT. Returns (table, warning_message)."""
    data, name = get_bytes_and_name(source)
    extension = Path(name).suffix.lower()
    texts = []
    warning = ""

    if extension in [".csv", ".xlsx", ".xls"]:
        if extension == ".csv":
            table = pd.read_csv(io.BytesIO(data), encoding_errors="ignore")
        else:
            table = pd.read_excel(io.BytesIO(data))
        table.columns = [str(c).strip() for c in table.columns]
        text_column = guess_text_column(table)
        if text_column is None:
            raise ValueError("No text column found in this file.")
        for value in table[text_column].dropna():
            texts.append(str(value).strip())

    elif extension == ".pdf":
        texts = read_pdf_table_rows(data)            # try "table PDF" first
        if len(texts) == 0:                          # otherwise treat it as one report
            report_text, warning = read_pdf_text(data)
            texts = [report_text]

    elif extension == ".txt":
        texts = [data.decode("utf-8", errors="ignore")]

    else:
        raise ValueError("File type not supported: " + extension + "  (use CSV, XLSX, PDF or TXT)")

    result = pd.DataFrame({"text": texts})
    result["source_file"] = name
    result["file_type"] = extension
    return result[["source_file", "file_type", "text"]], warning
