from pathlib import Path


def load_resume(path: str) -> str:
    """Extract plain text from a PDF, DOCX or TXT resume."""
    suffix = Path(path).suffix.lower()

    if suffix == ".pdf":
        from langchain_community.document_loaders import PyPDFLoader

        pages = PyPDFLoader(path).load()
        return "\n".join(p.page_content for p in pages)

    if suffix == ".docx":
        import docx

        document = docx.Document(path)
        return "\n".join(p.text for p in document.paragraphs)

    if suffix == ".txt":
        return Path(path).read_text(encoding="utf-8", errors="ignore")

    raise ValueError(f"Unsupported resume format: {suffix}")
