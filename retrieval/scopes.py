"""Select indexed rows by content type, including older V2 sidecars."""

from pathlib import PurePosixPath

CODE = {
    ".py",
    ".js",
    ".ts",
    ".java",
    ".go",
    ".rs",
    ".tsx",
    ".jsx",
    ".cs",
    ".cpp",
    ".sh",
}


def kind(doc: dict) -> str:
    source = str(doc.get("source") or "")
    if source in {"github_issue", "github_pr"}:
        return "issues"
    path = str(doc.get("file_path") or doc.get("filename") or source)
    if doc.get("type") == "code" or PurePosixPath(path).suffix.lower() in CODE:
        return "code"
    return "docs"


def label(doc: dict) -> str:
    """Return a display reference without disclosing absolute local paths."""
    path = str(
        doc.get("filename") or doc.get("file_path") or doc.get("source") or "unknown"
    )
    path = path.replace("\\", "/")
    if path.startswith("/") or path[1:3] == ":/":
        path = path.rsplit("/", 1)[-1]
    if doc.get("repo"):
        path = f"{doc['repo']}/{path}"
    if doc.get("chunk_index") is not None:
        path += f" · chunk {int(doc['chunk_index']) + 1}"
    return " ".join(path.split())[:240]
