"""EdgeForge M7 — Auto-download module for llama.cpp binary and GGUF models.

Downloads required binaries and models with optional SHA-256 hash verification.
Pure standard library — no third-party packages needed.

Usage:
    from runner.download import download_llama_binary, download_model

    # Download llama.cpp server binary
    path = download_llama_binary(dest_dir="bin", progress=print)

    # Download a model from the catalog
    path = download_model("tinyllama-1.1b-chat", dest_dir="models", progress=print)

    # With hash verification
    path = download_llama_binary(dest_dir="bin",
                                 expected_sha256="abc123...",
                                 progress=print)
"""

import hashlib
import json
import os
import shutil
import tempfile
import urllib.error
import urllib.request
import zipfile
from typing import Callable, Optional

# Default llama.cpp release. Override via function args if a different
# version / platform is needed.
DEFAULT_LLAMA_VERSION = "b13709"

# Chunk size for streaming downloads (64 KiB).
_CHUNK_SIZE = 65_536

# Timeout for individual read operations during download (seconds).
_READ_TIMEOUT = 30


class DownloadError(Exception):
    """Raised when a download fails or hash verification does not match."""


def _sha256_of_file(path: str) -> str:
    """Compute the SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(_CHUNK_SIZE), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_hash(path: str, expected_sha256: Optional[str]) -> None:
    """Verify a file's SHA-256 against an expected value.

    Raises DownloadError if the hash is provided and does not match.
    """
    if not expected_sha256:
        return
    actual = _sha256_of_file(path)
    if actual.lower() != expected_sha256.strip().lower():
        os.unlink(path)
        raise DownloadError(
            f"Hash mismatch for {path}: "
            f"expected {expected_sha256}, got {actual}"
        )


def download_file(
    url: str,
    dest: str,
    expected_sha256: Optional[str] = None,
    progress: Optional[Callable[[int, int], None]] = None,
    resume: bool = True,
) -> str:
    """Download a file from ``url`` to ``dest`` with optional hash verification.

    Streams the download in chunks so large files (several GB) do not consume
    excessive memory. If ``resume`` is true and a partial file already exists,
    a Range request is used to continue from where it left off.

    Args:
        url: Source URL to download from.
        dest: Destination file path.
        expected_sha256: Optional SHA-256 hex digest to verify against.
        progress: Optional callback(bytes_downloaded, total_bytes) called
            after each chunk. ``total_bytes`` may be 0 if unknown.
        resume: Whether to attempt resuming an existing partial download.

    Returns:
        The destination path on success.

    Raises:
        DownloadError: On network failure, hash mismatch, or write error.
    """
    dest_dir = os.path.dirname(os.path.abspath(dest))
    os.makedirs(dest_dir, exist_ok=True)

    # Resume support: if a partial file exists, ask the server to continue.
    resume_from = 0
    if resume and os.path.isfile(dest):
        resume_from = os.path.getsize(dest)

    headers = {}
    if resume_from > 0:
        headers["Range"] = f"bytes={resume_from}-"

    req = urllib.request.Request(url, headers=headers)

    try:
        with urllib.request.urlopen(req, timeout=_READ_TIMEOUT) as resp:
            status = resp.getcode()
            if status not in (200, 206):
                raise DownloadError(
                    f"Server returned HTTP {status} for {url}"
                )

            total_raw = resp.headers.get("Content-Length")
            if status == 206 and resume_from > 0:
                # Content-Range tells us the full size: "bytes X-Y/Total"
                content_range = resp.headers.get("Content-Range", "")
                if "/" in content_range:
                    try:
                        total_size = int(content_range.rsplit("/", 1)[1])
                    except ValueError:
                        total_size = None
                else:
                    total_size = None
            else:
                total_size = int(total_raw) if total_raw else 0

            mode = "ab" if resume_from > 0 else "wb"
            downloaded = resume_from

            with open(dest, mode) as f:
                while True:
                    chunk = resp.read(_CHUNK_SIZE)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    if progress:
                        progress(downloaded, total_size)

    except urllib.error.URLError as exc:
        # Clean up partial file on network failure so a retry starts fresh.
        if os.path.isfile(dest):
            try:
                os.unlink(dest)
            except OSError:
                pass
        raise DownloadError(f"Failed to download {url}: {exc}") from exc
    except OSError as exc:
        raise DownloadError(f"Failed to write {dest}: {exc}") from exc

    _verify_hash(dest, expected_sha256)
    return dest


def download_llama_binary(
    version: str = DEFAULT_LLAMA_VERSION,
    url: Optional[str] = None,
    dest_dir: str = "bin",
    filename: str = "llama-server.exe",
    expected_sha256: Optional[str] = None,
    progress: Optional[Callable[[int, int], None]] = None,
) -> str:
    """Download the llama.cpp server binary.

    Downloads a zip archive from GitHub releases, extracts ``llama-server.exe``
    into ``dest_dir``, and removes the zip.

    Args:
        version: llama.cpp release tag (default: b13709).
        url: Override the download URL. If None, a default CUDA Windows URL
            is constructed from ``version``.
        dest_dir: Directory to place the extracted binary in.
        filename: Name of the output binary (default: llama-server.exe).
        expected_sha256: Optional SHA-256 of the binary (not the zip).
        progress: Optional progress callback.

    Returns:
        The path to the extracted binary.
    """
    os.makedirs(dest_dir, exist_ok=True)
    zip_url = url or (
        f"https://github.com/ggerganov/llama.cpp/releases/download/"
        f"{version}/llama-{version}-win-cuda12.4-x64.zip"
    )

    zip_path = os.path.join(dest_dir, f"llama-{version}.zip")

    def _zip_progress(downloaded: int, total: int) -> None:
        if progress:
            progress(downloaded, total)

    download_file(zip_url, zip_path, progress=_zip_progress)

    # Extract just the server binary from the zip.
    out_path = os.path.join(dest_dir, filename)
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            # Find the server binary inside the zip (case-insensitive).
            server_name = None
            for name in zf.namelist():
                if os.path.basename(name).lower() == "llama-server.exe":
                    server_name = name
                    break
            if server_name is None:
                raise DownloadError(
                    f"llama-server.exe not found in {zip_url}"
                )
            with zf.open(server_name) as src, open(out_path, "wb") as dst:
                shutil.copyfileobj(src, dst, length=_CHUNK_SIZE)
    finally:
        # Always remove the zip after extraction (success or failure).
        if os.path.isfile(zip_path):
            os.unlink(zip_path)

    _verify_hash(out_path, expected_sha256)
    return out_path


def _hf_resolve_url(repo_url: str, filename: str) -> str:
    """Build a HuggingFace resolve URL from a repo URL and filename."""
    # repo_url like https://huggingface.co/bartowski/TinyLlama-1.1B-Chat-v1.0-GGUF
    # resolve URL: https://huggingface.co/bartowski/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/FILENAME
    repo_url = repo_url.rstrip("/")
    return f"{repo_url}/resolve/main/{filename}"


def download_model(
    model_id: str,
    catalog_path: Optional[str] = None,
    dest_dir: str = "models",
    expected_sha256: Optional[str] = None,
    progress: Optional[Callable[[int, int], None]] = None,
) -> str:
    """Download a GGUF model from HuggingFace using the catalog entry.

    Looks up the model by ``model_id`` in ``catalog.json`` and downloads the
    file listed under ``filename`` from the ``repo`` URL.

    Args:
        model_id: The model id from catalog.json (e.g. "tinyllama-1.1b-chat").
        catalog_path: Path to catalog.json. Defaults to the bundled catalog.
        dest_dir: Directory to save the model in.
        expected_sha256: Optional SHA-256 of the model file.
        progress: Optional progress callback.

    Returns:
        The path to the downloaded model file.
    """
    if catalog_path is None:
        catalog_path = os.path.join(
            os.path.dirname(__file__), "..", "catalog", "catalog.json"
        )

    with open(catalog_path, "r", encoding="utf-8") as f:
        catalog = json.load(f)

    model = None
    for m in catalog.get("models", []):
        if m.get("id") == model_id:
            model = m
            break

    if model is None:
        raise DownloadError(
            f"Model '{model_id}' not found in catalog {catalog_path}"
        )

    repo_url = model["repo"]
    filename = model["filename"]
    url = _hf_resolve_url(repo_url, filename)

    os.makedirs(dest_dir, exist_ok=True)
    out_path = os.path.join(dest_dir, filename)

    download_file(url, out_path, expected_sha256=expected_sha256, progress=progress)
    return out_path


def ensure_llama_binary(
    bin_dir: str = "bin",
    filename: str = "llama-server.exe",
    version: str = DEFAULT_LLAMA_VERSION,
    progress: Optional[Callable[[int, int], None]] = None,
) -> str:
    """Return the path to a usable llama-server binary, downloading if needed.

    If the binary already exists at ``bin_dir/filename`` it is returned as-is.
    Otherwise it is downloaded from the default llama.cpp release.

    Args:
        bin_dir: Directory containing (or to receive) the binary.
        filename: Name of the binary file.
        version: llama.cpp release tag.
        progress: Optional progress callback.

    Returns:
        The path to the binary.
    """
    out_path = os.path.join(bin_dir, filename)
    if os.path.isfile(out_path):
        return out_path
    return download_llama_binary(
        version=version,
        dest_dir=bin_dir,
        filename=filename,
        progress=progress,
    )


def ensure_model(
    model_id: str,
    models_dir: str = "models",
    catalog_path: Optional[str] = None,
    progress: Optional[Callable[[int, int], None]] = None,
) -> str:
    """Return the path to a usable model file, downloading if needed.

    If the model file already exists it is returned as-is. Otherwise it is
    downloaded from HuggingFace per the catalog entry.

    Args:
        model_id: The model id from catalog.json.
        models_dir: Directory containing (or to receive) the model.
        catalog_path: Path to catalog.json.
        progress: Optional progress callback.

    Returns:
        The path to the model file.
    """
    if catalog_path is None:
        catalog_path = os.path.join(
            os.path.dirname(__file__), "..", "catalog", "catalog.json"
        )

    with open(catalog_path, "r", encoding="utf-8") as f:
        catalog = json.load(f)

    filename = None
    for m in catalog.get("models", []):
        if m.get("id") == model_id:
            filename = m.get("filename")
            break

    if filename is None:
        raise DownloadError(
            f"Model '{model_id}' not found in catalog {catalog_path}"
        )

    out_path = os.path.join(models_dir, filename)
    if os.path.isfile(out_path):
        return out_path

    return download_model(
        model_id=model_id,
        catalog_path=catalog_path,
        dest_dir=models_dir,
        progress=progress,
    )


if __name__ == "__main__":
    import sys

    def show_progress(downloaded: int, total: int) -> None:
        if total:
            pct = downloaded / total * 100
            print(f"\r  {downloaded:,} / {total:,} bytes ({pct:.1f}%)", end="")
        else:
            print(f"\r  {downloaded:,} bytes", end="")

    if len(sys.argv) < 2:
        print("Usage: python runner/download.py <model_id>")
        print("       python runner/download.py --llama")
        sys.exit(1)

    if sys.argv[1] == "--llama":
        path = ensure_llama_binary(progress=show_progress)
        print(f"\nllama-server ready at: {path}")
    else:
        path = ensure_model(sys.argv[1], progress=show_progress)
        print(f"\nModel ready at: {path}")
