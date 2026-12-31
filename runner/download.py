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

# GitHub API for llama.cpp releases (repository lives under ggml-org).
LLAMA_RELEASES_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases"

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


def _http_get_json(url: str, timeout: float = _READ_TIMEOUT):
    """Fetch ``url`` and decode a JSON response, raising DownloadError."""
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "EdgeForge/1.0",
    }
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        hint = (
            " (rate limited; set GITHUB_TOKEN to raise the limit)"
            if exc.code in (403, 429)
            else ""
        )
        raise DownloadError(
            f"Failed to query {url}: HTTP {exc.code}{hint}"
        ) from exc
    except (urllib.error.URLError, OSError) as exc:
        raise DownloadError(f"Failed to query {url}: {exc}") from exc
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise DownloadError(
            f"Invalid JSON response from {url}: {exc}"
        ) from exc


def _is_windows_cuda_x64_asset(name: str) -> bool:
    """Return True for llama.cpp Windows CUDA x64 zip assets.

    Matches names like ``llama-b13866-bin-win-cuda-12.4-x64.zip`` while
    excluding CUDA runtime-only zips (``cudart-...``), ARM64, CPU and other
    backends.
    """
    lower = name.lower()
    return (
        lower.startswith("llama-")
        and "-win-cuda-" in lower
        and lower.endswith("-x64.zip")
    )


def _pick_windows_cuda_asset(assets):
    """Pick a Windows CUDA x64 zip asset from a release's asset list.

    Prefers CUDA 12.4 for broadest laptop GPU driver compatibility, otherwise
    returns the first CUDA x64 asset. Returns None if none match.
    """
    candidates = [
        a for a in assets if _is_windows_cuda_x64_asset(a.get("name", ""))
    ]
    if not candidates:
        return None
    for asset in candidates:
        if "-win-cuda-12.4-x64.zip" in asset["name"].lower():
            return asset
    return candidates[0]


def find_latest_llama_release(
    api_url: str = LLAMA_RELEASES_API,
    per_page: int = 30,
):
    """Find the newest llama.cpp release with a Windows CUDA x64 zip asset.

    Queries the GitHub releases API (newest first) and returns
    ``(tag, asset_name, download_url)``.

    Raises:
        DownloadError: If the API request fails or none of the checked
            releases has a matching Windows CUDA x64 zip asset.
    """
    url = f"{api_url}?per_page={per_page}"
    releases = _http_get_json(url)
    if not isinstance(releases, list):
        raise DownloadError(
            f"Unexpected response from {url}: expected a list of releases"
        )

    checked = 0
    for release in releases:
        if release.get("draft"):
            continue
        checked += 1
        asset = _pick_windows_cuda_asset(release.get("assets") or [])
        if asset is not None:
            tag = release.get("tag_name")
            download_url = asset.get("browser_download_url")
            if not tag or not download_url:
                raise DownloadError(
                    f"Malformed release/asset entry in {url} for "
                    f"{asset.get('name')!r}"
                )
            return tag, asset["name"], download_url

    raise DownloadError(
        "No Windows CUDA x64 zip asset found in the latest llama.cpp releases "
        f"({url}, checked {checked} releases). "
        "Pass url=... explicitly to use a custom build."
    )


def _find_llama_release_by_tag(
    version: str, api_url: str = LLAMA_RELEASES_API
):
    """Return ``(tag, asset_name, download_url)`` for a specific release tag."""
    url = f"{api_url}/tags/{version}"
    release = _http_get_json(url)
    assets = release.get("assets") or []
    asset = _pick_windows_cuda_asset(assets)
    if asset is None:
        windows_assets = [
            a.get("name", "")
            for a in assets
            if "win" in a.get("name", "").lower()
        ]
        detail = (
            f" (Windows assets available: {', '.join(windows_assets)})"
            if windows_assets
            else ""
        )
        raise DownloadError(
            f"llama.cpp release '{version}' has no Windows CUDA x64 zip "
            f"asset{detail}"
        )
    return (
        release.get("tag_name") or version,
        asset["name"],
        asset["browser_download_url"],
    )


def download_llama_binary(
    version: Optional[str] = None,
    url: Optional[str] = None,
    dest_dir: str = "bin",
    filename: str = "llama-server.exe",
    expected_sha256: Optional[str] = None,
    progress: Optional[Callable[[int, int], None]] = None,
) -> str:
    """Download the llama.cpp server binary and its DLL runtime files.

    Downloads a zip archive from GitHub releases, extracts ``llama-server.exe``
    plus all ``.dll`` files into ``dest_dir`` (flattened from any subfolders),
    and removes the zip.

    Args:
        version: Optional llama.cpp release tag (e.g. "b13866"). If None and
            ``url`` is None, the latest GitHub release containing a Windows
            CUDA x64 zip asset is resolved dynamically.
        url: Override the download URL (skips release lookup).
        dest_dir: Directory to place the extracted binary and DLLs in.
        filename: Name of the output binary (default: llama-server.exe).
        expected_sha256: Optional SHA-256 of the binary (not the zip).
        progress: Optional progress callback.

    Returns:
        The path to the extracted binary.

    Raises:
        DownloadError: If no matching Windows CUDA x64 release asset exists,
            the download fails, or the hash check fails.
    """
    os.makedirs(dest_dir, exist_ok=True)
    if url:
        zip_url = url
        zip_tag = version or "custom"
    elif version:
        tag, _asset_name, zip_url = _find_llama_release_by_tag(version)
        zip_tag = tag
    else:
        tag, _asset_name, zip_url = find_latest_llama_release()
        zip_tag = tag

    zip_path = os.path.join(dest_dir, f"llama-{zip_tag}.zip")

    def _zip_progress(downloaded: int, total: int) -> None:
        if progress:
            progress(downloaded, total)

    download_file(zip_url, zip_path, progress=_zip_progress)

    # Extract the server binary and all DLL runtime files from the zip,
    # flattening any subfolders into dest_dir so llama-server.exe finds its
    # sibling DLLs (e.g. llama-server-impl.dll, ggml-cuda.dll) next to it.
    out_path = os.path.join(dest_dir, filename)
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            server_name = None
            dll_entries = []
            for name in zf.namelist():
                base = os.path.basename(name)
                if not base:
                    continue  # directory entry
                lower = base.lower()
                if lower == "llama-server.exe" and server_name is None:
                    server_name = name
                elif lower.endswith(".dll"):
                    dll_entries.append((name, base))

            if server_name is None:
                raise DownloadError(
                    f"llama-server.exe not found in {zip_url}"
                )

            with zf.open(server_name) as src, open(out_path, "wb") as dst:
                shutil.copyfileobj(src, dst, length=_CHUNK_SIZE)

            for entry_name, base in dll_entries:
                dll_path = os.path.join(dest_dir, base)
                with zf.open(entry_name) as src, open(dll_path, "wb") as dst:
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
        expected_sha256: Optional SHA-256 of the model file. If None, the
            catalog entry's ``sha256`` is used. A catalog entry without a
            ``sha256`` must explicitly set ``"sha256_status": "UNVERIFIED"``
            to skip hash verification; otherwise DownloadError is raised.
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

    sha256 = expected_sha256 or model.get("sha256")
    if sha256 is None:
        if model.get("sha256_status") != "UNVERIFIED":
            raise DownloadError(
                f"Model '{model_id}' has no SHA-256 in {catalog_path}. "
                "Add a verified 'sha256' hash, or explicitly set "
                "\"sha256_status\": \"UNVERIFIED\" to skip hash verification."
            )
    os.makedirs(dest_dir, exist_ok=True)
    out_path = os.path.join(dest_dir, filename)

    download_file(url, out_path, expected_sha256=sha256, progress=progress)
    return out_path


def ensure_llama_binary(
    bin_dir: str = "bin",
    filename: str = "llama-server.exe",
    version: Optional[str] = None,
    progress: Optional[Callable[[int, int], None]] = None,
) -> str:
    """Return the path to a usable llama-server binary, downloading if needed.

    If the binary already exists at ``bin_dir/filename`` it is returned as-is.
    Otherwise it is downloaded from the latest llama.cpp GitHub release with a
    Windows CUDA x64 zip asset (or from ``version`` if specified).

    Args:
        bin_dir: Directory containing (or to receive) the binary.
        filename: Name of the binary file.
        version: Optional llama.cpp release tag; None resolves the latest.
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
