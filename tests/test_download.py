"""Unit tests for EdgeForge M7 runner download module.

Run with:  python -m unittest tests.test_download -v

These tests mock urllib.request.urlopen so they run without network access.
Temporary files are used as download destinations.
"""

import hashlib
import json
import os
import shutil
import tempfile
import unittest
import zipfile
from unittest.mock import patch

from runner.download import (
    DownloadError,
    _sha256_of_file,
    _verify_hash,
    download_file,
    download_llama_binary,
    download_model,
    ensure_llama_binary,
    ensure_model,
)


class FakeResponse:
    """A fake urllib response that yields bytes in chunks."""

    def __init__(self, content: bytes, status: int = 206, content_range=None):
        self.status = status
        self._content = content
        self._pos = 0
        self.headers = {}
        if content_range:
            self.headers["Content-Range"] = content_range
        else:
            self.headers["Content-Length"] = str(len(content))

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, n=-1):
        if self._pos >= len(self._content):
            return b""
        chunk = self._content[self._pos : self._pos + n]
        self._pos += len(chunk)
        return chunk

    def getcode(self):
        return self.status


class TestHashHelpers(unittest.TestCase):
    def test_sha256_of_file(self):
        fd, path = tempfile.mkstemp(suffix=".bin")
        try:
            os.write(fd, b"hello world")
            os.close(fd)
            digest = _sha256_of_file(path)
            self.assertEqual(digest, hashlib.sha256(b"hello world").hexdigest())
        finally:
            os.unlink(path)

    def test_verify_hash_match(self):
        fd, path = tempfile.mkstemp(suffix=".bin")
        try:
            os.write(fd, b"test data")
            os.close(fd)
            expected = hashlib.sha256(b"test data").hexdigest()
            _verify_hash(path, expected)  # should not raise
        finally:
            os.unlink(path)

    def test_verify_hash_mismatch(self):
        fd, path = tempfile.mkstemp(suffix=".bin")
        try:
            os.write(fd, b"test data")
            os.close(fd)
            with self.assertRaises(DownloadError):
                _verify_hash(path, "deadbeef" * 8)
            # File should be deleted on mismatch
            self.assertFalse(os.path.isfile(path))
        finally:
            if os.path.isfile(path):
                os.unlink(path)

    def test_verify_hash_none_skips(self):
        fd, path = tempfile.mkstemp(suffix=".bin")
        try:
            os.write(fd, b"anything")
            os.close(fd)
            _verify_hash(path, None)  # should not raise
        finally:
            os.unlink(path)


@patch("runner.download.urllib.request.urlopen")
class TestDownloadFile(unittest.TestCase):
    def test_download_writes_content(self, mock_urlopen):
        fd, dest = tempfile.mkstemp(suffix=".bin")
        os.close(fd)
        try:
            content = b"x" * 10_000
            mock_urlopen.return_value = FakeResponse(content)

            progress_calls = []
            download_file(
                "http://example.com/file.bin", dest,
                progress=lambda d, t: progress_calls.append((d, t)),
            )

            self.assertTrue(os.path.isfile(dest))
            with open(dest, "rb") as f:
                self.assertEqual(f.read(), content)
            self.assertGreater(len(progress_calls), 0)
            self.assertEqual(progress_calls[-1][0], len(content))
        finally:
            if os.path.isfile(dest):
                os.unlink(dest)

    def test_download_hash_mismatch(self, mock_urlopen):
        fd, dest = tempfile.mkstemp(suffix=".bin")
        os.close(fd)
        try:
            content = b"wrong content"
            mock_urlopen.return_value = FakeResponse(content)

            with self.assertRaises(DownloadError):
                download_file(
                    "http://example.com/file.bin", dest,
                    expected_sha256="deadbeef" * 8,
                )
            self.assertFalse(os.path.isfile(dest))
        finally:
            if os.path.isfile(dest):
                os.unlink(dest)

    def test_download_hash_match(self, mock_urlopen):
        fd, dest = tempfile.mkstemp(suffix=".bin")
        os.close(fd)
        try:
            content = b"correct content"
            expected = hashlib.sha256(content).hexdigest()
            mock_urlopen.return_value = FakeResponse(content)

            result = download_file(
                "http://example.com/file.bin", dest,
                expected_sha256=expected,
            )
            self.assertEqual(result, dest)
            with open(dest, "rb") as f:
                self.assertEqual(f.read(), content)
        finally:
            if os.path.isfile(dest):
                os.unlink(dest)

    def test_download_http_error(self, mock_urlopen):
        fd, dest = tempfile.mkstemp(suffix=".bin")
        os.close(fd)
        try:
            mock_urlopen.side_effect = OSError("connection refused")
            with self.assertRaises(DownloadError):
                download_file("http://example.com/file.bin", dest)
        finally:
            if os.path.isfile(dest):
                os.unlink(dest)


class TestEnsireFunctions(unittest.TestCase):
    def test_ensure_llama_binary_already_exists(self):
        fd, path = tempfile.mkstemp(suffix=".exe")
        os.close(fd)
        try:
            result = ensure_llama_binary(
                bin_dir=os.path.dirname(path),
                filename=os.path.basename(path),
            )
            self.assertEqual(result, path)
        finally:
            os.unlink(path)

    def test_ensure_model_already_exists(self):
        # create a model file whose filename matches a catalog entry,
        # then verify ensure_model returns it without downloading
        import json as _json

        catalog_path = os.path.join(
            os.path.dirname(__file__), "..", "catalog", "catalog.json"
        )
        with open(catalog_path, "r", encoding="utf-8") as f:
            catalog = _json.load(f)
        filename = catalog["models"][0]["filename"]

        models_dir = tempfile.mkdtemp()
        target = os.path.join(models_dir, filename)
        try:
            with open(target, "wb") as f:
                f.write(b"fake model data")
            result = ensure_model(
                catalog["models"][0]["id"],
                models_dir=models_dir,
                catalog_path=catalog_path,
            )
            self.assertEqual(result, target)
        finally:
            shutil.rmtree(models_dir, ignore_errors=True)


@patch("runner.download.urllib.request.urlopen")
class TestDownloadModel(unittest.TestCase):
    def test_download_model_from_catalog(self, mock_urlopen):
        content = b"gguf model data"
        mock_urlopen.return_value = FakeResponse(content)

        catalog = {
            "models": [
                {
                    "id": "test-model",
                    "name": "Test Model",
                    "repo": "https://huggingface.co/test/test-model",
                    "filename": "test-model.gguf",
                    "size_gb": 0.5,
                    "quantizations": ["Q4_K_M"],
                    "context_size": 2048,
                    "parameters_b": 0.5,
                }
            ]
        }

        catalog_fd, catalog_path = tempfile.mkstemp(suffix=".json")
        os.write(catalog_fd, json.dumps(catalog).encode())
        os.close(catalog_fd)

        dest_dir = tempfile.mkdtemp()
        try:
            result = download_model(
                "test-model",
                catalog_path=catalog_path,
                dest_dir=dest_dir,
            )
            expected_path = os.path.join(dest_dir, "test-model.gguf")
            self.assertTrue(os.path.isfile(expected_path))
            with open(expected_path, "rb") as f:
                self.assertEqual(f.read(), content)
        finally:
            os.unlink(catalog_path)
            shutil.rmtree(dest_dir, ignore_errors=True)

    def test_download_model_not_found(self, mock_urlopen):
        with self.assertRaises(DownloadError):
            download_model("nonexistent-model-id")


@patch("runner.download.urllib.request.urlopen")
class TestDownloadLlamaBinary(unittest.TestCase):
    def test_download_llama_binary_extracts(self, mock_urlopen):
        zip_fd, zip_path = tempfile.mkstemp(suffix=".zip")
        os.close(zip_fd)
        try:
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.writestr("llama-server.exe", b"fake server binary")

            with open(zip_path, "rb") as f:
                zip_content = f.read()
            mock_urlopen.return_value = FakeResponse(zip_content)

            dest_dir = tempfile.mkdtemp()
            try:
                result = download_llama_binary(
                    dest_dir=dest_dir,
                    filename="llama-server.exe",
                )
                self.assertTrue(os.path.isfile(result))
                with open(result, "rb") as f:
                    self.assertEqual(f.read(), b"fake server binary")
                # Zip should be cleaned up (best effort on Windows where
                # file handles may linger briefly).
                if os.path.isfile(zip_path):
                    try:
                        os.unlink(zip_path)
                    except OSError:
                        pass
            finally:
                shutil.rmtree(dest_dir, ignore_errors=True)
        finally:
            if os.path.isfile(zip_path):
                os.unlink(zip_path)


if __name__ == "__main__":
    unittest.main()
