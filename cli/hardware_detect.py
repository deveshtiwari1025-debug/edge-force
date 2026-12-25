"""EdgeForge M1 — Hardware detection CLI.

Detects CPU, RAM, GPU, VRAM, and OS using Windows command-line tools
(systeminfo, wmic, nvidia-smi). Pure stdlib — no third-party packages needed,
and no C compiler required.

Usage:
    python cli/hardware_detect.py
"""

import json
import subprocess
import sys


class OsInfo:
    def __init__(self, name: str, version: str, architecture: str):
        self.name = name
        self.version = version
        self.architecture = architecture

    def to_dict(self):
        return {"name": self.name, "version": self.version, "architecture": self.architecture}


class CpuInfo:
    def __init__(self, name: str, physical_cores: int, logical_cores: int):
        self.name = name
        self.physical_cores = physical_cores
        self.logical_cores = logical_cores

    def to_dict(self):
        return {
            "name": self.name,
            "physical_cores": self.physical_cores,
            "logical_cores": self.logical_cores,
        }


class RamInfo:
    def __init__(self, total_gb: float, available_gb: float):
        self.total_gb = total_gb
        self.available_gb = available_gb

    def to_dict(self):
        return {"total_gb": self.total_gb, "available_gb": self.available_gb}


class GpuInfo:
    def __init__(self, name: str, vram_total_mb: int, vram_usable_mb: int):
        self.name = name
        self.vram_total_mb = vram_total_mb
        self.vram_usable_mb = vram_usable_mb

    def to_dict(self):
        return {
            "name": self.name,
            "vram_total_mb": self.vram_total_mb,
            "vram_usable_mb": self.vram_usable_mb,
        }


class HardwareSpec:
    def __init__(self, os: OsInfo, cpu: CpuInfo, ram: RamInfo, gpu: GpuInfo | None):
        self.os = os
        self.cpu = cpu
        self.ram = ram
        self.gpu = gpu

    def to_dict(self):
        return {
            "os": self.os.to_dict(),
            "cpu": self.cpu.to_dict(),
            "ram": self.ram.to_dict(),
            "gpu": self.gpu.to_dict() if self.gpu else None,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)


def _run(cmd: list[str]) -> str:
    """Run a command and return its stdout as text, or empty string on failure."""
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if result.returncode != 0:
            return ""
        return result.stdout
    except Exception:
        return ""


def _extract_line(text: str, label: str) -> str | None:
    """Extract the value after 'Label: value' from systeminfo-style output."""
    for line in text.splitlines():
        if line.startswith(label):
            parts = line.split(":", 1)
            if len(parts) == 2:
                return parts[1].strip()
    return None


def _extract_mb(text: str, label: str) -> int:
    """Extract a numeric MB value from a 'Label: N MB' line."""
    value = _extract_line(text, label)
    if value is None:
        return 0
    cleaned = value.replace("MB", "").replace(",", "").strip()
    try:
        return int(cleaned)
    except ValueError:
        return 0


def detect_os() -> OsInfo:
    """Detect OS name, version, and architecture via `systeminfo`."""
    text = _run(["systeminfo"])
    if not text:
        return OsInfo("Unknown", "Unknown", "Unknown")

    name = _extract_line(text, "OS Name") or "Unknown"
    version = _extract_line(text, "OS Version") or "Unknown"
    architecture = _extract_line(text, "System Type") or "Unknown"
    return OsInfo(name, version, architecture)


def detect_ram() -> RamInfo:
    """Detect total and available physical memory (RAM) in GB via `systeminfo`."""
    text = _run(["systeminfo"])
    if not text:
        return RamInfo(0.0, 0.0)

    total_mb = _extract_mb(text, "Total Physical Memory")
    available_mb = _extract_mb(text, "Available Physical Memory")
    return RamInfo(total_mb / 1024.0, available_mb / 1024.0)


def detect_cpu() -> CpuInfo:
    """Detect CPU name, physical cores, logical cores via PowerShell CIM.

    `wmic` is removed from newer Windows 11 builds, so we query
    Win32_Processor through PowerShell instead.
    """
    text = _run(
        [
            "powershell",
            "-Command",
            "Get-CimInstance Win32_Processor | Select-Object "
            "Name,NumberOfCores,NumberOfLogicalProcessors | ConvertTo-Csv -NoTypeInformation",
        ]
    )
    if not text:
        return CpuInfo("Unknown", 0, 0)

    lines = [l for l in text.splitlines() if l.strip()]
    if len(lines) < 2:
        return CpuInfo("Unknown", 0, 0)

    # CSV output: header "Name","NumberOfCores","NumberOfLogicalProcessors"
    # data line:  "AMD Ryzen 7 7435HS                             ","8","16"
    data_line = lines[1]
    parts = [p.strip().strip('"') for p in data_line.split(",")]

    name = parts[0] if len(parts) > 0 and parts[0] else "Unknown"
    physical_cores = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
    logical_cores = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 0

    if name == "Name":
        name = "Unknown"
    if logical_cores == 0:
        logical_cores = physical_cores

    return CpuInfo(name, physical_cores, logical_cores)


def detect_gpu_nvidia_smi() -> GpuInfo | None:
    """Detect GPU name and VRAM via `nvidia-smi` (NVIDIA only)."""
    text = _run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total",
            "--format=csv,noheader",
        ]
    )
    if not text:
        return None

    line = text.splitlines()[0].strip() if text.splitlines() else ""
    if not line:
        return None

    parts = line.split(",", 1)
    if len(parts) < 2:
        return None

    name = parts[0].strip()
    vram_str = parts[1].strip().replace(" MiB", "").replace("MiB", "").strip()
    try:
        vram_total_mb = int(vram_str)
    except ValueError:
        return None

    vram_usable_mb = int(vram_total_mb * 0.90)  # reserve ~10% for system
    return GpuInfo(name, vram_total_mb, vram_usable_mb)


def detect_gpu_wmic() -> GpuInfo | None:
    """Fallback: detect GPU name via `wmic` (no VRAM info)."""
    text = _run(["wmic", "path", "win32_VideoController", "get", "Name", "/format:csv"])
    if not text:
        return None

    lines = [l for l in text.splitlines() if l.strip() and "NodeName" not in l]
    if len(lines) < 2:
        return None

    parts = lines[1].split(",")
    name = parts[1].strip() if len(parts) > 1 else ""
    if not name or name == "Name":
        return None

    return GpuInfo(name, 0, 0)


def detect_gpu() -> GpuInfo | None:
    """Detect GPU: try nvidia-smi first, fall back to wmic."""
    gpu = detect_gpu_nvidia_smi()
    if gpu is not None:
        return gpu
    return detect_gpu_wmic()


def detect_hardware() -> HardwareSpec:
    """Detect the full hardware spec of the local machine."""
    return HardwareSpec(
        os=detect_os(),
        cpu=detect_cpu(),
        ram=detect_ram(),
        gpu=detect_gpu(),
    )


def main() -> None:
    spec = detect_hardware()
    print(spec.to_json())


if __name__ == "__main__":
    main()
