"""EdgeForge M1 — Hardware detection CLI.

Detects CPU, RAM, GPU, VRAM, and OS using each machine's own built-in
command-line tools:

  Windows: systeminfo, PowerShell Get-CimInstance, nvidia-smi
  Linux:   /etc/os-release, uname -m, /proc/cpuinfo, /proc/meminfo, lspci, nvidia-smi
  macOS:   sw_vers, sysctl, system_profiler, nvidia-smi (rare, e.g. eGPU)

Pure stdlib — no third-party packages, no C compiler, and nothing is tuned
to any particular laptop. Detection reads only the machine it runs on.

If detection fails or is unsure, the value is "unknown" and the entry is
marked ``uncertain: true``. We never guess silently.

The Linux and macOS detectors are tested against recorded sample outputs of
the real commands (see tests/fixtures/). They are NOT TESTED ON REAL
HARDWARE — this machine is Windows only. See README.md and
docs/running-on-any-laptop.md.

Usage:
    python cli/hardware_detect.py
    python cli/hardware_detect.py --profile laptop-16gb-4gb-vram
    python cli/hardware_detect.py --list-profiles
"""

import argparse
import json
import os
import platform
import re
import subprocess
import sys
from typing import Callable, Optional

Runner = Callable[[list[str]], str]
TextReader = Callable[[str], str]

_PROFILE_NAME_RE = re.compile(r"[A-Za-z0-9_.-]+\Z")

_HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(_HERE)
PROFILES_DIR = os.path.join(PROJECT_ROOT, "profiles")

# Usable VRAM ceiling: reserve ~10% of total for the system/display driver.
VRAM_RESERVE_FRACTION = 0.90


class OsInfo:
    def __init__(self, name: str, version: str, architecture: str, *,
                 source: str = "", uncertain: bool = False):
        self.name = name
        self.version = version
        self.architecture = architecture
        self.source = source
        self.uncertain = bool(uncertain)

    def to_dict(self):
        return {
            "name": self.name,
            "version": self.version,
            "architecture": self.architecture,
            "source": self.source,
            "uncertain": self.uncertain,
        }


class CpuInfo:
    def __init__(self, name: str, physical_cores: int, logical_cores: int, *,
                 source: str = "", uncertain: bool = False):
        self.name = name
        self.physical_cores = int(physical_cores)
        self.logical_cores = int(logical_cores)
        self.source = source
        self.uncertain = bool(uncertain)

    def to_dict(self):
        return {
            "name": self.name,
            "physical_cores": self.physical_cores,
            "logical_cores": self.logical_cores,
            "source": self.source,
            "uncertain": self.uncertain,
        }


class RamInfo:
    def __init__(self, total_gb: float, available_gb: Optional[float] = None, *,
                 source: str = "", uncertain: bool = False):
        self.total_gb = float(total_gb)
        self.available_gb = None if available_gb is None else float(available_gb)
        self.source = source
        self.uncertain = bool(uncertain)

    def to_dict(self):
        return {
            "total_gb": self.total_gb,
            "available_gb": self.available_gb,
            "source": self.source,
            "uncertain": self.uncertain,
        }


class GpuInfo:
    def __init__(self, name: str, vram_total_mb: Optional[int],
                 vram_usable_mb: Optional[int], *, source: str = "",
                 uncertain: bool = False, unified_memory: bool = False):
        self.name = name
        self.vram_total_mb = None if vram_total_mb is None else int(vram_total_mb)
        self.vram_usable_mb = None if vram_usable_mb is None else int(vram_usable_mb)
        self.source = source
        self.uncertain = bool(uncertain)
        self.unified_memory = bool(unified_memory)

    def to_dict(self):
        return {
            "name": self.name,
            "vram_total_mb": self.vram_total_mb,
            "vram_usable_mb": self.vram_usable_mb,
            "source": self.source,
            "uncertain": self.uncertain,
            "unified_memory": self.unified_memory,
        }


class HardwareSpec:
    def __init__(self, os: OsInfo, cpu: CpuInfo, ram: RamInfo, gpu: Optional[GpuInfo]):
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


# --------------------------------------------------------------------------- #
# Low-level helpers
# --------------------------------------------------------------------------- #

def _run(cmd: list[str]) -> str:
    """Run a command and return its stdout, or "" on any failure."""
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if result.returncode != 0:
            return ""
        return result.stdout
    except Exception:
        return ""


def _read_text(path: str) -> str:
    """Read a text file and return its contents, or "" on any failure."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def _extract_line(text: str, label: str) -> Optional[str]:
    """Return the value after 'Label: value' (systeminfo-style output)."""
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


def _extract_kb(text: str, label: str) -> int:
    """Extract a numeric kB value from '/proc/meminfo'-style 'Label: N kB'."""
    for line in text.splitlines():
        if line.startswith(label):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    return int(parts[1])
                except ValueError:
                    return 0
    return 0


def _parse_os_release(text: str) -> dict:
    """Parse /etc/os-release style KEY="VALUE" text into a dict."""
    data: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        data[key.strip()] = value.strip().strip('"')
    return data


# --------------------------------------------------------------------------- #
# Windows detectors
# --------------------------------------------------------------------------- #

def _powershell(command: str, run: Runner = _run) -> str:
    return run(["powershell", "-Command", command])


def detect_os_windows(run: Runner = _run) -> OsInfo:
    """Detect OS name, version, architecture via `systeminfo`."""
    text = run(["systeminfo"])
    if not text:
        return OsInfo("unknown", "unknown", "unknown",
                      source="systeminfo", uncertain=True)
    name = _extract_line(text, "OS Name") or "unknown"
    version = _extract_line(text, "OS Version") or "unknown"
    architecture = _extract_line(text, "System Type") or "unknown"
    uncertain = name == "unknown" or version == "unknown" or architecture == "unknown"
    return OsInfo(name, version, architecture, source="systeminfo",
                  uncertain=uncertain)


def detect_ram_windows(run: Runner = _run) -> RamInfo:
    """Detect total/available RAM in GB via `systeminfo`."""
    text = run(["systeminfo"])
    if not text:
        return RamInfo(0.0, None, source="systeminfo", uncertain=True)
    total_mb = _extract_mb(text, "Total Physical Memory")
    available_mb = _extract_mb(text, "Available Physical Memory")
    if total_mb <= 0:
        return RamInfo(0.0, None, source="systeminfo", uncertain=True)
    return RamInfo(total_mb / 1024.0,
                   (available_mb / 1024.0) if available_mb > 0 else None,
                   source="systeminfo")


def detect_cpu_windows(run: Runner = _run) -> CpuInfo:
    """Detect CPU via PowerShell Get-CimInstance Win32_Processor.

    `wmic` is removed from newer Windows builds, so we query
    Win32_Processor through PowerShell instead.
    """
    command = ("Get-CimInstance Win32_Processor | Select-Object "
               "Name,NumberOfCores,NumberOfLogicalProcessors | "
               "ConvertTo-Csv -NoTypeInformation")
    text = _powershell(command, run)
    if not text:
        return CpuInfo("unknown", 0, 0,
                       source="powershell Win32_Processor", uncertain=True)
    lines = [l for l in text.splitlines() if l.strip()]
    if len(lines) < 2:
        return CpuInfo("unknown", 0, 0,
                       source="powershell Win32_Processor", uncertain=True)
    parts = [p.strip().strip('"') for p in lines[1].split(",")]
    name = parts[0] if len(parts) > 0 and parts[0] else "unknown"
    physical = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
    logical = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 0
    if name in ("Name", "unknown"):
        name = "unknown"
        uncertain = True
    else:
        uncertain = False
    if logical == 0:
        logical = physical
    return CpuInfo(name, physical, logical,
                   source="powershell Win32_Processor", uncertain=uncertain)


def detect_gpu_nvidia_smi(run: Runner = _run) -> Optional[GpuInfo]:
    """Detect GPU name and VRAM via `nvidia-smi` (works on any platform)."""
    text = run(["nvidia-smi", "--query-gpu=name,memory.total",
                "--format=csv,noheader"])
    if not text:
        return None
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if not lines:
        return None
    parts = lines[0].split(",", 1)
    if len(parts) < 2:
        return None
    name = parts[0].strip() or "unknown"
    vram_str = parts[1].strip().replace(" MiB", "").replace("MiB", "").strip()
    try:
        vram_total_mb = int(vram_str)
    except ValueError:
        return None
    if vram_total_mb <= 0:
        return None
    return GpuInfo(name, vram_total_mb, int(vram_total_mb * VRAM_RESERVE_FRACTION),
                   source="nvidia-smi")


def detect_gpu_windows_fallback(run: Runner = _run) -> GpuInfo:
    """Fallback GPU name via PowerShell Get-CimInstance Win32_VideoController.

    Reports no VRAM (WMI exposes the name but not usable VRAM), so the entry
    is marked uncertain.
    """
    command = ("Get-CimInstance Win32_VideoController | Select-Object Name | "
               "ConvertTo-Csv -NoTypeInformation")
    text = _powershell(command, run)
    if not text:
        return GpuInfo("unknown", None, None,
                       source="powershell Win32_VideoController", uncertain=True)
    lines = [l for l in text.splitlines() if l.strip()]
    if len(lines) < 2:
        return GpuInfo("unknown", None, None,
                       source="powershell Win32_VideoController", uncertain=True)
    parts = [p.strip().strip('"') for p in lines[1].split(",")]
    name = parts[1] if len(parts) > 1 else parts[0]
    if not name or name == "Name":
        name = "unknown"
    return GpuInfo(name, None, None,
                   source="powershell Win32_VideoController", uncertain=True)


def detect_gpu_windows(run: Runner = _run) -> GpuInfo:
    """Detect GPU on Windows: nvidia-smi first, WMI fallback."""
    gpu = detect_gpu_nvidia_smi(run)
    if gpu is not None:
        return gpu
    return detect_gpu_windows_fallback(run)


# --------------------------------------------------------------------------- #
# Linux detectors
# --------------------------------------------------------------------------- #

def detect_os_linux(read_text: TextReader = _read_text,
                    run: Runner = _run) -> OsInfo:
    """Detect OS via /etc/os-release; architecture via uname -m."""
    data = _parse_os_release(read_text("/etc/os-release"))
    name = data.get("PRETTY_NAME") or data.get("NAME") or "unknown"
    version = data.get("VERSION_ID") or data.get("VERSION") or "unknown"
    architecture = run(["uname", "-m"]).strip() or "unknown"
    return OsInfo(name, version, architecture, source="/etc/os-release + uname -m",
                  uncertain=(name == "unknown"))


def detect_ram_linux(read_text: TextReader = _read_text) -> RamInfo:
    """Detect total/available RAM in GB via /proc/meminfo."""
    text = read_text("/proc/meminfo")
    if not text:
        return RamInfo(0.0, None, source="/proc/meminfo", uncertain=True)
    total_kb = _extract_kb(text, "MemTotal:")
    available_kb = _extract_kb(text, "MemAvailable:")
    if total_kb <= 0:
        return RamInfo(0.0, None, source="/proc/meminfo", uncertain=True)
    return RamInfo(total_kb / (1024.0 * 1024.0),
                   (available_kb / (1024.0 * 1024.0)) if available_kb > 0 else None,
                   source="/proc/meminfo")


def detect_cpu_linux(read_text: TextReader = _read_text) -> CpuInfo:
    """Detect CPU name/cores via /proc/cpuinfo."""
    text = read_text("/proc/cpuinfo")
    if not text:
        return CpuInfo("unknown", 0, 0, source="/proc/cpuinfo", uncertain=True)
    name = "unknown"
    for line in text.splitlines():
        if line.startswith("model name"):
            _, _, value = line.partition(":")
            name = value.strip() or "unknown"
            break
    logical = sum(1 for l in text.splitlines() if l.startswith("processor"))
    physical = 0
    for line in text.splitlines():
        if line.startswith("cpu cores"):
            _, _, value = line.partition(":")
            try:
                physical = int(value.strip())
            except ValueError:
                physical = 0
            break
    if physical <= 0:
        physical = logical
    uncertain = name == "unknown" or logical == 0
    return CpuInfo(name, physical, logical, source="/proc/cpuinfo",
                   uncertain=uncertain)


def _gpu_from_lspci(text: str) -> Optional[GpuInfo]:
    name = None
    for line in text.splitlines():
        low = line.lower()
        if (("vga compatible controller" in low)
                or ("3d controller" in low)
                or ("display controller" in low)):
            _, _, after = line.rpartition(":")
            candidate = after.strip()
            if candidate:
                name = candidate
            break
    if not name:
        return None
    return GpuInfo(name, None, None, source="lspci", uncertain=True)


def detect_gpu_linux(run: Runner = _run) -> GpuInfo:
    """Detect GPU on Linux: nvidia-smi first (NVIDIA), then lspci."""
    gpu = detect_gpu_nvidia_smi(run)
    if gpu is not None:
        return gpu
    text = run(["lspci"])
    if text:
        gpu = _gpu_from_lspci(text)
        if gpu is not None:
            return gpu
    return GpuInfo("unknown", None, None, source="nvidia-smi + lspci",
                   uncertain=True)


# --------------------------------------------------------------------------- #
# macOS detectors
# --------------------------------------------------------------------------- #

def _sysctl(key: str, run: Runner = _run) -> str:
    return run(["sysctl", "-n", key]).strip()


def detect_os_darwin(run: Runner = _run) -> OsInfo:
    """Detect OS via `sw_vers`; architecture via `uname -m`."""
    text = run(["sw_vers"])
    data: dict[str, str] = {}
    for line in text.splitlines():
        if ":" in line:
            key, _, value = line.partition(":")
            data[key.strip()] = value.strip()
    name = data.get("ProductName") or "unknown"
    version = data.get("ProductVersion") or "unknown"
    architecture = run(["uname", "-m"]).strip() or "unknown"
    return OsInfo(name, version, architecture, source="sw_vers + uname -m",
                  uncertain=(name == "unknown"))


def detect_ram_darwin(run: Runner = _run) -> RamInfo:
    """Detect total RAM in GB via `sysctl hw.memsize`.

    Available memory is not measured on macOS (reported as unknown).
    """
    raw = _sysctl("hw.memsize", run)
    try:
        total_gb = int(raw) / (1024.0 ** 3)
    except ValueError:
        return RamInfo(0.0, None, source="sysctl hw.memsize", uncertain=True)
    return RamInfo(total_gb, None,
                   source="sysctl hw.memsize (available not measured)")


def detect_cpu_darwin(run: Runner = _run) -> CpuInfo:
    """Detect CPU via `sysctl machdep.cpu.brand_string`, hw.ncpu, hw.physicalcpu."""
    name = _sysctl("machdep.cpu.brand_string", run) or "unknown"
    try:
        logical = int(_sysctl("hw.ncpu", run))
    except ValueError:
        logical = 0
    try:
        physical = int(_sysctl("hw.physicalcpu", run))
    except ValueError:
        physical = 0
    if physical <= 0:
        physical = logical
    return CpuInfo(name, physical, logical, source="sysctl",
                   uncertain=(name == "unknown"))


def _gpu_from_system_profiler(text: str) -> Optional[GpuInfo]:
    try:
        data = json.loads(text)
    except ValueError:
        return None
    entries = data.get("SPDisplaysDataType") or []
    if not entries:
        return None
    entry = entries[0]
    name = entry.get("_name") or entry.get("spdisplays_chip") or "unknown"
    # Apple Silicon shares system RAM with the GPU (unified memory): there is
    # no separate dedicated VRAM to report.
    unified = isinstance(name, str) and name.startswith("Apple")
    if unified:
        return GpuInfo(name, None, None,
                       source="system_profiler SPDisplaysDataType",
                       uncertain=False, unified_memory=True)
    return GpuInfo(name, None, None,
                   source="system_profiler SPDisplaysDataType", uncertain=True)


def detect_gpu_darwin(run: Runner = _run) -> GpuInfo:
    """Detect GPU on macOS: nvidia-smi first (rare), then system_profiler."""
    gpu = detect_gpu_nvidia_smi(run)
    if gpu is not None:
        return gpu
    text = run(["system_profiler", "SPDisplaysDataType", "-json"])
    if text:
        gpu = _gpu_from_system_profiler(text)
        if gpu is not None:
            return gpu
    return GpuInfo("unknown", None, None, source="nvidia-smi + system_profiler",
                   uncertain=True)


# --------------------------------------------------------------------------- #
# Platform dispatch
# --------------------------------------------------------------------------- #

def _detect_hardware_live() -> HardwareSpec:
    system = platform.system()
    if system == "Windows":
        return HardwareSpec(
            os=detect_os_windows(),
            cpu=detect_cpu_windows(),
            ram=detect_ram_windows(),
            gpu=detect_gpu_windows(),
        )
    if system == "Linux":
        return HardwareSpec(
            os=detect_os_linux(),
            cpu=detect_cpu_linux(),
            ram=detect_ram_linux(),
            gpu=detect_gpu_linux(),
        )
    if system == "Darwin":
        return HardwareSpec(
            os=detect_os_darwin(),
            cpu=detect_cpu_darwin(),
            ram=detect_ram_darwin(),
            gpu=detect_gpu_darwin(),
        )
    return HardwareSpec(
        os=OsInfo("unknown", "unknown", "unknown",
                  source="platform.system()", uncertain=True),
        cpu=CpuInfo("unknown", 0, 0, source="platform.system()", uncertain=True),
        ram=RamInfo(0.0, None, source="platform.system()", uncertain=True),
        gpu=GpuInfo("unknown", None, None, source="platform.system()",
                    uncertain=True),
    )


# --------------------------------------------------------------------------- #
# Simulated hardware profiles
# --------------------------------------------------------------------------- #

def list_profiles() -> list[str]:
    """Return the names of all simulated profiles in profiles/."""
    if not os.path.isdir(PROFILES_DIR):
        return []
    names = []
    for entry in os.listdir(PROFILES_DIR):
        full = os.path.join(PROFILES_DIR, entry)
        if entry.endswith(".json") and os.path.isfile(full):
            names.append(entry[:-len(".json")])
    return sorted(names)


def _safe_profile_path(name: str) -> str:
    if not _PROFILE_NAME_RE.fullmatch(name):
        raise ValueError(f"invalid profile name: {name!r}")
    return os.path.join(PROFILES_DIR, name + ".json")


def load_profile(name: str) -> dict:
    """Load a simulated hardware profile JSON file from profiles/."""
    with open(_safe_profile_path(name), "r", encoding="utf-8") as f:
        return json.load(f)


def _os_from_dict(data: dict) -> OsInfo:
    return OsInfo(data.get("name") or "unknown",
                  data.get("version") or "unknown",
                  data.get("architecture") or "unknown",
                  source=data.get("source") or "profile",
                  uncertain=bool(data.get("uncertain", False)))


def _cpu_from_dict(data: dict) -> CpuInfo:
    return CpuInfo(data.get("name") or "unknown",
                   data.get("physical_cores") or 0,
                   data.get("logical_cores") or 0,
                   source=data.get("source") or "profile",
                   uncertain=bool(data.get("uncertain", False)))


def _ram_from_dict(data: dict) -> RamInfo:
    return RamInfo(data.get("total_gb") or 0.0,
                   data.get("available_gb"),
                   source=data.get("source") or "profile",
                   uncertain=bool(data.get("uncertain", False)))


def _gpu_from_dict(data: Optional[dict]) -> Optional[GpuInfo]:
    if data is None:
        return None
    return GpuInfo(data.get("name") or "unknown",
                   data.get("vram_total_mb"),
                   data.get("vram_usable_mb"),
                   source=data.get("source") or "profile",
                   uncertain=bool(data.get("uncertain", False)),
                   unified_memory=bool(data.get("unified_memory", False)))


def hardware_from_profile(data: dict) -> HardwareSpec:
    """Build a HardwareSpec from a profile dict (same shape as to_dict)."""
    return HardwareSpec(
        os=_os_from_dict(data.get("os") or {}),
        cpu=_cpu_from_dict(data.get("cpu") or {}),
        ram=_ram_from_dict(data.get("ram") or {}),
        gpu=_gpu_from_dict(data.get("gpu")),
    )


def detect_hardware(profile: Optional[str] = None) -> HardwareSpec:
    """Detect the full hardware spec of the local machine.

    If ``profile`` is given, load the simulated profile from profiles/
    instead of detecting the live machine — useful for testing and demos
    on hardware you do not own.
    """
    if profile is not None:
        return hardware_from_profile(load_profile(profile))
    return _detect_hardware_live()


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python cli/hardware_detect.py",
        description="Detect local hardware (OS, CPU, RAM, GPU, VRAM), "
                    "or simulate a profile from profiles/.",
    )
    parser.add_argument("--profile", metavar="NAME",
                        help="use a simulated profile from profiles/ "
                             "instead of detecting the live machine")
    parser.add_argument("--list-profiles", action="store_true",
                        help="list available simulated profile names and exit")
    args = parser.parse_args(argv)

    if args.list_profiles:
        for name in list_profiles():
            print(name)
        return 0

    spec = detect_hardware(profile=args.profile)
    print(spec.to_json())
    return 0


if __name__ == "__main__":
    sys.exit(main())
