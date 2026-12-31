"""Unit tests for EdgeForge M1 hardware detection (cross-platform).

Windows detectors are exercised against live fixtures (this machine runs
Windows, so the live smoke test runs the real commands). Linux and macOS
detectors are tested against recorded sample outputs of the real commands
in tests/fixtures/ — they are NOT TESTED ON REAL HARDWARE; this machine is
Windows only. See README.md and docs/running-on-any-laptop.md.

All detector behaviour is also exercised against the 6 simulated profiles
in profiles/, so these tests pass on any machine, not only the one that
runs them.

Run with:  .venv/Scripts/python.exe -m pytest tests/test_hardware.py -v
           (or: python -m unittest tests.test_hardware)
"""

import json
import os
import unittest

import pytest

from cli.hardware_detect import (
    CpuInfo,
    GpuInfo,
    HardwareSpec,
    OsInfo,
    RamInfo,
    _extract_kb,
    _extract_line,
    _extract_mb,
    _parse_os_release,
    detect_cpu_darwin,
    detect_cpu_linux,
    detect_cpu_windows,
    detect_gpu_darwin,
    detect_gpu_linux,
    detect_gpu_nvidia_smi,
    detect_gpu_windows,
    detect_gpu_windows_fallback,
    detect_hardware,
    detect_os_darwin,
    detect_os_linux,
    detect_os_windows,
    detect_ram_darwin,
    detect_ram_linux,
    detect_ram_windows,
    hardware_from_profile,
    list_profiles,
    load_profile,
)

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")
EXPECTED_PROFILES = [
    "cpu-only-8gb",
    "laptop-16gb-4gb-vram",
    "laptop-16gb-8gb-vram",
    "desktop-32gb-24gb-vram",
    "apple-m-16gb-unified",
    "workstation-64gb-48gb-vram",
]


def _fixture(name: str) -> str:
    with open(os.path.join(FIXTURES, name), "r", encoding="utf-8") as f:
        return f.read()


def _runner(table: dict, sysctl_table: dict | None = None):
    """Fake subprocess runner: table maps tuple(cmd) -> output text.

    The key ("powershell", "-Command", "ANY") matches any PowerShell call.
    If sysctl_table is given, ``sysctl -n <key>`` looks up cmd[2] in it.
    Any command not matched returns "".
    """

    def run(cmd: list[str]) -> str:
        key = tuple(cmd)
        if key in table:
            return table[key]
        if (
            len(cmd) >= 2
            and cmd[0] == "powershell"
            and cmd[1] == "-Command"
            and ("powershell", "-Command", "ANY") in table
        ):
            return table[("powershell", "-Command", "ANY")]
        if (
            sysctl_table is not None
            and len(cmd) == 3
            and cmd[0] == "sysctl"
            and cmd[1] == "-n"
        ):
            return sysctl_table.get(cmd[2], "") + "\n"
        return ""

    return run


# --------------------------------------------------------------------------- #
# Parsing helpers
# --------------------------------------------------------------------------- #

class TestExtractHelpers(unittest.TestCase):
    def test_extract_line_parses_label_value(self):
        text = "OS Name:                   Microsoft Windows 10\nOS Version: 10.0.19045\n"
        self.assertEqual(_extract_line(text, "OS Name"), "Microsoft Windows 10")
        self.assertEqual(_extract_line(text, "OS Version"), "10.0.19045")
        self.assertIsNone(_extract_line(text, "Missing Label"))

    def test_extract_mb_parses_memory_values(self):
        text = "Total Physical Memory:     16,384 MB\n"
        self.assertEqual(_extract_mb(text, "Total Physical Memory"), 16384)
        self.assertEqual(_extract_mb(text, "Missing Label"), 0)

    def test_extract_kb_parses_meminfo(self):
        text = "MemTotal:       16384000 kB\nMemAvailable:   12000000 kB\n"
        self.assertEqual(_extract_kb(text, "MemTotal:"), 16384000)
        self.assertEqual(_extract_kb(text, "MemAvailable:"), 12000000)
        self.assertEqual(_extract_kb(text, "Missing:"), 0)

    def test_parse_os_release(self):
        text = _fixture("linux_etc_os-release")
        data = _parse_os_release(text)
        self.assertEqual(data["PRETTY_NAME"], "Ubuntu 22.04.3 LTS")
        self.assertEqual(data["VERSION_ID"], "22.04")
        self.assertEqual(data["NAME"], "Ubuntu")


# --------------------------------------------------------------------------- #
# Linux detectors (tested with fixtures; NOT TESTED ON REAL HARDWARE)
# --------------------------------------------------------------------------- #

class TestLinuxDetection(unittest.TestCase):
    def setUp(self):
        self.run = _runner(
            {
                ("uname", "-m"): "x86_64\n",
                ("nvidia-smi", "--query-gpu=name,memory.total",
                 "--format=csv,noheader"): _fixture("linux_nvidia-smi"),
                ("lspci",): _fixture("linux_lspci_amd"),
            }
        )

    def test_os_from_etc_os_release(self):
        os_info = detect_os_linux(
            read_text=lambda path: _fixture("linux_etc_os-release"),
            run=self.run,
        )
        self.assertEqual(os_info.name, "Ubuntu 22.04.3 LTS")
        self.assertEqual(os_info.version, "22.04")
        self.assertEqual(os_info.architecture, "x86_64")
        self.assertFalse(os_info.uncertain)

    def test_ram_from_proc_meminfo(self):
        ram = detect_ram_linux(read_text=lambda path: _fixture("linux_proc_meminfo"))
        self.assertEqual(ram.total_gb, 16.0)
        self.assertEqual(ram.available_gb, 12.0)
        self.assertFalse(ram.uncertain)

    def test_cpu_from_proc_cpuinfo(self):
        cpu = detect_cpu_linux(read_text=lambda path: _fixture("linux_proc_cpuinfo"))
        self.assertIn("Intel", cpu.name)
        self.assertEqual(cpu.physical_cores, 6)
        self.assertEqual(cpu.logical_cores, 3)  # fixture has 3 processor blocks
        self.assertFalse(cpu.uncertain)

    def test_gpu_nvidia_smi_on_linux(self):
        gpu = detect_gpu_nvidia_smi(run=self.run)
        self.assertIsNotNone(gpu)
        self.assertIn("GeForce GTX 1650", gpu.name)
        self.assertEqual(gpu.vram_total_mb, 4096)
        self.assertEqual(gpu.vram_usable_mb, 3686)  # 90% of 4096
        self.assertFalse(gpu.uncertain)

    def test_gpu_lspci_amd_when_nvidia_smi_fails(self):
        run = _runner(
            {
                ("nvidia-smi", "--query-gpu=name,memory.total",
                 "--format=csv,noheader"): "",
                ("lspci",): _fixture("linux_lspci_amd"),
            }
        )
        gpu = detect_gpu_linux(run=run)
        self.assertIn("AMD", gpu.name)
        self.assertIsNone(gpu.vram_total_mb)  # lspci exposes no usable VRAM
        self.assertTrue(gpu.uncertain)

    def test_gpu_lspci_intel(self):
        run = _runner(
            {
                ("nvidia-smi", "--query-gpu=name,memory.total",
                 "--format=csv,noheader"): "",
                ("lspci",): _fixture("linux_lspci_intel"),
            }
        )
        gpu = detect_gpu_linux(run=run)
        self.assertIn("Intel", gpu.name)
        self.assertTrue(gpu.uncertain)

    def test_gpu_unknown_when_all_commands_fail(self):
        run = _runner(
            {
                ("nvidia-smi", "--query-gpu=name,memory.total",
                 "--format=csv,noheader"): "",
                ("lspci",): "",
            }
        )
        gpu = detect_gpu_linux(run=run)
        self.assertEqual(gpu.name, "unknown")
        self.assertTrue(gpu.uncertain)

    def test_detectors_return_unknown_on_failure(self):
        os_info = detect_os_linux(read_text=lambda path: "")
        self.assertEqual(os_info.name, "unknown")
        self.assertTrue(os_info.uncertain)

        ram = detect_ram_linux(read_text=lambda path: "")
        self.assertEqual(ram.total_gb, 0.0)
        self.assertIsNone(ram.available_gb)
        self.assertTrue(ram.uncertain)

        cpu = detect_cpu_linux(read_text=lambda path: "")
        self.assertEqual(cpu.name, "unknown")
        self.assertTrue(cpu.uncertain)


# --------------------------------------------------------------------------- #
# macOS detectors (tested with fixtures; NOT TESTED ON REAL HARDWARE)
# --------------------------------------------------------------------------- #

class TestDarwinDetection(unittest.TestCase):
    def setUp(self):
        sysctl_text = _fixture("macos_sysctl_hw")
        self.sysctl_table = {}
        for line in sysctl_text.splitlines():
            if ":" in line:
                key, _, value = line.partition(":")
                self.sysctl_table[key.strip()] = value.strip()
        self.run = _runner(
            {
                ("sw_vers",): _fixture("macos_sw_vers"),
                ("uname", "-m"): "arm64\n",
                ("system_profiler", "SPDisplaysDataType", "-json"):
                    _fixture("macos_system_profiler_apple_silicon.json"),
            },
            sysctl_table=self.sysctl_table,
        )

    def test_os_from_sw_vers(self):
        os_info = detect_os_darwin(run=self.run)
        self.assertEqual(os_info.name, "macOS")
        self.assertEqual(os_info.version, "15.4")
        self.assertEqual(os_info.architecture, "arm64")

    def test_ram_from_sysctl_hw_memsize(self):
        ram = detect_ram_darwin(run=self.run)
        self.assertEqual(ram.total_gb, 16.0)  # 17179869184 bytes
        self.assertIsNone(ram.available_gb)   # not measured on macOS
        self.assertFalse(ram.uncertain)

    def test_cpu_from_sysctl(self):
        cpu = detect_cpu_darwin(run=self.run)
        self.assertEqual(cpu.name, "Apple M1 Pro")
        self.assertEqual(cpu.logical_cores, 8)
        self.assertEqual(cpu.physical_cores, 4)

    def test_gpu_apple_silicon_unified_memory(self):
        gpu = detect_gpu_darwin(run=self.run)
        self.assertEqual(gpu.name, "Apple M1 Pro")
        self.assertTrue(gpu.unified_memory)
        self.assertIsNone(gpu.vram_total_mb)  # shared with system RAM
        self.assertFalse(gpu.uncertain)

    def test_gpu_intel_mac_amd_dgpu(self):
        run = _runner(
            {
                ("nvidia-smi", "--query-gpu=name,memory.total",
                 "--format=csv,noheader"): "",
                ("system_profiler", "SPDisplaysDataType", "-json"):
                    _fixture("macos_system_profiler_intel_amd.json"),
            }
        )
        gpu = detect_gpu_darwin(run=run)
        self.assertIn("AMD Radeon Pro 560X", gpu.name)
        self.assertTrue(gpu.uncertain)  # discrete VRAM size not exposed here

    def test_gpu_unknown_when_all_commands_fail(self):
        run = _runner(
            {
                ("nvidia-smi", "--query-gpu=name,memory.total",
                 "--format=csv,noheader"): "",
                ("system_profiler", "SPDisplaysDataType", "-json"): "",
            }
        )
        gpu = detect_gpu_darwin(run=run)
        self.assertEqual(gpu.name, "unknown")
        self.assertTrue(gpu.uncertain)

    def test_detectors_return_unknown_on_failure(self):
        os_info = detect_os_darwin(run=_runner({("sw_vers",): "", ("uname", "-m"): ""}))
        self.assertEqual(os_info.name, "unknown")
        self.assertTrue(os_info.uncertain)


# --------------------------------------------------------------------------- #
# Windows detectors (parsers tested with fixtures here; live smoke test below)
# --------------------------------------------------------------------------- #

class TestWindowsParsers(unittest.TestCase):
    def test_os_from_systeminfo_fixture(self):
        run = _runner({("systeminfo",): _fixture("windows_systeminfo.txt")})
        os_info = detect_os_windows(run=run)
        self.assertEqual(os_info.name, "Microsoft Windows 11 Pro")
        self.assertEqual(os_info.version, "10.0.22631 N/A Build 22631")
        self.assertEqual(os_info.architecture, "x64-based PC")

    def test_ram_from_systeminfo_fixture(self):
        run = _runner({("systeminfo",): _fixture("windows_systeminfo.txt")})
        ram = detect_ram_windows(run=run)
        self.assertEqual(ram.total_gb, 16.0)
        self.assertEqual(ram.available_gb, 8.0)

    def test_cpu_from_powershell_fixture(self):
        fixture = ('"Name","NumberOfCores","NumberOfLogicalProcessors"\n'
                   '"Intel(R) Core(TM) i7-10750H CPU @ 2.60GHz","6","12"\n')
        run = _runner({("powershell", "-Command", "ANY"): fixture})
        cpu = detect_cpu_windows(run=run)
        self.assertIn("Intel", cpu.name)
        self.assertEqual(cpu.physical_cores, 6)
        self.assertEqual(cpu.logical_cores, 12)

    def test_gpu_windows_fallback_when_nvidia_smi_missing(self):
        fixture = ('"Name"\n"Generic Discrete GPU"\n')
        run = _runner(
            {
                ("nvidia-smi", "--query-gpu=name,memory.total",
                 "--format=csv,noheader"): "",
                ("powershell", "-Command", "ANY"): fixture,
            }
        )
        gpu = detect_gpu_windows(run=run)
        self.assertEqual(gpu.name, "Generic Discrete GPU")
        self.assertIsNone(gpu.vram_total_mb)  # WMI exposes no usable VRAM
        self.assertTrue(gpu.uncertain)

    def test_gpu_unknown_when_all_commands_fail(self):
        run = _runner(
            {
                ("nvidia-smi", "--query-gpu=name,memory.total",
                 "--format=csv,noheader"): "",
                ("powershell", "-Command", "ANY"): "",
            }
        )
        gpu = detect_gpu_windows(run=run)
        self.assertEqual(gpu.name, "unknown")
        self.assertTrue(gpu.uncertain)


# --------------------------------------------------------------------------- #
# Live smoke test (runs real commands; only meaningful on this Windows machine)
# --------------------------------------------------------------------------- #

class TestLiveDetectionSmoke(unittest.TestCase):
    def test_detect_hardware_returns_typed_spec(self):
        spec = detect_hardware()
        self.assertIsInstance(spec, HardwareSpec)
        self.assertIsInstance(spec.os, OsInfo)
        self.assertIsInstance(spec.cpu, CpuInfo)
        self.assertIsInstance(spec.ram, RamInfo)
        self.assertIsInstance(spec.os.name, str)
        self.assertIsInstance(spec.cpu.name, str)
        self.assertGreaterEqual(spec.cpu.logical_cores, 0)
        self.assertGreaterEqual(spec.ram.total_gb, 0.0)
        if spec.gpu is not None:
            self.assertIsInstance(spec.gpu.name, str)
            self.assertIsInstance(spec.gpu.uncertain, bool)


# --------------------------------------------------------------------------- #
# Simulated profiles (tests run against all 6, on any machine)
# --------------------------------------------------------------------------- #

class TestProfiles(unittest.TestCase):
    def test_exactly_the_six_profiles_exist(self):
        self.assertEqual(sorted(list_profiles()), sorted(EXPECTED_PROFILES))

    def test_profile_specific_shapes(self):
        cpu_only = detect_hardware(profile="cpu-only-8gb")
        self.assertIsNone(cpu_only.gpu)
        self.assertEqual(cpu_only.ram.total_gb, 8.0)

        apple = detect_hardware(profile="apple-m-16gb-unified")
        self.assertIsNotNone(apple.gpu)
        self.assertTrue(apple.gpu.unified_memory)
        self.assertIsNone(apple.gpu.vram_total_mb)
        self.assertEqual(apple.ram.total_gb, 16.0)

        workstation = detect_hardware(profile="workstation-64gb-48gb-vram")
        self.assertIsNotNone(workstation.gpu)
        self.assertFalse(workstation.gpu.unified_memory)
        self.assertEqual(workstation.ram.total_gb, 64.0)


@pytest.mark.parametrize("profile_name", EXPECTED_PROFILES)
def test_profile_loads_and_round_trips(profile_name):
    data = load_profile(profile_name)
    assert data.get("name") == profile_name
    for section in ("os", "cpu", "ram", "gpu"):
        assert section in data
    spec = hardware_from_profile(data)
    # Round-trip: the four hardware sections must survive load -> spec -> dict.
    expected = {k: data[k] for k in ("os", "cpu", "ram", "gpu")}
    assert spec.to_dict() == expected


@pytest.mark.parametrize("profile_name", EXPECTED_PROFILES)
def test_detect_hardware_profile_returns_typed_spec(profile_name):
    spec = detect_hardware(profile=profile_name)
    assert isinstance(spec, HardwareSpec)
    assert spec.os.source == "profile"
    assert spec.cpu.source == "profile"
    assert spec.ram.source == "profile"
    if spec.gpu is not None:
        assert spec.gpu.source == "profile"
    # Values must come from the profile, never be guessed at zero.
    assert spec.ram.total_gb > 0.0
    assert spec.cpu.logical_cores >= 0


if __name__ == "__main__":
    unittest.main()
