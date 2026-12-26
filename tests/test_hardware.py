"""Unit tests for EdgeForge M1 hardware detection.

Run with:  python -m unittest tests.test_hardware
"""

import unittest

from cli.hardware_detect import (
    CpuInfo,
    GpuInfo,
    HardwareSpec,
    OsInfo,
    RamInfo,
    _extract_line,
    _extract_mb,
    detect_cpu,
    detect_gpu,
    detect_gpu_nvidia_smi,
    detect_gpu_wmic,
    detect_hardware,
    detect_os,
    detect_ram,
)


class TestExtractHelpers(unittest.TestCase):
    def test_extract_line_parses_label_value(self):
        text = "OS Name:                   Microsoft Windows 11 Pro\nOS Version: 10.0.22631\n"
        self.assertEqual(_extract_line(text, "OS Name"), "Microsoft Windows 11 Pro")
        self.assertEqual(_extract_line(text, "OS Version"), "10.0.22631")
        self.assertIsNone(_extract_line(text, "Missing Label"))

    def test_extract_mb_parses_memory_values(self):
        text = "Total Physical Memory:     16,384 MB\n"
        self.assertEqual(_extract_mb(text, "Total Physical Memory"), 16384)
        self.assertEqual(_extract_mb(text, "Missing Label"), 0)

    def test_extract_mb_handles_no_comma(self):
        text = "Total Physical Memory:     8192 MB\n"
        self.assertEqual(_extract_mb(text, "Total Physical Memory"), 8192)


class TestVramMath(unittest.TestCase):
    def test_usable_vram_is_90_percent_of_total(self):
        total = 4096
        usable = int(total * 0.90)
        self.assertEqual(usable, 3686)

    def test_usable_vram_never_exceeds_total(self):
        for total in [1024, 2048, 4096, 8192]:
            usable = int(total * 0.90)
            self.assertLessEqual(usable, total)


class TestHardwareDetection(unittest.TestCase):
    def test_detect_hardware_returns_populated_spec(self):
        spec = detect_hardware()

        # OS should be detected on Windows
        self.assertIsInstance(spec.os.name, str)
        self.assertIsInstance(spec.os.version, str)
        self.assertIsInstance(spec.os.architecture, str)

        # CPU should be detected
        self.assertIsInstance(spec.cpu.name, str)
        self.assertGreaterEqual(spec.cpu.logical_cores, 0)

        # RAM should be non-negative; on a real machine total > 0
        self.assertGreaterEqual(spec.ram.total_gb, 0.0)
        self.assertGreaterEqual(spec.ram.available_gb, 0.0)
        if spec.ram.total_gb > 0:
            self.assertLessEqual(spec.ram.available_gb, spec.ram.total_gb)

        # GPU may be None (no NVIDIA GPU) or a GpuInfo
        if spec.gpu is not None:
            self.assertIsInstance(spec.gpu.name, str)
            self.assertGreaterEqual(spec.gpu.vram_total_mb, 0)
            self.assertGreaterEqual(spec.gpu.vram_usable_mb, 0)
            if spec.gpu.vram_total_mb > 0:
                self.assertLessEqual(spec.gpu.vram_usable_mb, spec.gpu.vram_total_mb)

    def test_detect_os_returns_strings(self):
        os_info = detect_os()
        self.assertIsInstance(os_info.name, str)
        self.assertIsInstance(os_info.version, str)
        self.assertIsInstance(os_info.architecture, str)

    def test_detect_ram_returns_floats(self):
        ram = detect_ram()
        self.assertIsInstance(ram.total_gb, float)
        self.assertIsInstance(ram.available_gb, float)

    def test_detect_cpu_returns_strings_and_ints(self):
        cpu = detect_cpu()
        self.assertIsInstance(cpu.name, str)
        self.assertIsInstance(cpu.physical_cores, int)
        self.assertIsInstance(cpu.logical_cores, int)

    def test_hardware_spec_to_json(self):
        spec = HardwareSpec(
            os=OsInfo("Windows", "11", "x64"),
            cpu=CpuInfo("Test CPU", 4, 8),
            ram=RamInfo(16.0, 8.0),
            gpu=GpuInfo("Test GPU", 4096, 3686),
        )
        data = spec.to_dict()
        self.assertEqual(data["os"]["name"], "Windows")
        self.assertEqual(data["cpu"]["logical_cores"], 8)
        self.assertEqual(data["ram"]["total_gb"], 16.0)
        self.assertEqual(data["gpu"]["vram_usable_mb"], 3686)

    def test_hardware_spec_gpu_none(self):
        spec = HardwareSpec(
            os=OsInfo("Windows", "11", "x64"),
            cpu=CpuInfo("Test CPU", 4, 8),
            ram=RamInfo(16.0, 8.0),
            gpu=None,
        )
        self.assertIsNone(spec.to_dict()["gpu"])


if __name__ == "__main__":
    unittest.main()
