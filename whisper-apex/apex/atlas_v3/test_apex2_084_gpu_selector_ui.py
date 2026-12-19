"""Tests for apex/atlas_v3/gpu_selector_ui.py (APEX2-084-R2).

Run: python apex\\atlas_v3\\test_apex2_084_gpu_selector_ui.py
Prints: APEX2-084-R2 PASS
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from apex.atlas_v3 import gpu_selector_ui as ui  # noqa: E402


def _nvidia(text):
    return lambda argv: text


def _vulkan(text):
    return lambda argv: text


def _failing(argv):
    raise ui.SelectorError(f"{argv[0]} not found")


class ParsingTests(unittest.TestCase):
    def test_parse_nvidia_smi_creates_cuda_devices(self):
        (d,) = ui.parse_nvidia_smi("0, NVIDIA GeForce RTX 4070, 12288\n")
        self.assertEqual(d.device_id, "cuda:0")
        self.assertEqual(d.vendor, "nvidia")
        self.assertEqual(d.backend, "CUDA")
        self.assertEqual(d.vram_mib, 12288.0)
        self.assertTrue(d.available)

    def test_parse_multiple_nvidia_cards(self):
        text = "0, NVIDIA GeForce RTX 4090, 24576\n1, NVIDIA RTX A4000, 16384\n"
        devices = ui.parse_nvidia_smi(text)
        self.assertEqual([d.device_id for d in devices], ["cuda:0", "cuda:1"])
        self.assertEqual(devices[1].vram_mib, 16384.0)

    def test_nvidia_missing_memory_becomes_none(self):
        (d,) = ui.parse_nvidia_smi("0, NVIDIA RTX 3050, [N/A]\n")
        self.assertIsNone(d.vram_mib)

    def test_nvidia_bad_field_count_raises(self):
        with self.assertRaises(ui.SelectorError):
            ui.parse_nvidia_smi("0, NVIDIA RTX 3050\n")

    def test_nvidia_bad_index_raises(self):
        with self.assertRaises(ui.SelectorError):
            ui.parse_nvidia_smi("zero, NVIDIA RTX 3050, 8192\n")

    def test_nvidia_bad_memory_raises(self):
        with self.assertRaises(ui.SelectorError):
            ui.parse_nvidia_smi("0, NVIDIA RTX 3050, lots\n")

    def test_nvidia_blank_lines_ignored(self):
        self.assertEqual(ui.parse_nvidia_smi("\n \n"), [])

    def test_parse_vulkaninfo_finds_intel_igpu(self):
        text = "GPU0:\n\tdeviceName = Intel(R) Iris(R) Xe Graphics\n\tdeviceType = IntegratedGpu\n"
        (d,) = ui.parse_vulkaninfo(text)
        self.assertEqual(d.device_id, "vulkan:0")
        self.assertEqual(d.vendor, "intel")
        self.assertEqual(d.backend, "Intel Vulkan")
        self.assertIn("Intel", d.name)

    def test_parse_vulkaninfo_ignores_other_keys(self):
        text = "deviceName = \napiVersion = 1.3.0\n"
        self.assertEqual(ui.parse_vulkaninfo(text), [])

    def test_parse_vulkaninfo_amd_and_other_vendors(self):
        text = "deviceName = AMD Radeon RX 7800 XT\ndeviceName = llvmpipe (LLVM 15)\n"
        devices = ui.parse_vulkaninfo(text)
        self.assertEqual(devices[0].vendor, "amd")
        self.assertEqual(devices[0].backend, "AMD Vulkan")
        self.assertEqual(devices[1].vendor, "other")
        self.assertEqual(devices[1].backend, "Vulkan")


class DiscoveryTests(unittest.TestCase):
    def test_discovers_nvidia_and_intel_together(self):
        devices = ui.discover_devices(
            _nvidia("0, NVIDIA GeForce RTX 4070, 12288\n"),
            _vulkan("deviceName = Intel(R) Arc(TM) A770 Graphics\n"),
        )
        self.assertEqual([d.backend for d in devices], ["CUDA", "Intel Vulkan"])
        self.assertEqual([d.device_id for d in devices], ["cuda:0", "vulkan:0"])

    def test_duplicate_nvidia_vulkan_entry_is_deduped(self):
        devices = ui.discover_devices(
            _nvidia("0, NVIDIA GeForce RTX 4070, 12288\n"),
            _vulkan("deviceName = NVIDIA GeForce RTX 4070\n"),
        )
        self.assertEqual([d.device_id for d in devices], ["cuda:0"])

    def test_missing_nvidia_smi_still_returns_vulkan_device(self):
        devices = ui.discover_devices(_failing, _vulkan("deviceName = Intel(R) UHD Graphics\n"))
        self.assertEqual(len(devices), 1)
        self.assertEqual(devices[0].vendor, "intel")

    def test_missing_vulkaninfo_still_returns_cuda_device(self):
        devices = ui.discover_devices(_nvidia("0, NVIDIA RTX 3050, 8192\n"), _failing)
        self.assertEqual(len(devices), 1)
        self.assertEqual(devices[0].backend, "CUDA")

    def test_both_backends_missing_yields_unavailable_placeholder(self):
        devices = ui.discover_devices(_failing, _failing)
        self.assertEqual(len(devices), 1)
        self.assertFalse(devices[0].available)
        self.assertEqual(devices[0].device_id, "none")
        self.assertIn("not found", devices[0].reason)

    def test_no_gpus_reported_at_all_yields_no_devices(self):
        self.assertEqual(ui.discover_devices(_nvidia(""), _vulkan("")), [])


class SelectorTests(unittest.TestCase):
    def _devices(self):
        return [
            ui.GpuDevice("cuda:0", "NVIDIA GeForce RTX 4070", "nvidia", "CUDA", 12288.0),
            ui.GpuDevice("vulkan:0", "Intel(R) Iris(R) Xe Graphics", "intel", "Intel Vulkan"),
        ]

    def test_defaults_to_first_available_device(self):
        sel = ui.GpuSelector(self._devices())
        self.assertEqual(sel.selected_id, "cuda:0")
        self.assertEqual(sel.request_payload()["backend"], "CUDA")

    def test_preferred_id_is_restored(self):
        sel = ui.GpuSelector(self._devices(), preferred_id="vulkan:0")
        self.assertEqual(sel.selected.device_id, "vulkan:0")
        self.assertEqual(sel.request_payload()["vendor"], "intel")

    def test_unknown_preferred_id_falls_back(self):
        sel = ui.GpuSelector(self._devices(), preferred_id="cuda:9")
        self.assertEqual(sel.selected_id, "cuda:0")

    def test_select_switches_device_and_payload(self):
        sel = ui.GpuSelector(self._devices())
        dev = sel.select("vulkan:0")
        self.assertEqual(dev.vendor, "intel")
        payload = sel.request_payload()
        self.assertEqual(payload["device_id"], "vulkan:0")
        self.assertEqual(payload["backend"], "Intel Vulkan")
        self.assertIsNone(payload["vram_mib"])

    def test_select_unknown_id_raises(self):
        sel = ui.GpuSelector(self._devices())
        with self.assertRaises(ui.SelectorError):
            sel.select("rocm:0")

    def test_unavailable_device_cannot_be_selected(self):
        devices = [
            ui.GpuDevice("cuda:0", "RTX 4070", "nvidia", "CUDA", 12288.0, False, "driver error"),
            ui.GpuDevice("vulkan:0", "Intel Xe", "intel", "Intel Vulkan"),
        ]
        sel = ui.GpuSelector(devices, preferred_id="cuda:0")
        self.assertEqual(sel.selected_id, "vulkan:0")
        with self.assertRaises(ui.SelectorError) as ctx:
            sel.select("cuda:0")
        self.assertIn("driver error", str(ctx.exception))

    def test_all_unavailable_has_no_selection_and_payload_raises(self):
        devices = [ui.GpuDevice("none", "No GPU", "other", "none", None, False, "no driver")]
        sel = ui.GpuSelector(devices)
        self.assertIsNone(sel.selected)
        self.assertEqual(sel.available_devices(), [])
        with self.assertRaises(ui.SelectorError):
            sel.request_payload()

    def test_empty_device_list_rejected(self):
        with self.assertRaises(ui.SelectorError):
            ui.GpuSelector([])

    def test_duplicate_device_ids_rejected(self):
        dup = [
            ui.GpuDevice("cuda:0", "A", "nvidia", "CUDA"),
            ui.GpuDevice("cuda:0", "B", "nvidia", "CUDA"),
        ]
        with self.assertRaises(ui.SelectorError):
            ui.GpuSelector(dup)

    def test_display_label_shows_vram_and_backend(self):
        dev = ui.GpuDevice("cuda:0", "RTX 4070", "nvidia", "CUDA", 12288.0)
        self.assertEqual(dev.display_label, "RTX 4070 (12288 MiB) [CUDA]")

    def test_display_label_marks_unavailable_reason(self):
        dev = ui.GpuDevice("cuda:0", "RTX 4070", "nvidia", "CUDA", None, False, "thermal")
        self.assertIn("unavailable: thermal", dev.display_label)


class RenderTests(unittest.TestCase):
    def _selector(self):
        devices = [
            ui.GpuDevice("cuda:0", "NVIDIA GeForce RTX 4070", "nvidia", "CUDA", 12288.0),
            ui.GpuDevice("vulkan:0", "Intel(R) Iris(R) Xe Graphics", "intel", "Intel Vulkan"),
        ]
        return ui.GpuSelector(devices)

    def test_component_contains_select_and_both_options(self):
        out = ui.render_component(self._selector())
        self.assertIn('<select id="gpu-device-select" name="gpu_device">', out)
        self.assertIn('value="cuda:0" data-backend="CUDA" selected', out)
        self.assertIn('value="vulkan:0" data-backend="Intel Vulkan"', out)

    def test_selected_option_tracks_selection(self):
        sel = self._selector()
        sel.select("vulkan:0")
        out = ui.render_component(sel)
        self.assertIn('value="vulkan:0" data-backend="Intel Vulkan" selected', out)
        self.assertNotIn('data-backend="CUDA" selected', out)

    def test_unavailable_option_is_disabled_with_reason(self):
        devices = [
            ui.GpuDevice("cuda:0", "RTX 4070", "nvidia", "CUDA", 12288.0, False, "init failed"),
            ui.GpuDevice("vulkan:0", "Intel Xe", "intel", "Intel Vulkan"),
        ]
        out = ui.render_component(ui.GpuSelector(devices))
        self.assertIn("disabled", out)
        self.assertIn("unavailable: init failed", out)
        self.assertIn('value="vulkan:0" data-backend="Intel Vulkan" selected', out)

    def test_labels_are_html_escaped(self):
        devices = [ui.GpuDevice("cuda:0", 'Evil <script> "card"', "nvidia", "CUDA", None)]
        out = ui.render_component(ui.GpuSelector(devices))
        self.assertNotIn("<script>", out)
        self.assertIn("Evil &lt;script&gt;", out)

    def test_no_available_device_renders_empty_state(self):
        devices = [ui.GpuDevice("none", "No GPU", "other", "none", None, False, "no tool")]
        out = ui.render_component(ui.GpuSelector(devices))
        self.assertIn('data-empty="true"', out)
        self.assertIn("No GPU backend available", out)
        self.assertNotIn("<select", out)

    def test_css_and_js_are_nonempty_and_reference_selector(self):
        self.assertIn(".gpu-selector", ui.render_css())
        self.assertIn("gpu-device-change", ui.render_js())

    def test_build_ui_end_to_end_uses_discovery_and_preferred(self):
        out = ui.build_ui(
            _nvidia("0, NVIDIA GeForce RTX 4070, 12288\n"),
            _vulkan("deviceName = Intel(R) Iris(R) Xe Graphics\n"),
            preferred_id="vulkan:0",
        )
        self.assertIn('value="vulkan:0" data-backend="Intel Vulkan" selected', out)
        self.assertIn('value="cuda:0" data-backend="CUDA"', out)


class MainTests(unittest.TestCase):
    def test_main_prints_pass_token(self):
        import io
        from contextlib import redirect_stdout

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = ui.main()
        self.assertEqual(rc, 0)
        self.assertIn("APEX2-084-R2_OK", buf.getvalue())


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("APEX2-084-R2_OK PASS")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
