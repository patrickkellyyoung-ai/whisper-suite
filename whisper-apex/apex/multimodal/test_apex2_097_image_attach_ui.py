"""Tests for apex/multimodal/image_attach_ui.py (APEX2-097-R2).

Run: python apex\\multimodal\\test_apex2_097_image_attach_ui.py
Prints: APEX2-097-R2_OK
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from apex.multimodal import image_attach_ui as ui  # noqa: E402


def png(width=32, height=24, tag=b"0"):
    ihdr = width.to_bytes(4, "big") + height.to_bytes(4, "big") + b"\x08\x06\x00\x00\x00"
    return b"\x89PNG\r\n\x1a\n" + (13).to_bytes(4, "big") + b"IHDR" + ihdr + tag


def jpeg(width=100, height=50):
    frame = b"\xff\xc0" + (11).to_bytes(2, "big") + b"\x08" + height.to_bytes(2, "big") + width.to_bytes(2, "big") + b"\x01\x01\x11\x00"
    return b"\xff\xd8" + b"\xff\xe0" + (4).to_bytes(2, "big") + b"\x00\x00" + frame


def gif(width=12, height=8):
    return b"GIF89a" + width.to_bytes(2, "little") + height.to_bytes(2, "little") + b"\x00" * 8


def webp_vp8x(width=300, height=200):
    payload = b"\x00\x00\x00\x00" + (width - 1).to_bytes(3, "little") + (height - 1).to_bytes(3, "little")
    return b"RIFF" + (4 + 8 + len(payload)).to_bytes(4, "little") + b"WEBP" + b"VP8X" + len(payload).to_bytes(4, "little") + payload


class SniffTests(unittest.TestCase):
    def test_png_dimensions_and_mime(self):
        info = ui.sniff_image(png(640, 480))
        self.assertEqual((info.mime, info.ext, info.width, info.height), ("image/png", "png", 640, 480))

    def test_jpeg_skips_app_segment_and_reads_sof(self):
        info = ui.sniff_image(jpeg(1280, 720))
        self.assertEqual((info.mime, info.width, info.height), ("image/jpeg", 1280, 720))

    def test_gif_dimensions(self):
        info = ui.sniff_image(gif(50, 40))
        self.assertEqual((info.mime, info.ext, info.width, info.height), ("image/gif", "gif", 50, 40))

    def test_webp_vp8x_dimensions(self):
        info = ui.sniff_image(webp_vp8x(300, 200))
        self.assertEqual((info.mime, info.width, info.height), ("image/webp", 300, 200))

    def test_empty_data_rejected(self):
        with self.assertRaises(ui.AttachmentError):
            ui.sniff_image(b"")

    def test_non_image_rejected(self):
        with self.assertRaises(ui.AttachmentError):
            ui.sniff_image(b"hello world")

    def test_png_without_ihdr_rejected(self):
        bad = b"\x89PNG\r\n\x1a\n" + b"\x00" * 8 + b"IDAT" + b"\x00" * 8
        with self.assertRaises(ui.AttachmentError):
            ui.sniff_image(bad)

    def test_png_zero_dimensions_rejected(self):
        with self.assertRaises(ui.AttachmentError):
            ui.sniff_image(png(0, 10))

    def test_jpeg_without_frame_header_rejected(self):
        with self.assertRaises(ui.AttachmentError):
            ui.sniff_image(b"\xff\xd8\xff\xd9")

    def test_webp_unknown_chunk_rejected(self):
        bad = b"RIFF" + (12).to_bytes(4, "little") + b"WEBP" + b"NOPE" + b"\x00" * 4
        with self.assertRaises(ui.AttachmentError):
            ui.sniff_image(bad)


class FilenameTests(unittest.TestCase):
    def test_sanitize_strips_paths_and_unsafe_chars(self):
        self.assertEqual(ui.sanitize_filename("C:\\tmp\\my<b>photo.png", "png"), "my_b_photo.png")

    def test_blank_name_falls_back(self):
        self.assertEqual(ui.sanitize_filename(None, "jpg"), "image.jpg")
        self.assertEqual(ui.sanitize_filename("   ", "webp"), "image.webp")

    def test_long_name_is_truncated_keeping_extension(self):
        name = "a" * 200 + ".png"
        out = ui.sanitize_filename(name, "png")
        self.assertLessEqual(len(out), ui.MAX_LABEL_CHARS)
        self.assertTrue(out.endswith(".png"))


class TrayTests(unittest.TestCase):
    def setUp(self):
        self.tray = ui.AttachmentTray()

    def test_add_assigns_ids_and_preserves_order(self):
        a = self.tray.add(png(tag=b"1"), "one.png")
        b = self.tray.add(png(tag=b"2"), "two.png")
        self.assertEqual([a.attachment_id, b.attachment_id], ["img-1", "img-2"])
        self.assertEqual([x.filename for x in self.tray.items], ["one.png", "two.png"])
        self.assertEqual(len(self.tray), 2)

    def test_duplicate_bytes_rejected_by_sha(self):
        raw = png(tag=b"same")
        self.tray.add(raw, "a.png")
        with self.assertRaises(ui.AttachmentError) as ctx:
            self.tray.add(raw, "b.png")
        self.assertIn("duplicate", str(ctx.exception))

    def test_max_count_enforced_and_counts_remaining_after_remove(self):
        tray = ui.AttachmentTray(max_count=2)
        a = tray.add(png(tag=b"1"), "1.png")
        tray.add(png(tag=b"2"), "2.png")
        with self.assertRaises(ui.AttachmentError):
            tray.add(png(tag=b"3"), "3.png")
        self.assertTrue(tray.remove(a.attachment_id))
        tray.add(png(tag=b"3"), "3.png")
        self.assertEqual(len(tray), 2)

    def test_per_file_size_limit(self):
        tray = ui.AttachmentTray(max_file_bytes=20)
        with self.assertRaises(ui.AttachmentError):
            tray.add(png(100, 100, tag=b"x" * 20), "big.png")

    def test_total_size_limit(self):
        tray = ui.AttachmentTray(max_file_bytes=100, max_total_bytes=60)
        tray.add(png(tag=b"1" * 30), "1.png")
        with self.assertRaises(ui.AttachmentError) as ctx:
            tray.add(png(tag=b"2" * 30), "2.png")
        self.assertIn("total", str(ctx.exception))

    def test_remove_unknown_id_returns_false(self):
        self.assertFalse(self.tray.remove("img-999"))

    def test_clear_empties_tray(self):
        self.tray.add(png(), "a.png")
        self.tray.clear()
        self.assertEqual(self.tray.items, [])
        self.assertEqual(self.tray.total_bytes, 0)

    def test_add_paste_skips_invalid_items(self):
        added = self.tray.add_paste([png(tag=b"1"), b"junk", png(tag=b"2")])
        self.assertEqual(len(added), 2)
        self.assertEqual(len(self.tray), 2)

    def test_add_drop_returns_added_and_errors(self):
        added, errors = self.tray.add_drop([
            (png(tag=b"1"), "good.png"),
            (b"nope", "bad.txt"),
            (png(tag=b"1"), "dup.png"),
        ])
        self.assertEqual(len(added), 1)
        self.assertEqual(len(errors), 2)
        self.assertTrue(any("bad.txt" in e for e in errors))
        self.assertTrue(any("duplicate" in e for e in errors))

    def test_data_url_and_message_parts(self):
        att = self.tray.add(png(tag=b"9"), "shot.png")
        self.assertTrue(att.data_url.startswith("data:image/png;base64,"))
        parts = self.tray.message_parts()
        self.assertEqual(parts[0]["type"], "image_url")
        self.assertEqual(parts[0]["image_url"]["url"], att.data_url)
        self.assertEqual(parts[0]["image_url"]["detail"], "auto")

    def test_size_label_units(self):
        small = self.tray.add(png(tag=b"1"), "s.png")
        self.assertTrue(small.size_label.endswith("B"))
        big = self.tray.add(png(tag=b"x" * 2000), "big.png")
        self.assertIn("KB", big.size_label)

    def test_invalid_max_count_rejected(self):
        with self.assertRaises(ValueError):
            ui.AttachmentTray(max_count=0)


class RenderTests(unittest.TestCase):
    def test_empty_tray_shows_hint(self):
        out = ui.render_component(ui.AttachmentTray())
        self.assertIn('data-count="0"', out)
        self.assertIn("Paste (Ctrl+V) or drop images here", out)

    def test_tray_renders_thumbnails_and_metadata(self):
        tray = ui.AttachmentTray()
        tray.add(png(64, 48, tag=b"1"), "photo.png")
        out = ui.render_component(tray)
        self.assertIn('data-count="1"', out)
        self.assertIn("data:image/png;base64,", out)
        self.assertIn("64&times;48", out)
        self.assertIn("photo.png", out)
        self.assertIn('class="remove"', out)

    def test_dangerous_filename_is_sanitized_in_output(self):
        tray = ui.AttachmentTray()
        tray.add(png(), "<img src=x onerror=alert(1)>.png")
        out = ui.render_component(tray)
        self.assertNotIn("<img src=x onerror", out)
        self.assertIn("_img src_x onerror_alert_1_.png", out)

    def test_render_escapes_unsafe_filename_characters(self):
        tray = ui.AttachmentTray()
        tray.add(png(), "safe.png")
        crafted = ui.Attachment(
            attachment_id="img-1", filename='a&b"c.png', mime="image/png",
            width=1, height=1, size_bytes=1, sha256="0", data=png(),
        )
        tray._items = [crafted]
        out = ui.render_component(tray)
        self.assertIn("a&amp;b&quot;c.png", out)
        self.assertNotIn('a&b"c.png', out)

    def test_removed_chip_disappears_from_render(self):
        tray = ui.AttachmentTray()
        att = tray.add(png(), "a.png")
        tray.remove(att.attachment_id)
        self.assertNotIn(att.attachment_id, ui.render_component(tray))

    def test_component_requires_tray(self):
        with self.assertRaises(TypeError):
            ui.render_component(object())

    def test_css_and_js_reference_events(self):
        self.assertIn(".image-tray", ui.render_css())
        js = ui.render_js()
        self.assertIn("image-attach-drop", js)
        self.assertIn("image-attach-paste", js)
        self.assertIn("image-attach-remove", js)


class MainTests(unittest.TestCase):
    def test_main_prints_token(self):
        import io
        from contextlib import redirect_stdout

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = ui.main()
        self.assertEqual(rc, 0)
        self.assertIn("APEX2-097-R2_OK", buf.getvalue())


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("APEX2-097-R2_OK PASS")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
