"""Tests for dicom_viewer, using synthetic DICOM files written to a temp folder.

Run: python3 -m unittest discover -s tests -v
"""
import contextlib
import io
import os
import struct
import sys
import tempfile
import unittest

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import dicom_viewer as dv  # noqa: E402

LONG = {"OB", "OW", "SQ", "UN", "UT"}


def _el(g, e, vr, val, explicit):
    if isinstance(val, str):
        val = val.encode()
        val += b" " if len(val) % 2 else b""
    if not explicit:
        return struct.pack("<HHI", g, e, len(val)) + val
    if vr in LONG:
        return struct.pack("<HH2sHI", g, e, vr.encode(), 0, len(val)) + val
    return struct.pack("<HH2sH", g, e, vr.encode(), len(val)) + val


def write_dicom(path, pixels, series=1, desc="", inst=1, loc=None, explicit=True,
                frames=1, rgb=False, wl=None):
    """Write a minimal uncompressed DICOM file (with a nested undefined-length sequence)."""
    ts = "1.2.840.10008.1.2.1" if explicit else "1.2.840.10008.1.2"
    ts_b = ts.encode() + b"\0" * (len(ts) % 2)
    meta = struct.pack("<HH2sH", 2, 0x10, b"UI", len(ts_b)) + ts_b
    rows, cols = (pixels.shape[-3:-1] if rgb else pixels.shape[-2:])

    def ul(g, e):  # undefined-length header
        return (struct.pack("<HH2sHI", g, e, b"SQ", 0, 0xFFFFFFFF) if explicit
                else struct.pack("<HHI", g, e, 0xFFFFFFFF))
    ds = (ul(0x0008, 0x1140)
          + struct.pack("<HHI", 0xFFFE, 0xE000, 0xFFFFFFFF)
          + _el(0x0008, 0x1150, "UI", "1.2.3", explicit)
          + struct.pack("<HHI", 0xFFFE, 0xE00D, 0)
          + struct.pack("<HHI", 0xFFFE, 0xE0DD, 0))
    ds += _el(0x0008, 0x103E, "LO", desc, explicit)
    ds += _el(0x0020, 0x000E, "UI", f"1.2.826.0.{int(series)}", explicit)
    ds += _el(0x0020, 0x0011, "IS", str(series), explicit)
    ds += _el(0x0020, 0x0013, "IS", str(inst), explicit)
    if loc is not None:
        ds += _el(0x0020, 0x1041, "DS", str(loc), explicit)
    ds += _el(0x0028, 0x0002, "US", struct.pack("<H", 3 if rgb else 1), explicit)
    ds += _el(0x0028, 0x0004, "CS", "RGB" if rgb else "MONOCHROME2", explicit)
    if frames > 1:
        ds += _el(0x0028, 0x0008, "IS", str(frames), explicit)
    ds += _el(0x0028, 0x0010, "US", struct.pack("<H", rows), explicit)
    ds += _el(0x0028, 0x0011, "US", struct.pack("<H", cols), explicit)
    ds += _el(0x0028, 0x0100, "US", struct.pack("<H", 8 if rgb else 16), explicit)
    ds += _el(0x0028, 0x0103, "US", struct.pack("<H", 0 if rgb else 1), explicit)
    if wl:
        ds += _el(0x0028, 0x1050, "DS", str(wl[1]), explicit)
        ds += _el(0x0028, 0x1051, "DS", str(wl[0]), explicit)
    ds += _el(0x7FE0, 0x0010, "OB" if rgb else "OW", pixels.tobytes(), explicit)
    with open(path, "wb") as f:
        f.write(b"\0" * 128 + b"DICM" + meta + ds)


class ViewerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        dv.load_image.cache_clear()

    def tearDown(self):
        self.tmp.cleanup()

    def p(self, name):
        return os.path.join(self.dir, name)

    def test_orders_by_series_then_instance_not_filename(self):
        img = np.zeros((4, 4), "<i2")
        # filenames deliberately disagree with the real order; series interleaved
        layout = [("a.dcm", 2, 3), ("b.dcm", 1, 2), ("c.dcm", 2, 1),
                  ("d.dcm", 1, 1), ("e.dcm", 2, 2), ("f.dcm", 1, 3)]
        for i, (name, series, inst) in enumerate(layout):
            write_dicom(self.p(name), img, series=series, desc=f"ser{series}",
                        inst=inst, explicit=i % 2 == 0)
        slices = dv.collect_slices([self.dir])
        self.assertEqual([os.path.basename(s.path) for s in slices],
                         ["d.dcm", "b.dcm", "f.dcm", "c.dcm", "e.dcm", "a.dcm"])
        self.assertEqual([(s.series_idx, s.pos, s.series_len) for s in slices],
                         [(0, 0, 3), (0, 1, 3), (0, 2, 3), (1, 0, 3), (1, 1, 3), (1, 2, 3)])
        self.assertEqual(slices[0].series, "S1 ser1")

    def test_natural_filename_order_as_last_resort(self):
        img = np.zeros((4, 4), "<i2")
        for name in ("img10.dcm", "img2.dcm", "img1.dcm"):
            write_dicom(self.p(name), img, inst=1)
        names = [os.path.basename(s.path) for s in dv.collect_slices([self.dir])]
        self.assertEqual(names, ["img1.dcm", "img2.dcm", "img10.dcm"])

    def test_skips_non_dicom_and_expands_frames(self):
        with open(self.p("notes.txt"), "w") as f:
            f.write("not dicom")
        frames = np.arange(3 * 4 * 4, dtype="<i2").reshape(3, 4, 4)
        write_dicom(self.p("multi.dcm"), frames, frames=3)
        slices = dv.collect_slices([self.dir])
        self.assertEqual([s.frame for s in slices], [0, 1, 2])
        arr, *_ = dv.load_image(self.p("multi.dcm"))
        np.testing.assert_array_equal(arr[2], frames[2])

    def test_pixels_window_and_rgb(self):
        img = np.array([[-1000, 0], [500, 1000]], "<i2")
        write_dicom(self.p("ct.dcm"), img, wl=(400, 40), explicit=False)
        arr, wc, ww, rgb = dv.load_image(self.p("ct.dcm"))
        self.assertFalse(rgb)
        self.assertEqual((wc, ww), (40.0, 400.0))
        np.testing.assert_array_equal(arr[0], img)

        color = np.zeros((2, 3, 3), np.uint8)
        color[..., 0] = 255
        write_dicom(self.p("rgb.dcm"), color, rgb=True)
        arr, _, _, rgb = dv.load_image(self.p("rgb.dcm"))
        self.assertTrue(rgb)
        np.testing.assert_array_equal(arr[0], color)

    def test_cli_list_and_errors(self):
        write_dicom(self.p("x.dcm"), np.zeros((4, 4), "<i2"), series=7, desc="axial")
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            self.assertEqual(dv.main(["--list", self.dir]), 0)
            empty = os.path.join(self.dir, "empty")
            os.mkdir(empty)
            self.assertEqual(dv.main([empty]), 1)
        self.assertIn("# S7 axial  (1 images)", out.getvalue())
        self.assertIn("no readable DICOM images", err.getvalue())

    def test_gui_series_navigation(self):
        from PyQt5.QtCore import Qt
        from PyQt5.QtTest import QTest
        from PyQt5.QtWidgets import QApplication
        app = QApplication.instance() or QApplication([])  # noqa: F841
        img = np.zeros((8, 8), "<i2")
        for s in (1, 2):
            for i in (1, 2, 3):
                write_dicom(self.p(f"s{s}_{i}.dcm"), img, series=s, inst=i)
        win = dv.Viewer(dv.collect_slices([self.dir]))
        v = win.view
        QTest.keyClick(v, Qt.Key_Right)
        self.assertEqual(v.index, 1)
        QTest.keyClick(v, Qt.Key_N)
        self.assertEqual(v.index, 3)
        QTest.keyClick(v, Qt.Key_Right)
        QTest.keyClick(v, Qt.Key_P)   # back to the start of the current series
        self.assertEqual(v.index, 3)
        QTest.keyClick(v, Qt.Key_P)   # then to the previous series
        self.assertEqual(v.index, 0)
        QTest.keyClick(v, Qt.Key_End)
        self.assertEqual(v.index, 5)
        self.assertIn("image 3 / 3", v.info[0])
        win.close()


if __name__ == "__main__":
    unittest.main()
