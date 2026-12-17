#!/usr/bin/env python3
"""Plain DICOM viewer.

Usage:
    dicom_viewer.py [options] [folder | file.dcm ...]   (default: current dir)
    dicom_viewer.py --help

Keys:
    Right / Down / PageDown / Space / J   next image
    Left  / Up   / PageUp   / Backspace / K   previous image
    N / ] / Tab / Ctrl+Right     next series
    P / [ / Ctrl+Left            previous series (or start of current one)
    Home / End      first / last image
    Mouse wheel     scroll through images
    Right-drag      window / level  (left-right = width, up-down = level)
    R               reset window / level
    F               toggle fullscreen
    O               open another folder
    Q / Esc         quit

Requires PyQt5 and numpy. Uses pydicom if installed (supports compressed files);
otherwise falls back to a built-in reader for uncompressed little-endian DICOM.
"""
import os
import re
import struct
import sys
from functools import lru_cache
from typing import NamedTuple

import numpy as np
from PyQt5.QtCore import Qt, QRectF
from PyQt5.QtGui import QColor, QFont, QImage, QPainter
from PyQt5.QtWidgets import QApplication, QFileDialog, QMainWindow, QWidget

try:
    import pydicom
except ImportError:
    pydicom = None


# --------------------------------------------------------------------------
# Minimal DICOM reader (used only when pydicom is not available)
# --------------------------------------------------------------------------
UNDEFINED = 0xFFFFFFFF
PIXEL_DATA = (0x7FE0, 0x0010)
LONG_VRS = {b"OB", b"OD", b"OF", b"OL", b"OV", b"OW", b"SQ", b"SV",
            b"UC", b"UN", b"UR", b"UT", b"UV"}
IMPLICIT_LE = "1.2.840.10008.1.2"
EXPLICIT_LE = "1.2.840.10008.1.2.1"

# tag -> (name, kind)   kind: "US" unsigned short, "N" numeric string, "S" string
TAGS = {
    (0x0008, 0x103E): ("SeriesDescription", "S"),
    (0x0020, 0x000E): ("SeriesInstanceUID", "S"),
    (0x0020, 0x0011): ("SeriesNumber", "N"),
    (0x0020, 0x0013): ("InstanceNumber", "N"),
    (0x0020, 0x1041): ("SliceLocation", "N"),
    (0x0028, 0x0002): ("SamplesPerPixel", "US"),
    (0x0028, 0x0004): ("PhotometricInterpretation", "S"),
    (0x0028, 0x0006): ("PlanarConfiguration", "US"),
    (0x0028, 0x0008): ("NumberOfFrames", "N"),
    (0x0028, 0x0010): ("Rows", "US"),
    (0x0028, 0x0011): ("Columns", "US"),
    (0x0028, 0x0100): ("BitsAllocated", "US"),
    (0x0028, 0x0103): ("PixelRepresentation", "US"),
    (0x0028, 0x1050): ("WindowCenter", "N"),
    (0x0028, 0x1051): ("WindowWidth", "N"),
    (0x0028, 0x1052): ("RescaleIntercept", "N"),
    (0x0028, 0x1053): ("RescaleSlope", "N"),
}


def _decode(raw, kind):
    if kind == "US":
        return struct.unpack_from("<H", raw)[0] if len(raw) >= 2 else None
    text = bytes(raw).decode("ascii", "replace").strip(" \x00")
    if kind == "S":
        return text
    try:
        return float(text.split("\\")[0])
    except ValueError:
        return None


def _skip_sequence(buf, pos, explicit):
    """Skip an undefined-length sequence (or encapsulated data) starting at pos."""
    while pos + 8 <= len(buf):
        group, elem, length = struct.unpack_from("<HHI", buf, pos)
        pos += 8
        if (group, elem) == (0xFFFE, 0xE0DD):  # sequence delimiter
            return pos
        if (group, elem) != (0xFFFE, 0xE000):
            raise ValueError("malformed sequence")
        if length == UNDEFINED:
            pos = _parse(buf, pos, explicit, {}, top=False, stop_at_pixels=False)
        else:
            pos += length
    return pos


def _parse(buf, pos, explicit, out, top, stop_at_pixels):
    n = len(buf)
    while pos + 8 <= n:
        group, elem = struct.unpack_from("<HH", buf, pos)
        tag = (group, elem)
        if tag == (0xFFFE, 0xE00D):  # item delimiter (nested datasets)
            return pos + 8
        if explicit and group != 0xFFFE:
            vr = buf[pos + 4:pos + 6]
            if vr in LONG_VRS:
                length = struct.unpack_from("<I", buf, pos + 8)[0]
                pos += 12
            else:
                length = struct.unpack_from("<H", buf, pos + 6)[0]
                pos += 8
        else:
            length = struct.unpack_from("<I", buf, pos + 4)[0]
            pos += 8

        if top and tag == PIXEL_DATA:
            if stop_at_pixels:
                return pos
            if length == UNDEFINED:
                raise ValueError("compressed pixel data (install pydicom)")
            out["PixelData"] = buf[pos:pos + length]
            pos += length
            continue
        if length == UNDEFINED:
            pos = _skip_sequence(buf, pos, explicit)
            continue
        if top and tag in TAGS:
            name, kind = TAGS[tag]
            out[name] = _decode(buf[pos:pos + length], kind)
        pos += length
    return pos


def _read_builtin(path, stop_at_pixels):
    with open(path, "rb") as f:
        buf = f.read()
    if buf[128:132] == b"DICM":
        pos, ts = 132, None
        while pos + 8 <= len(buf):  # file meta group, always explicit LE
            group, elem = struct.unpack_from("<HH", buf, pos)
            if group != 0x0002:
                break
            vr = buf[pos + 4:pos + 6]
            if vr in LONG_VRS:
                length = struct.unpack_from("<I", buf, pos + 8)[0]
                pos += 12
            else:
                length = struct.unpack_from("<H", buf, pos + 6)[0]
                pos += 8
            if elem == 0x0010:
                ts = buf[pos:pos + length].decode("ascii").strip(" \x00")
            pos += length
        explicit = ts != IMPLICIT_LE
        if ts in ("1.2.840.10008.1.2.2", "1.2.840.10008.1.2.1.99"):
            raise ValueError(f"unsupported transfer syntax {ts} (install pydicom)")
    else:
        pos, explicit = 0, False  # raw dataset without preamble
    out = {}
    _parse(memoryview(buf), pos, explicit, out, top=True, stop_at_pixels=stop_at_pixels)
    if not out.get("Rows") or not out.get("Columns"):
        raise ValueError("no image")
    return out


def _builtin_pixels(d):
    rows, cols = d["Rows"], d["Columns"]
    spp = d.get("SamplesPerPixel") or 1
    frames = int(d.get("NumberOfFrames") or 1)
    bits = d.get("BitsAllocated") or 16
    signed = d.get("PixelRepresentation") == 1
    dtype = {8: "i1" if signed else "u1",
             16: "<i2" if signed else "<u2",
             32: "<i4" if signed else "<u4"}.get(bits)
    if dtype is None:
        raise ValueError(f"unsupported BitsAllocated={bits}")
    arr = np.frombuffer(d["PixelData"], dtype=dtype, count=frames * rows * cols * spp)
    if spp == 1:
        return arr.reshape(frames, rows, cols)
    if d.get("PlanarConfiguration") == 1:
        return arr.reshape(frames, spp, rows, cols).transpose(0, 2, 3, 1)
    return arr.reshape(frames, rows, cols, spp)


# --------------------------------------------------------------------------
# Unified loading API
# --------------------------------------------------------------------------
def _first(value):
    """First number of a possibly multi-valued DICOM attribute."""
    if value is None or value == "":
        return None
    try:
        return float(value[0] if hasattr(value, "__len__") and not isinstance(value, str) else value)
    except (TypeError, ValueError, IndexError):
        return None


def read_header(path):
    """Return dict with series/instance info and NumberOfFrames, or raise."""
    if pydicom is not None:
        ds = pydicom.dcmread(path, stop_before_pixels=True)
        if "Rows" not in ds:
            raise ValueError("no image")
        return {
            "SeriesNumber": _first(ds.get("SeriesNumber")),
            "SeriesDescription": str(ds.get("SeriesDescription", "")),
            "SeriesInstanceUID": str(ds.get("SeriesInstanceUID", "")),
            "InstanceNumber": _first(ds.get("InstanceNumber")),
            "SliceLocation": _first(ds.get("SliceLocation")),
            "NumberOfFrames": int(_first(ds.get("NumberOfFrames")) or 1),
        }
    d = _read_builtin(path, stop_at_pixels=True)
    d["NumberOfFrames"] = int(d.get("NumberOfFrames") or 1)
    return d


@lru_cache(maxsize=16)
def load_image(path):
    """Return (frames ndarray, window center, window width, is_rgb)."""
    if pydicom is not None:
        ds = pydicom.dcmread(path)
        arr = ds.pixel_array
        spp = int(ds.get("SamplesPerPixel", 1))
        n = int(_first(ds.get("NumberOfFrames")) or 1)
        meta = {k: ds.get(k) for k in ("RescaleSlope", "RescaleIntercept", "WindowCenter",
                                       "WindowWidth", "PhotometricInterpretation")}
        if n == 1:
            arr = arr[None]
    else:
        meta = _read_builtin(path, stop_at_pixels=False)
        arr = _builtin_pixels(meta)
        spp = meta.get("SamplesPerPixel") or 1

    if spp == 3:
        if arr.dtype != np.uint8:
            arr = (arr.astype(np.float32) / max(arr.max(), 1) * 255).astype(np.uint8)
        return np.ascontiguousarray(arr), None, None, True

    slope = _first(meta.get("RescaleSlope")) or 1.0
    intercept = _first(meta.get("RescaleIntercept")) or 0.0
    arr = arr.astype(np.float32) * slope + intercept
    if str(meta.get("PhotometricInterpretation") or "").strip() == "MONOCHROME1":
        arr = arr.max() + arr.min() - arr  # inverted grayscale
    wc, ww = _first(meta.get("WindowCenter")), _first(meta.get("WindowWidth"))
    if wc is None or not ww or ww <= 1:
        lo, hi = float(arr.min()), float(arr.max())
        wc, ww = (lo + hi) / 2, max(hi - lo, 1.0)
    return arr, wc, ww, False


class Slice(NamedTuple):
    path: str
    frame: int          # frame index inside a multi-frame file
    series: str         # label, e.g. "S5 t1_mprage_tra"
    series_idx: int     # 0-based index of the series in viewing order
    pos: int            # 0-based position inside its series
    series_len: int     # number of images in the series


def _natural(s):
    """Sort key so 'img2' < 'img10'."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def collect_slices(paths, recursive=True):
    """Expand folders, keep readable DICOM images, and sort them by
    series (SeriesNumber), then InstanceNumber / SliceLocation / filename.
    Filenames are usually UIDs with no slice order, so the header decides.
    Returns a list of Slice."""
    files = []
    for p in paths:
        if os.path.isdir(p):
            if recursive:
                for root, _, names in os.walk(p):
                    files += [os.path.join(root, n) for n in names]
            else:
                files += [e.path for e in os.scandir(p) if e.is_file()]
        elif os.path.isfile(p):
            files.append(p)
        else:
            print(f"warning: no such file or directory: {p}", file=sys.stderr)

    inf = float("inf")
    entries = []
    for f in files:
        try:
            h = read_header(f)
        except Exception:
            continue
        sn, inst, loc = h.get("SeriesNumber"), h.get("InstanceNumber"), h.get("SliceLocation")
        series_key = (os.path.dirname(f), sn if sn is not None else inf,
                      h.get("SeriesInstanceUID") or "")
        sort_key = series_key + (inst if inst is not None else inf,
                                 loc if loc is not None else 0.0,
                                 _natural(os.path.basename(f)))
        label = (f"S{sn:g} " if sn is not None else "") + (h.get("SeriesDescription") or "")
        entries.append((sort_key, series_key, label.strip() or "series", f, h["NumberOfFrames"]))
    entries.sort(key=lambda e: e[0])

    # expand frames, then number the images inside each series
    flat = [(skey, label, f, i) for _, skey, label, f, n in entries for i in range(n)]
    counts = {}
    for skey, *_ in flat:
        counts[skey] = counts.get(skey, 0) + 1
    out, seen, pos = [], {}, {}
    for skey, label, f, i in flat:
        sidx = seen.setdefault(skey, len(seen))
        p = pos[skey] = pos.get(skey, -1) + 1
        out.append(Slice(f, i, label, sidx, p, counts[skey]))
    return out


# --------------------------------------------------------------------------
# Viewer
# --------------------------------------------------------------------------
class ImageView(QWidget):
    def __init__(self):
        super().__init__()
        self.slices = []
        self.index = 0
        self.wl = None          # user-set (center, width); None = per-image default
        self.wl_default = None  # from --wl; restored when the series changes
        self.drag = None
        self.qimage = None
        self.info = ""
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(300, 300)

    def set_slices(self, slices):
        self.slices, self.index, self.wl = slices, 0, self.wl_default
        self.render()

    # --- rendering -------------------------------------------------------
    def render(self):
        if not self.slices:
            self.qimage, self.info = None, ["No DICOM images found  (press O to open a folder)"]
            self.update()
            return
        sl = self.slices[self.index]
        n_series = self.slices[-1].series_idx + 1
        name = os.path.basename(sl.path) + (f"  [frame {sl.frame + 1}]" if sl.frame else "")
        top = (f"{sl.series}   [series {sl.series_idx + 1}/{n_series}]   "
               f"image {sl.pos + 1} / {sl.series_len}")
        try:
            frames, wc, ww, rgb = load_image(sl.path)
            img = frames[sl.frame]
        except Exception as e:
            self.qimage = None
            self.info = [top, f"{name}   ERROR: {e}"]
            self.update()
            return

        if rgb:
            data = np.ascontiguousarray(img)
            h, w = data.shape[:2]
            self.qimage = QImage(data.data, w, h, 3 * w, QImage.Format_RGB888).copy()
            wl_text = ""
        else:
            c, w_ = self.wl or (wc, ww)
            lo = c - w_ / 2
            data = np.clip((img - lo) / w_ * 255.0, 0, 255).astype(np.uint8)
            data = np.ascontiguousarray(data)
            h, w = data.shape
            self.qimage = QImage(data.data, w, h, w, QImage.Format_Grayscale8).copy()
            wl_text = f"   W {w_:.0f}  L {c:.0f}"
        self.info = [top, f"{self.index + 1} / {len(self.slices)} total   {name}   {w}x{h}{wl_text}"]
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), Qt.black)
        if self.qimage is not None:
            iw, ih = self.qimage.width(), self.qimage.height()
            s = min(self.width() / iw, self.height() / ih)
            target = QRectF((self.width() - iw * s) / 2, (self.height() - ih * s) / 2, iw * s, ih * s)
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            p.drawImage(target, self.qimage)
        p.setFont(QFont("monospace", 10))
        for row, line in enumerate(self.info):
            y = 20 + row * 18
            p.setPen(QColor(0, 0, 0))
            p.drawText(9, y + 1, line)
            p.setPen(QColor(255, 255, 0) if row == 0 else QColor(220, 220, 220))
            p.drawText(8, y, line)

    # --- navigation ------------------------------------------------------
    def go(self, i):
        if self.slices:
            i = max(0, min(len(self.slices) - 1, i))
            if i != self.index:
                if self.slices[i].series_idx != self.slices[self.index].series_idx:
                    self.wl = self.wl_default  # each series gets its own window/level
                self.index = i
                self.render()

    def go_series(self, step):
        """Jump to the first image of the next (+1) / previous (-1) series.
        Going back from the middle of a series first returns to its start."""
        if not self.slices:
            return
        cur = self.slices[self.index]
        if step < 0 and cur.pos > 0:
            self.go(self.index - cur.pos)
            return
        target = cur.series_idx + step
        for i, sl in enumerate(self.slices):
            if sl.series_idx == target:
                self.go(i)
                return

    def focusNextPrevChild(self, _next):
        return False  # let Tab / Shift+Tab reach keyPressEvent

    def keyPressEvent(self, e):
        k = e.key()
        ctrl = e.modifiers() & Qt.ControlModifier
        if k in (Qt.Key_N, Qt.Key_BracketRight, Qt.Key_Tab) or (
                ctrl and k in (Qt.Key_Right, Qt.Key_Down)):
            self.go_series(+1)
        elif k in (Qt.Key_P, Qt.Key_BracketLeft, Qt.Key_Backtab) or (
                ctrl and k in (Qt.Key_Left, Qt.Key_Up)):
            self.go_series(-1)
        elif k in (Qt.Key_Right, Qt.Key_Down, Qt.Key_PageDown, Qt.Key_Space, Qt.Key_J):
            self.go(self.index + 1)
        elif k in (Qt.Key_Left, Qt.Key_Up, Qt.Key_PageUp, Qt.Key_Backspace, Qt.Key_K):
            self.go(self.index - 1)
        elif k == Qt.Key_Home:
            self.go(0)
        elif k == Qt.Key_End:
            self.go(len(self.slices) - 1)
        elif k == Qt.Key_R:
            self.wl = None
            self.render()
        elif k == Qt.Key_F:
            w = self.window()
            w.showNormal() if w.isFullScreen() else w.showFullScreen()
        elif k == Qt.Key_O:
            self.window().open_folder()
        elif k in (Qt.Key_Q, Qt.Key_Escape):
            self.window().close()
        else:
            super().keyPressEvent(e)

    def wheelEvent(self, e):
        step = -1 if e.angleDelta().y() > 0 else 1
        self.go(self.index + step)

    # --- window / level with right mouse drag -----------------------------
    def mousePressEvent(self, e):
        if e.button() == Qt.RightButton and self.slices:
            try:
                _, wc, ww, rgb = load_image(self.slices[self.index][0])
            except Exception:
                return
            if not rgb:
                self.drag = (e.pos(), self.wl or (wc, ww))

    def mouseMoveEvent(self, e):
        if self.drag:
            start, (c, w) = self.drag
            d = e.pos() - start
            scale = max(w, 1.0) / 300.0
            self.wl = (c - d.y() * scale, max(1.0, w + d.x() * scale))
            self.render()

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.RightButton:
            self.drag = None


class Viewer(QMainWindow):
    def __init__(self, slices, title="", recursive=True):
        super().__init__()
        self.recursive = recursive
        self.view = ImageView()
        self.setCentralWidget(self.view)
        self.resize(900, 900)
        self.setWindowTitle(f"DICOM Viewer - {title}" if title else "DICOM Viewer")
        self.view.set_slices(slices)

    def open_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Open DICOM folder")
        if folder:
            load_image.cache_clear()
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                slices = collect_slices([folder], self.recursive)
            finally:
                QApplication.restoreOverrideCursor()
            self.setWindowTitle(f"DICOM Viewer - {folder}")
            self.view.set_slices(slices)


def parse_args(argv=None):
    import argparse
    p = argparse.ArgumentParser(
        prog="dicom_viewer",
        description="Plain DICOM viewer. Scroll through images with the arrow keys or mouse wheel.",
        epilog="keys: arrows/PgUp/PgDn/Space/J/K = prev/next image, "
               "N/P or ]/[ or Ctrl+arrows = next/prev series, Home/End = first/last, "
               "wheel = scroll, right-drag = window/level, R = reset W/L, "
               "F = fullscreen, O = open folder, Q/Esc = quit",
    )
    p.add_argument("paths", nargs="*", default=["."],
                   help="DICOM files and/or folders (default: current directory)")
    p.add_argument("-R", "--no-recursive", action="store_true",
                   help="do not descend into subfolders")
    p.add_argument("-S", "--series", type=float, metavar="NUM",
                   help="start at the series with this SeriesNumber (see --list)")
    p.add_argument("-s", "--start", type=int, default=1, metavar="N",
                   help="start at image N (1-based; negative counts from the end); "
                        "with --series, N is the image inside that series")
    p.add_argument("-w", "--wl", nargs=2, type=float, metavar=("WIDTH", "LEVEL"),
                   help="initial window width and level, e.g. -w 400 40 (CT soft tissue)")
    p.add_argument("-f", "--fullscreen", action="store_true", help="start fullscreen")
    p.add_argument("-l", "--list", action="store_true",
                   help="print the images in viewing order and exit (no GUI)")
    p.add_argument("-p", "--pick", action="store_true",
                   help="choose a folder with a dialog instead of using PATHS")
    return p.parse_args(argv)


def main(argv=None):
    import signal
    args = parse_args(argv)
    recursive = not args.no_recursive

    app = QApplication.instance()
    if args.pick:
        app = app or QApplication(sys.argv)
        folder = QFileDialog.getExistingDirectory(None, "Open DICOM folder")
        if not folder:
            return 1
        args.paths = [folder]

    slices = collect_slices(args.paths, recursive)
    if not slices:
        print(f"error: no readable DICOM images in: {' '.join(args.paths)}", file=sys.stderr)
        if pydicom is None:
            print("(compressed DICOM needs pydicom: sudo apt install python3-pydicom)",
                  file=sys.stderr)
        return 1

    if args.list:
        last = None
        for i, sl in enumerate(slices, 1):
            if sl.series_idx != last:
                last = sl.series_idx
                print(f"# {sl.series}  ({sl.series_len} images)")
            print(f"{i}\t{sl.pos + 1}\t{sl.path}" + (f"\tframe {sl.frame + 1}" if sl.frame else ""))
        return 0

    print(f"{len(slices)} images", file=sys.stderr)
    app = app or QApplication(sys.argv)
    signal.signal(signal.SIGINT, signal.SIG_DFL)  # Ctrl+C in the terminal quits

    title = os.path.abspath(args.paths[0]) + (" ..." if len(args.paths) > 1 else "")
    win = Viewer(slices, title, recursive)
    v = win.view
    if args.wl:
        v.wl = v.wl_default = (args.wl[1], max(1.0, args.wl[0]))  # (center, width)
    pool = list(range(len(slices)))
    if args.series is not None:
        pool = [i for i, sl in enumerate(slices) if sl.series.startswith(f"S{args.series:g} ")
                or sl.series == f"S{args.series:g}"]
        if not pool:
            print(f"error: no series number {args.series:g} (see --list)", file=sys.stderr)
            return 1
    start = args.start - 1 if args.start > 0 else len(pool) + args.start
    v.index = pool[max(0, min(len(pool) - 1, start))]
    v.render()
    win.showFullScreen() if args.fullscreen else win.show()
    v.setFocus()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
