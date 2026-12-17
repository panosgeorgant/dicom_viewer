# dicom-viewer

A plain DICOM viewer for the command line. Point it at a folder and step through the
images with the keyboard. It sorts series by series, and slice by slice inside each series.

Needs only `numpy` and `PyQt5`. If `pydicom` is installed, the viewer uses it and can
open compressed files. Without it, a built-in reader handles uncompressed DICOM.

## Run

```bash
./dicom_viewer.py /path/to/scan          # all images in a folder (recursive)
./dicom_viewer.py                        # current directory
./dicom_viewer.py -l /path/to/scan       # list series and images in viewing order, no window
./dicom_viewer.py -S 5 /path/to/scan     # open at series number 5
./dicom_viewer.py -S 5 -s 40 -w 400 40 /path/to/scan   # image 40 of series 5, window 400 / level 40
./dicom_viewer.py --help
```

Or install it as a `dicom-viewer` command:

```bash
pip install .            # add [pydicom] for compressed-file support: pip install ".[pydicom]"
dicom-viewer /path/to/scan
```

## Keys

| Key | Action |
|---|---|
| → ↓ PgDn Space J | next image |
| ← ↑ PgUp Backspace K | previous image |
| N  ]  Tab  Ctrl+→ | next series |
| P  [  Ctrl+← | previous series (or the start of the current one) |
| Home / End | first / last image |
| Mouse wheel | scroll through images |
| Right-drag | window / level (horizontal = width, vertical = level) |
| R | reset window / level |
| F | fullscreen |
| O | open another folder |
| Q / Esc | quit |

## Image order

DICOM filenames are usually unique IDs (SOP Instance UIDs) that say nothing about slice
order, so the viewer sorts by the image headers instead:

1. folder
2. series: `SeriesNumber`, then `SeriesInstanceUID`
3. `InstanceNumber`, then `SliceLocation`
4. filename, compared so that `img2` comes before `img10` (last resort)

A file with several frames shows each frame as a separate image.

## Limitations of the built-in reader

The built-in reader (used when pydicom is not installed) supports uncompressed
little-endian files (implicit or explicit VR), with 8, 16 or 32 bits per pixel,
grayscale or RGB. Compressed, big-endian and deflated files need `pydicom`. JPEG-family
compression also needs a decoder plugin installed alongside pydicom, such as
`pylibjpeg` or GDCM.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

The tests create their own synthetic DICOM files in a temporary folder and contain no
patient data.

## Patient data

Do not commit scans. `.gitignore` ignores `*.dcm`, `DICOM/` and `DICOMDIR` folders,
and NIfTI files, everywhere in the repo. Keep real data outside the repo and point the
viewer at it.
