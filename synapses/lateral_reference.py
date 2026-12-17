"""Cross-check the published Fig 2B workbook against the archived reconstruction."""
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

from .lateral import CUTOFF, FIT_HZ, readings, stimulus
from .lateral_study import OUT, rms


def reference(path):
    if hashlib.md5(path.read_bytes()).hexdigest() != "38bc0b1d994a702c08f6a2966d835f6c":
        raise ValueError("Expected the original Zenodo 18045004 workbook")
    with zipfile.ZipFile(path) as book:
        sheet = ET.fromstring(book.read("xl/worksheets/sheet1.xml"))
    cells = {c.get("r"): c.findtext("{*}v") for c in sheet.iterfind(".//{*}c")}
    return np.array([[float(cells[f"{c}{r}"]) for r in range(2, 501)] for c in "BCDEHI"])


def verify(path=Path(".cache/switch.xlsx")):
    wt, wt_fit, kd, kd_fit, time, odor = reference(path)
    np.testing.assert_allclose([wt, kd], readings()[:, [0, 2]].T, atol=1e-12, rtol=0)
    np.testing.assert_allclose(time, np.arange(len(time)) / FIT_HZ, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(odor, stimulus(len(time)))
    with np.load(OUT / "source.npz") as saved:
        for group, data, fit in (("WT", wt, wt_fit), ("KD", kd, kd_fit)):
            late = rms(data[CUTOFF:], fit[CUTOFF:])
            difference = rms(saved[group].mean(1), fit)
            print(f"{group} published post-offset RMSE {late:.6f}, "
                  f"reconstruction vs published fit RMSE {difference:.6f}")


if __name__ == "__main__":
    verify()
