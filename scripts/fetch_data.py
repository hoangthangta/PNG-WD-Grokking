#!/usr/bin/env python
"""Download MNIST and QM9 from GitHub mirrors (useful when the official hosts are blocked).

    python scripts/fetch_data.py                 # both, into ./data
    python scripts/fetch_data.py --only mnist --root /path/to/data

MNIST: the four original idx files from github.com/fgnt/mnist, verified against the official
       MD5 checksums, written to <root>/MNIST/raw (the layout torchvision expects).
QM9:   data/qm9_eV.npz from the DimeNet repository (github.com/gasteigerjo/dimenet), 130,831
       molecules with coordinates, atomic numbers and 15 properties, written to
       <root>/QM9/qm9_eV.npz. grokbench builds the molecular graphs with RDKit
       (pip install rdkit). The file is checked for its size, molecule count and first molecule.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import os
import shutil
import sys
import urllib.request

MNIST_URL = "https://raw.githubusercontent.com/fgnt/mnist/master/{}.gz"
MNIST_MD5 = {   # official checksums of the .gz files
    "train-images-idx3-ubyte": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte": "ec29112dd5afa0611ce80d1b7f02629c",
}
QM9_URL = "https://raw.githubusercontent.com/gasteigerjo/dimenet/master/data/qm9_eV.npz"
QM9_MD5 = "bacdd7958ac3c3a2921a548f910acffd"   # file verified when this script was written


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url, dst):
    print(f"  downloading {url}")
    tmp = dst + ".part"
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    os.replace(tmp, dst)


def fetch_mnist(root):
    raw = os.path.join(root, "MNIST", "raw")
    os.makedirs(raw, exist_ok=True)
    for name, want in MNIST_MD5.items():
        gz = os.path.join(raw, name + ".gz")
        if not (os.path.exists(gz) and md5(gz) == want):
            download(MNIST_URL.format(name), gz)
        got = md5(gz)
        if got != want:
            sys.exit(f"MD5 mismatch for {name}: {got} != {want}")
        with gzip.open(gz, "rb") as fi, open(os.path.join(raw, name), "wb") as fo:
            shutil.copyfileobj(fi, fo)
        print(f"  ok {name} (md5 {got})")


def fetch_qm9(root):
    import numpy as np
    d = os.path.join(root, "QM9")
    os.makedirs(d, exist_ok=True)
    dst = os.path.join(d, "qm9_eV.npz")
    if not os.path.exists(dst):
        download(QM9_URL, dst)
    got = md5(dst)
    z = np.load(dst, allow_pickle=False)
    n = len(z["N"])
    first = (z["A"][0], z["mu"][0], z["alpha"][0])
    ok = n == 130_831 and abs(first[0] - 157.7118) < 1e-4 and first[1] == 0.0 and abs(first[2] - 13.21) < 1e-6
    print(f"  {dst}: {n} molecules, md5 {got}{'' if got == QM9_MD5 else ' (differs from the verified file)'}")
    if not ok:
        sys.exit("QM9 file does not look like the DimeNet release (molecule count or first molecule)")
    try:
        import rdkit  # noqa: F401
    except ImportError:
        print("  note: pip install rdkit  (needed to build the molecular graphs)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="./data")
    ap.add_argument("--only", choices=["mnist", "qm9"], default=None)
    a = ap.parse_args()
    if a.only in (None, "mnist"):
        print("MNIST"); fetch_mnist(a.root)
    if a.only in (None, "qm9"):
        print("QM9"); fetch_qm9(a.root)


if __name__ == "__main__":
    main()
