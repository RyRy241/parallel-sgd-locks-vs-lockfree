#!/usr/bin/env python3
"""Download MNIST and write it as CSV in the Kaggle "MNIST in CSV" layout.

Output (same format as https://www.kaggle.com/datasets/oddrationale/mnist-in-csv):
    data/mnist_train.csv  60,000 rows
    data/mnist_test.csv   10,000 rows
Each file has a header row "label,1x1,1x2,...,28x28" and one image per row:
the label first, then 784 pixel values in 0..255.

If you already downloaded the Kaggle CSV files, just copy them into data/
and skip this script.

Usage:  python3 scripts/get_mnist.py [output_dir]
"""
import gzip
import os
import struct
import sys
import urllib.request

MIRRORS = [
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "https://raw.githubusercontent.com/fgnt/mnist/master/",
]
FILES = {
    "train": ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz", 60000),
    "test": ("t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz", 10000),
}


def fetch(name):
    last_error = None
    for base in MIRRORS:
        url = base + name
        try:
            with urllib.request.urlopen(url, timeout=60) as resp:
                data = resp.read()
            print(f"  downloaded {name} from {base}")
            return gzip.decompress(data)
        except Exception as exc:  # try the next mirror
            last_error = exc
    raise SystemExit(f"Could not download {name} from any mirror: {last_error}")


def parse_images(raw, expected):
    magic, count, rows, cols = struct.unpack(">IIII", raw[:16])
    assert magic == 2051 and count == expected and rows == 28 and cols == 28, "bad image file"
    return raw[16:], rows * cols


def parse_labels(raw, expected):
    magic, count = struct.unpack(">II", raw[:8])
    assert magic == 2049 and count == expected, "bad label file"
    return raw[8:]


def write_csv(path, pixels, size, labels):
    header = "label," + ",".join(f"{r}x{c}" for r in range(1, 29) for c in range(1, 29))
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(header + "\n")
        for i, label in enumerate(labels):
            row = pixels[i * size:(i + 1) * size]
            f.write(str(label) + "," + ",".join(map(str, row)) + "\n")
    os.replace(tmp, path)


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "data")
    os.makedirs(out_dir, exist_ok=True)
    for split, (img_name, lbl_name, count) in FILES.items():
        path = os.path.join(out_dir, f"mnist_{split}.csv")
        if os.path.exists(path):
            print(f"{path} already exists, skipping")
            continue
        print(f"Fetching MNIST {split} set")
        pixels, size = parse_images(fetch(img_name), count)
        labels = parse_labels(fetch(lbl_name), count)
        write_csv(path, pixels, size, labels)
        print(f"  wrote {path} ({count} rows)")


if __name__ == "__main__":
    main()
