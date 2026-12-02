#!/usr/bin/env python3
"""Download the official SMART on FHIR CC0 10-patient Synthea sample."""

from __future__ import annotations

import argparse
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path


URL = "https://github.com/smart-on-fhir/sample-bulk-fhir-datasets/archive/refs/heads/10-patients.zip"
EXPECTED_DIR = "sample-bulk-fhir-datasets-10-patients"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="data/open_ehr")
    args = parser.parse_args()
    output_root = Path(args.output_dir).resolve()
    target = output_root / EXPECTED_DIR
    if target.exists():
        print(f"已存在，跳过下载：{target}")
        return
    output_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="synthea_fhir_") as tmp:
        archive = Path(tmp) / "sample.zip"
        print(f"下载：{URL}")
        urllib.request.urlretrieve(URL, archive)
        extract_root = Path(tmp) / "extract"
        with zipfile.ZipFile(archive) as package:
            for member in package.infolist():
                destination = (extract_root / member.filename).resolve()
                if extract_root.resolve() not in destination.parents and destination != extract_root.resolve():
                    raise RuntimeError(f"压缩包包含不安全路径：{member.filename}")
            package.extractall(extract_root)
        source = extract_root / EXPECTED_DIR
        if not source.exists():
            raise RuntimeError(f"压缩包结构变化，未找到：{EXPECTED_DIR}")
        shutil.copytree(source, target)
    print(f"完成：{target}")


if __name__ == "__main__":
    main()
