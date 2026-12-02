#!/usr/bin/env python3
"""Relocate only directory references in forecasting training manifests.

Default is preview. --apply writes each changed manifest with a .pre-migration
backup. Patient events, labels, model weights and content hashes are untouched.
"""
import argparse
import json
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--old-root", required=True)
    parser.add_argument("--new-root", required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    old = args.old_root.rstrip("/") + "/"
    new = args.new_root.rstrip("/") + "/"
    changes = []
    for path in sorted(args.run_root.rglob("training_manifest.json")):
        data = json.loads(path.read_text())
        edits = {}
        for key in ("dataset_dir", "context_dir"):
            value = data.get(key)
            if isinstance(value, str) and value.startswith(old):
                updated = new + value[len(old):]
                if not Path(updated).is_dir():
                    raise SystemExit(f"目标目录不存在，未写入当前文件：{updated}")
                edits[key] = {"before": value, "after": updated}
                data[key] = updated
        if edits:
            changes.append({"file": str(path), "changes": edits})
            if args.apply:
                backup = path.with_suffix(".json.pre-migration")
                if not backup.exists():
                    shutil.copy2(path, backup)
                temporary = path.with_suffix(".json.tmp")
                temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2))
                temporary.replace(path)
    print(json.dumps({"applied": args.apply, "changed_files": len(changes), "changes": changes},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
