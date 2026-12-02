"""Immutable, timestamp-gated treatment sidecar; never use prescribed dose_due."""
from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from .dataset import (_cached_query, _raw_view, _sql_string, dump_json,
                      file_sha256, resolve_dataset_dir)


FLUID_ITEMS = {225158: "saline_09", 225159: "saline_045", 220949: "dextrose_5",
               220950: "dextrose_10", 220953: "ringers", 220955: "ringers",
               220956: "ringers"}
FLUID_TYPES = sorted(set(FLUID_ITEMS.values()))
DOSE_CATEGORIES = {"insulin", "glucose_dextrose", "potassium", "diuretics", "steroids"}


def _text(value):
    return "" if value is None or pd.isna(value) else str(value).strip()


def parse_dose(value, unit):
    """Accept explicit numeric administered amounts; no ranges/free-text guessing."""
    value, unit = _text(value), _text(unit).lower()
    if not re.fullmatch(r"(?:\d+(?:\.\d*)?|\.\d+)", value):
        return None
    units = {"mg": ("mg", 1), "g": ("mg", 1000), "mcg": ("mg", .001),
             "ug": ("mg", .001), "unit": ("unit", 1), "units": ("unit", 1),
             "meq": ("mEq", 1), "mmol": ("mmol", 1), "ml": ("mL", 1)}
    if unit not in units:
        return None
    canonical, factor = units[unit]
    number = float(value) * factor
    return (number, canonical) if math.isfinite(number) and number >= 0 else None


def aggregate_emar_detail(rows):
    """Sum distinct formulary components, not the parent/order row.

    Duplicate identical rows are ignored; conflicting ordinals, unknown component
    amounts or mixed units make the dose unknown, rather than a partial total.
    """
    rows = list(rows)
    routes = sorted({_text(r.get("route")).upper() for r in rows if _text(r.get("route"))})
    components = defaultdict(set)
    for row in rows:
        ordinal = _text(row.get("parent_field_ordinal"))
        if ordinal:
            components[ordinal].add((_text(row.get("dose_given")), _text(row.get("dose_given_unit"))))
    amount, unit, status = None, None, "missing"
    if components:
        parsed = []
        status = "ambiguous_or_unparseable"
        for values in components.values():
            if len(values) != 1:
                break
            result = parse_dose(*next(iter(values)))
            if result is None:
                break
            parsed.append(result)
        if len(parsed) == len(components) and len({v[1] for v in parsed}) == 1:
            amount, unit, status = sum(v[0] for v in parsed), parsed[0][1], "observed"
    return {"dose": amount, "dose_unit": unit, "dose_status": status,
            "route": routes[0] if len(routes) == 1 else "mixed" if routes else None,
            "component_count": len(components), "source_table": "hosp/emar_detail.csv"}


def dose_key(event, detail):
    if event["category"] not in DOSE_CATEGORIES or detail.get("dose") is None:
        return None
    # Never sum different drugs just because they share a category or unit.
    name = " ".join(event["name"].lower().split())
    return name + "|" + detail["dose_unit"]


def route_group(route):
    route = (route or "").upper()
    if route.startswith("IV"):
        return "iv"
    if route in {"PO", "PO/NG", "NG", "OG", "GT", "ORAL"}:
        return "enteral"
    return "other_known" if route and route != "MIXED" else "unknown"


def build_treatment_context(dataset_dir: Path, source_dir: Path, output_dir: Path):
    import duckdb
    dataset_dir = resolve_dataset_dir(dataset_dir)
    if dataset_dir.resolve() == output_dir.resolve():
        raise ValueError("治疗侧车必须写入独立目录，不能覆盖原始实验")
    output_dir.mkdir(parents=True, exist_ok=True)
    cache = output_dir / "cache"
    cache.mkdir(exist_ok=True)
    source_files = [source_dir/"hosp/emar_detail.csv", source_dir/"icu/inputevents.csv"]
    signature = {str(p.resolve()): {"bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
                 for p in source_files}
    manifest = {"version": "treatment_context_v1", "dataset_dir": str(dataset_dir.resolve()),
                "data_sha256": file_sha256(dataset_dir/"samples.jsonl"), "sources": signature}
    manifest_path = output_dir/"context_manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("侧车来源已改变，请使用新的输出目录")
    dump_json(manifest_path, manifest)
    # Read only the compact medication cache and cohort, not the 500MB histories.
    medications = pd.read_parquet(dataset_dir/"cache/medications.parquet")
    medications["subject_id"] = medications["source_id"].str.split("-").str[0].astype("int64")
    cohort = pd.read_parquet(dataset_dir/"cache/cohort.parquet")
    con = duckdb.connect()
    con.execute("SET threads=4")
    con.execute("SET memory_limit='2GB'")
    con.execute(f"SET temp_directory={_sql_string(cache/'duckdb_tmp')}")
    con.register("meds", medications)
    con.register("cohort", cohort)
    _raw_view(con, "detail_raw", source_files[0])
    details = _cached_query(con, cache/"emar_details.parquet", """
        SELECT d.emar_id, d.parent_field_ordinal, d.dose_given, d.dose_given_unit, d.route
        FROM detail_raw d JOIN meds m ON d.emar_id=m.source_id
          AND TRY_CAST(d.subject_id AS BIGINT)=m.subject_id
    """)
    _raw_view(con, "inputs_raw", source_files[1])
    fluids = _cached_query(con, cache/"fluids.parquet", f"""
        SELECT c.hadm_id, i.stay_id, i.orderid, TRY_CAST(i.itemid AS INT) itemid,
            TRY_CAST(i.starttime AS TIMESTAMP) starttime,
            TRY_CAST(i.endtime AS TIMESTAMP) endtime,
            TRY_CAST(i.storetime AS TIMESTAMP) storetime,
            TRY_CAST(i.amount AS DOUBLE) amount, i.amountuom,
            epoch(TRY_CAST(i.endtime AS TIMESTAMP)-c.admittime)/3600 AS chart_hours,
            epoch(TRY_CAST(i.storetime AS TIMESTAMP)-c.admittime)/3600 AS store_hours
        FROM inputs_raw i JOIN cohort c ON TRY_CAST(i.hadm_id AS BIGINT)=c.hadm_id
          AND TRY_CAST(i.subject_id AS BIGINT)=c.subject_id
        WHERE i.itemid IN ({','.join(repr(str(i)) for i in FLUID_ITEMS)})
          AND TRY_CAST(i.starttime AS TIMESTAMP)>=c.admittime
          AND TRY_CAST(i.endtime AS TIMESTAMP) BETWEEN c.admittime AND c.cutoff
          AND TRY_CAST(i.storetime AS TIMESTAMP) BETWEEN c.admittime AND c.cutoff
          AND i.statusdescription='FinishedRunning'
    """)
    con.close()
    print(f"[context] aggregating {len(details)} component/parent rows", flush=True)
    by_emar = {str(key): aggregate_emar_detail(frame.to_dict("records"))
               for key, frame in details.groupby("emar_id", sort=False)}
    by_hadm = defaultdict(lambda: {"emar_details": {}, "fluids": []})
    status = Counter()
    for row in medications.itertuples(index=False):
        detail = by_emar.get(row.source_id, aggregate_emar_detail([]))
        by_hadm[int(row.hadm_id)]["emar_details"][str(row.source_id)] = detail
        status[detail["dose_status"]] += 1
    dropped_fluids = 0
    for row in fluids.itertuples(index=False):
        if not (pd.notna(row.amount) and math.isfinite(row.amount) and row.amount >= 0
                and _text(row.amountuom).lower() == "ml"
                and 0 <= row.chart_hours <= max(row.chart_hours, row.store_hours) <= 24):
            dropped_fluids += 1
            continue
        by_hadm[int(row.hadm_id)]["fluids"].append({
            "type": FLUID_ITEMS[int(row.itemid)], "amount_ml": float(row.amount),
            "time_since_admission_hours": float(row.chart_hours),
            "available_since_admission_hours": float(max(row.chart_hours, row.store_hours)),
            "source_id": f"{row.stay_id}:{row.orderid}:{row.itemid}:{row.starttime.isoformat()}:{row.endtime.isoformat()}",
            "itemid": int(row.itemid), "source_table": "icu/inputevents.csv",
            "event_status": "FinishedRunning"})
    temporary = output_dir/"treatment_context.jsonl.tmp"
    with temporary.open("w", encoding="utf-8") as f:
        for row in cohort.itertuples(index=False):
            payload = {"sample_id": f"mimic-{row.subject_id}-{row.hadm_id}",
                       **by_hadm[int(row.hadm_id)]}
            f.write(json.dumps(payload, ensure_ascii=False, allow_nan=False)+"\n")
    temporary.replace(output_dir/"treatment_context.jsonl")
    report = {**manifest, "samples": len(cohort), "medication_events": len(medications),
              "dose_status": dict(status), "fluid_events": sum(len(v["fluids"]) for v in by_hadm.values()),
              "dropped_fluids": dropped_fluids,
              "context_sha256": file_sha256(output_dir/"treatment_context.jsonl"),
              "limitations": ["emar_detail has no independent storetime: availability inherits parent eMAR; retrospective correction timing cannot be verified",
                              "completed ICU fluid segments only; unfinished infusions and ward fluids not reconstructed",
                              "fluid segments are separate context, never added to eMAR dose totals; no claimed complete fluid balance"],
              "dose_rule": "sum actual dose_given on distinct non-null component ordinals, reject conflicting/unknown components; never dose_due"}
    dump_json(output_dir/"context_report.json", report)
    print(f"[context] dose status={dict(status)}, fluids={report['fluid_events']}", flush=True)
    return report


def attach_context(samples, context_dir: Path, verify=True, expected_data_sha256=None):
    report = json.loads((context_dir/"context_report.json").read_text())
    if expected_data_sha256 and report["data_sha256"] != expected_data_sha256:
        raise ValueError("治疗侧车不属于当前数据集")
    if verify and file_sha256(context_dir/"treatment_context.jsonl") != report["context_sha256"]:
        raise ValueError("治疗侧车文件摘要不匹配")
    wanted = {s["sample_id"]: s for s in samples}
    found = set()
    with (context_dir/"treatment_context.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            if row["sample_id"] in wanted:
                wanted[row["sample_id"]]["treatment_context"] = row
                found.add(row["sample_id"])
    if found != set(wanted):
        raise ValueError("治疗侧车缺少病例，拒绝静默按无治疗处理")
    return report
