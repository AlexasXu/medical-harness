"""Stream a small, reproducible cohort out of the full local MIMIC CSVs."""
from __future__ import annotations

import hashlib
import json
import math
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .spec import (HISTORY_GROUPS, LABS, SPEC, TARGETS, VITALS,
                   history_group, medication_category)


def dump_json(path: Path, value):
    """Write artifacts atomically so a failed run cannot look complete."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_dataset_dir(run_dir: Path) -> Path:
    """A model-only experiment can share an immutable existing dataset."""
    manifest = run_dir / "training_manifest.json"
    if manifest.exists():
        data = json.loads(manifest.read_text(encoding="utf-8"))
        if data.get("dataset_dir"):
            return Path(data["dataset_dir"])
    return run_dir


def _sql_string(value) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def split_patient(subject_id: int, seed: int = SPEC.seed) -> str:
    n = int(hashlib.sha256(f"{seed}:{subject_id}".encode()).hexdigest()[:12], 16) % 100
    return "train" if n < 70 else "validation" if n < 85 else "test"


def _hours(start, end) -> float:
    return (pd.Timestamp(end) - pd.Timestamp(start)).total_seconds() / 3600


def _present(value) -> bool:
    return value is not None and not pd.isna(value)


def event_store_key(value) -> str:
    return pd.Timestamp(value).isoformat() if _present(value) else "missing"


def valid_lab(itemid: int, value, unit: str):
    """Explicit units and broad technical sanity bounds, never fitted on Y."""
    if itemid not in LABS or not _present(value):
        return None
    name, canonical_unit, factor, native_unit, low, high = LABS[itemid]
    value = float(value)
    if not math.isfinite(value) or not low <= value <= high:
        return None
    if str(unit).strip().lower() != native_unit.lower():
        return None
    return name, value * factor, canonical_unit


def valid_vital(itemid: int, value, unit: str):
    if itemid not in VITALS or not _present(value):
        return None
    name, expected_unit, low, high = VITALS[itemid]
    value = float(value)
    if not math.isfinite(value) or not low <= value <= high:
        return None
    aliases = {"bpm": {"bpm"}, "mmHg": {"mmhg"}, "%": {"%"},
               "breaths/min": {"insp/min", "breaths/min"},
               "°C": {"°c", "c"}, "°F": {"°f", "f"}}
    if str(unit).strip().lower() not in aliases[expected_unit]:
        return None
    if expected_unit == "°F":
        value = (value - 32) * 5 / 9
    return name, value, "°C" if name == "temperature" else expected_unit


def choose_label(candidates: list[dict], spec=SPEC):
    """Nearest measured value; earlier charttime and then source ID break ties."""
    start = spec.history_hours + spec.label_window_start
    end = spec.history_hours + spec.label_window_end
    target = spec.history_hours + spec.horizon_hours
    eligible = [row for row in candidates if start <= row["time_since_admission_hours"] <= end]
    return min(eligible, key=lambda r: (abs(r["time_since_admission_hours"] - target),
                                        r["time_since_admission_hours"],
                                        int(r.get("source_id", 0)))) if eligible else None


def is_known_input(row: dict, spec=SPEC) -> bool:
    chart = row.get("time_since_admission_hours")
    available = row.get("available_since_admission_hours")
    return (chart is not None and available is not None and
            0 <= chart <= spec.history_hours and 0 <= available <= spec.history_hours)


def _raw_view(con, name: str, path: Path):
    if not path.exists():
        raise FileNotFoundError(path)
    con.execute(f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM read_csv("
                f"{_sql_string(path)}, header=true, all_varchar=true)")


def _cached_query(con, path: Path, sql: str):
    if path.exists():
        print(f"[cache] {path.name}", flush=True)
    else:
        started = time.monotonic()
        print(f"[extract] {path.name} scanning source CSV…", flush=True)
        temporary = path.with_suffix(".tmp.parquet")
        con.execute(f"COPY ({sql}) TO {_sql_string(temporary)} (FORMAT PARQUET)")
        temporary.replace(path)
        print(f"[extract] {path.name} done in {time.monotonic()-started:.1f}s", flush=True)
    return con.execute(f"SELECT * FROM read_parquet({_sql_string(path)})").fetchdf()


def select_effective_prefix(cohort: pd.DataFrame, labs: pd.DataFrame, target: int):
    """Expand a fixed random prefix until exactly `target` admissions have a Y.

    Keep every unlabeled admission encountered in that prefix. The stopping rule
    uses label availability, never its numeric value or a model error.
    """
    effective = set()
    cohort_ids = set(int(x) for x in cohort.hadm_id)
    for row in labs.itertuples(index=False):
        if int(row.hadm_id) not in cohort_ids:
            continue
        hour = _hours(row.admittime, row.charttime)
        if (SPEC.history_hours + SPEC.label_window_start <= hour <=
                SPEC.history_hours + SPEC.label_window_end and
                valid_lab(int(row.itemid), row.value, row.unit) is not None):
            effective.add(int(row.hadm_id))
    count = 0
    for i, hadm in enumerate(cohort.hadm_id):
        count += int(hadm) in effective
        if count >= target:
            return cohort.iloc[:i+1].copy(), {
                "requested_effective_patients": target, "effective_patients": count,
                "candidate_patients_scanned": len(cohort),
                "candidate_patients_with_y": len(effective),
                "prefix_patients_retained": i+1,
                "definition": "at least one valid observed Y in the unchanged future window",
                "stopping_rule": "fixed md5-ranked patient prefix until target labeled cases; all unlabeled prefix cases retained",
            }
    raise ValueError(f"{len(cohort)}位候选中只有{len(effective)}位有有效Y，未达到{target}；请增大 --patients。")


def build_dataset(source_dir: Path, output_dir: Path, patients: int = 1000,
                  threads: int = 4, effective_patients: int = None) -> dict:
    import duckdb

    output_dir.mkdir(parents=True, exist_ok=True)
    cache = output_dir / "cache"
    cache.mkdir(exist_ok=True)
    source_names = ["hosp/patients.csv", "hosp/admissions.csv", "hosp/diagnoses_icd.csv",
                    "hosp/labevents.csv", "hosp/emar.csv", "icu/chartevents.csv",
                    "icu/procedureevents.csv", "icu/d_items.csv"]
    signature = {name: {"bytes": (source_dir / name).stat().st_size,
                        "mtime_ns": (source_dir / name).stat().st_mtime_ns}
                 for name in source_names}
    manifest = {"source_dir": str(source_dir.resolve()), "sources": signature,
                "task": SPEC.to_dict(), "requested_patients": patients,
                "builder_version": "1.0.0"}
    if effective_patients is not None:
        manifest.update({"effective_patients": effective_patients, "builder_version": "1.1.0"})
    manifest_path = output_dir / "dataset_manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("缓存的数据来源或任务定义已变化，请使用新的 --output-dir，避免混用实验。")
    dump_json(manifest_path, manifest)
    con = duckdb.connect()
    con.execute(f"SET threads={int(threads)}")
    con.execute("SET memory_limit='2GB'")
    con.execute(f"SET temp_directory={_sql_string(cache / 'duckdb_tmp')}")
    for name, filename in [("patients_raw", "hosp/patients.csv"),
                           ("admissions_raw", "hosp/admissions.csv")]:
        _raw_view(con, name, source_dir / filename)
    con.execute("""CREATE TABLE admissions AS SELECT
        CAST(subject_id AS BIGINT) subject_id, CAST(hadm_id AS BIGINT) hadm_id,
        TRY_CAST(admittime AS TIMESTAMP) admittime,
        TRY_CAST(dischtime AS TIMESTAMP) dischtime,
        TRY_CAST(deathtime AS TIMESTAMP) deathtime
        FROM admissions_raw""")
    cohort_name = "candidate_cohort.parquet" if effective_patients is not None else "cohort.parquet"
    cohort = _cached_query(con, cache / cohort_name, f"""
        WITH eligible AS (
            SELECT a.subject_id, a.hadm_id, a.admittime,
                a.admittime + INTERVAL '24 hours' cutoff,
                LEAST(CAST(p.anchor_age AS INT) + YEAR(a.admittime) - CAST(p.anchor_year AS INT), 90) age,
                p.gender, CAST(p.anchor_age AS INT) >= 90 age_topcoded,
                ROW_NUMBER() OVER (PARTITION BY a.subject_id ORDER BY a.admittime, a.hadm_id) rn
            FROM admissions a JOIN patients_raw p ON a.subject_id=CAST(p.subject_id AS BIGINT)
            WHERE a.dischtime > a.admittime + INTERVAL '24 hours'
              AND (a.deathtime IS NULL OR a.deathtime > a.admittime + INTERVAL '24 hours')
              AND CAST(p.anchor_age AS INT) + YEAR(a.admittime) - CAST(p.anchor_year AS INT) >= 18
        ) SELECT * EXCLUDE(rn) FROM eligible WHERE rn=1
          ORDER BY md5(CAST(subject_id AS VARCHAR) || ':{SPEC.seed}'), subject_id LIMIT {int(patients)}
    """)
    if len(cohort) < 10:
        raise ValueError("可用成人住院少于10例，无法构建可分割的Demo队列。")
    con.register("cohort", cohort)
    print(f"[cohort] {len(cohort)} adults, one admission per patient", flush=True)

    _raw_view(con, "labs_raw", source_dir / "hosp/labevents.csv")
    labs = _cached_query(con, cache / "labs.parquet", f"""
        SELECT c.hadm_id, c.admittime, CAST(l.itemid AS INT) itemid,
            CAST(l.labevent_id AS BIGINT) source_id,
            TRY_CAST(l.charttime AS TIMESTAMP) charttime,
            TRY_CAST(l.storetime AS TIMESTAMP) storetime,
            TRY_CAST(l.valuenum AS DOUBLE) AS "value", l.valueuom unit
        FROM labs_raw l JOIN cohort c ON TRY_CAST(l.hadm_id AS BIGINT)=c.hadm_id
            AND TRY_CAST(l.subject_id AS BIGINT)=c.subject_id
        WHERE l.itemid IN ('50931','50912','50971','50983')
            AND TRY_CAST(l.charttime AS TIMESTAMP) BETWEEN c.admittime AND c.admittime + INTERVAL '54 hours'
    """)
    selection = None
    if effective_patients is not None:
        cohort, selection = select_effective_prefix(cohort, labs, effective_patients)
        cohort.to_parquet(cache / "cohort.parquet", index=False)
        con.unregister("cohort")
        con.register("cohort", cohort)
        print(f"[cohort] retained {len(cohort)} patients including exactly {effective_patients} with observed Y", flush=True)
    _raw_view(con, "diagnoses_raw", source_dir / "hosp/diagnoses_icd.csv")
    histories = _cached_query(con, cache / "prior_history.parquet", """
        SELECT c.hadm_id, a.hadm_id prior_hadm_id, d.icd_code, d.icd_version
        FROM cohort c JOIN admissions a ON a.subject_id=c.subject_id AND a.dischtime < c.admittime
        LEFT JOIN diagnoses_raw d ON TRY_CAST(d.hadm_id AS BIGINT)=a.hadm_id
    """)
    _raw_view(con, "vitals_raw", source_dir / "icu/chartevents.csv")
    vitals = _cached_query(con, cache / "vitals.parquet", f"""
        SELECT c.hadm_id, c.admittime, CAST(v.itemid AS INT) itemid,
            TRY_CAST(v.stay_id AS BIGINT) stay_id,
            TRY_CAST(v.charttime AS TIMESTAMP) charttime,
            TRY_CAST(v.storetime AS TIMESTAMP) storetime,
            TRY_CAST(v.valuenum AS DOUBLE) AS "value", v.valueuom unit
        FROM vitals_raw v JOIN cohort c ON TRY_CAST(v.hadm_id AS BIGINT)=c.hadm_id
            AND TRY_CAST(v.subject_id AS BIGINT)=c.subject_id
        WHERE v.itemid IN ({','.join(repr(str(k)) for k in VITALS)})
            AND TRY_CAST(v.charttime AS TIMESTAMP) BETWEEN c.admittime AND c.cutoff
    """)
    _raw_view(con, "emar_raw", source_dir / "hosp/emar.csv")
    medications = _cached_query(con, cache / "medications.parquet", """
        SELECT c.hadm_id, c.admittime, e.emar_id source_id, e.medication,
            TRY_CAST(e.charttime AS TIMESTAMP) charttime,
            TRY_CAST(e.storetime AS TIMESTAMP) storetime
        FROM emar_raw e JOIN cohort c ON TRY_CAST(e.hadm_id AS BIGINT)=c.hadm_id
            AND TRY_CAST(e.subject_id AS BIGINT)=c.subject_id
        WHERE e.event_txt='Administered'
            AND TRY_CAST(e.charttime AS TIMESTAMP) BETWEEN c.admittime AND c.cutoff
            AND TRY_CAST(e.storetime AS TIMESTAMP) BETWEEN c.admittime AND c.cutoff
    """)
    _raw_view(con, "procedures_raw", source_dir / "icu/procedureevents.csv")
    _raw_view(con, "items_raw", source_dir / "icu/d_items.csv")
    procedures = _cached_query(con, cache / "procedures.parquet", """
        SELECT c.hadm_id, c.admittime, p.orderid source_id, p.itemid, i.label AS "name",
            TRY_CAST(p.starttime AS TIMESTAMP) charttime,
            TRY_CAST(p.endtime AS TIMESTAMP) endtime,
            TRY_CAST(p.storetime AS TIMESTAMP) storetime
        FROM procedures_raw p JOIN cohort c ON TRY_CAST(p.hadm_id AS BIGINT)=c.hadm_id
            AND TRY_CAST(p.subject_id AS BIGINT)=c.subject_id
        LEFT JOIN items_raw i ON i.itemid=p.itemid
        WHERE p.statusdescription='FinishedRunning'
            AND TRY_CAST(p.starttime AS TIMESTAMP) >= c.admittime
            AND TRY_CAST(p.endtime AS TIMESTAMP) BETWEEN c.admittime AND c.cutoff
            AND TRY_CAST(p.storetime AS TIMESTAMP) BETWEEN c.admittime AND c.cutoff
    """)
    con.close()

    samples = {}
    for row in cohort.itertuples(index=False):
        samples[row.hadm_id] = {
            "sample_id": f"mimic-{row.subject_id}-{row.hadm_id}",
            "subject_id": int(row.subject_id), "hadm_id": int(row.hadm_id),
            "split": split_patient(int(row.subject_id)), "admittime": row.admittime.isoformat(),
            "cutoff": row.cutoff.isoformat(), "task_version": SPEC.version,
            "static": {"age_capped_90": float(row.age), "male": float(row.gender == "M"),
                       "age_topcoded": float(row.age_topcoded), "prior_admissions": 0,
                       **{group: 0 for group in HISTORY_GROUPS}},
            "history_sources": [], "x_events": [], "a_events": [],
            "y": [None] * len(TARGETS), "y_mask": [0] * len(TARGETS),
            "label_events": [None] * len(TARGETS),
        }
    prior_ids = {hadm: set() for hadm in samples}
    for row in histories.itertuples(index=False):
        sample = samples[int(row.hadm_id)]
        prior_ids[row.hadm_id].add(int(row.prior_hadm_id))
        if _present(row.icd_code):
            groups = history_group(str(row.icd_code), str(row.icd_version))
            for group in groups:
                sample["static"][group] = 1
            if groups:
                sample["history_sources"].append({
                    "hadm_id": int(row.prior_hadm_id), "icd_code": str(row.icd_code),
                    "icd_version": str(row.icd_version), "groups": groups,
                    "source_table": "hosp/diagnoses_icd.csv (prior discharged admission only)",
                })
    for hadm, ids in prior_ids.items():
        samples[hadm]["static"]["prior_admissions"] = len(ids)
    dropped = Counter()
    label_candidates = {hadm: {target: [] for target in TARGETS} for hadm in samples}
    for frame, table, converter in [(labs, "hosp/labevents.csv", valid_lab),
                                    (vitals, "icu/chartevents.csv", valid_vital)]:
        for ordinal, row in enumerate(frame.itertuples(index=False)):
            if int(row.hadm_id) not in samples:
                continue
            result = converter(int(row.itemid), row.value, row.unit)
            if result is None:
                dropped[f"{table}:invalid_value_or_unit"] += 1
                continue
            variable, value, unit = result
            chart_hours = _hours(row.admittime, row.charttime)
            store_hours = _hours(row.admittime, row.storetime) if _present(row.storetime) else None
            event = {"variable": variable, "value": value, "unit": unit,
                     "time_since_admission_hours": chart_hours,
                     "available_since_admission_hours": max(chart_hours, store_hours) if store_hours is not None else None,
                     "charttime": row.charttime.isoformat(),
                     "storetime": row.storetime.isoformat() if _present(row.storetime) else None,
                     "observed": True, "source_table": table,
                     "source_id": int(row.source_id) if table.startswith("hosp") else
                         f"{row.stay_id}:{row.itemid}:{row.charttime.isoformat()}:{event_store_key(row.storetime)}",
                     "native_value": float(row.value), "native_unit": str(row.unit),
                     "itemid": int(row.itemid)}
            sample = samples[int(row.hadm_id)]
            if is_known_input(event):
                sample["x_events"].append(event)
            elif chart_hours <= SPEC.history_hours:
                dropped[f"{table}:not_available_at_cutoff"] += 1
            if table.startswith("hosp"):
                label_candidates[row.hadm_id][variable].append(event)
    for hadm, sample in samples.items():
        sample["x_events"].sort(key=lambda e: (e["time_since_admission_hours"], str(e["source_id"])))
        for j, target in enumerate(TARGETS):
            chosen = choose_label(label_candidates[hadm][target])
            if chosen:
                sample["y"][j] = chosen["value"]
                sample["y_mask"][j] = 1
                sample["label_events"][j] = chosen

    for row in medications.itertuples(index=False):
        if not _present(row.medication):
            continue
        samples[int(row.hadm_id)]["a_events"].append({
            "category": medication_category(row.medication), "name": row.medication,
            "time_since_admission_hours": _hours(row.admittime, row.charttime),
            "available_since_admission_hours": max(_hours(row.admittime, row.charttime), _hours(row.admittime, row.storetime)),
            "source_table": "hosp/emar.csv", "source_id": row.source_id,
            "event_status": "Administered", "dose": None,
        })
    for row in procedures.itertuples(index=False):
        samples[int(row.hadm_id)]["a_events"].append({
            "category": "executed_procedure", "name": row.name or str(row.itemid),
            "time_since_admission_hours": _hours(row.admittime, row.endtime),
            "available_since_admission_hours": max(_hours(row.admittime, row.endtime), _hours(row.admittime, row.storetime)),
            "start_hours": _hours(row.admittime, row.charttime),
            "source_table": "icu/procedureevents.csv", "source_id": row.source_id,
            "event_status": "FinishedRunning",
        })
    for sample in samples.values():
        sample["a_events"].sort(key=lambda e: e["available_since_admission_hours"])
    rows = sorted(samples.values(), key=lambda s: s["sample_id"])
    temporary = output_dir / "samples.jsonl.tmp"
    index_tmp = output_dir / "sample_index.jsonl.tmp"
    with temporary.open("wb") as f, index_tmp.open("w", encoding="utf-8") as index:
        for row in rows:
            payload = (json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n").encode("utf-8")
            index.write(json.dumps({"sample_id": row["sample_id"], "subject_id": row["subject_id"],
                                    "hadm_id": row["hadm_id"], "split": row["split"],
                                    "has_y": any(row["y_mask"]), "offset": f.tell(), "length": len(payload)},
                                   ensure_ascii=False)+"\n")
            f.write(payload)
    temporary.replace(output_dir / "samples.jsonl")
    index_tmp.replace(output_dir / "sample_index.jsonl")
    coverage = {}
    for split in ["train", "validation", "test"]:
        group = [r for r in rows if r["split"] == split]
        coverage[split] = {
            "patients": len(group), "samples_with_any_y": sum(any(r["y_mask"]) for r in group),
            "samples_with_x": sum(bool(r["x_events"]) for r in group),
            "samples_with_a": sum(bool(r["a_events"]) for r in group),
            "samples_with_icu_vitals": sum(any(e["source_table"].startswith("icu") for e in r["x_events"]) for r in group),
            "labels": {target: sum(r["y_mask"][j] for r in group) for j, target in enumerate(TARGETS)},
        }
    report = {"task": SPEC.to_dict(), "data_source": "local MIMIC-IV v3.1",
              "patients": len(rows), "samples": len(rows), "coverage": coverage,
              "dropped_events": dict(dropped), "source_signature": signature,
              "x_events": sum(len(r["x_events"]) for r in rows),
              "a_events": sum(len(r["a_events"]) for r in rows),
              "label_rule": "closest to admission+48h within [42h,54h]; earlier wins ties",
              "split_rule": "sha256(seed:subject_id); patient-disjoint; one admission per subject",
              "notes_used": False, "llm_labels_used": False}
    if selection:
        report["effective_selection"] = selection
        actual = sum(values["samples_with_any_y"] for values in coverage.values())
        if actual != effective_patients:
            raise AssertionError(f"有效病例目标不一致：{actual} vs {effective_patients}")
    dump_json(output_dir / "dataset_report.json", report)
    print(f"[dataset] {len(rows)} samples; X={report['x_events']}, A={report['a_events']}", flush=True)
    return report


def load_samples(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_one_sample(path: Path, sample_id: str = None, split: str = None,
                    require_label: bool = False):
    """Read one raw case without loading a large event history file in memory."""
    index_path = path.with_name("sample_index.jsonl")
    if index_path.exists():
        with index_path.open(encoding="utf-8") as index:
            for line in index:
                row = json.loads(line)
                if ((sample_id is None or row["sample_id"] == sample_id) and
                        (split is None or row["split"] == split) and
                        (not require_label or row["has_y"])):
                    with path.open("rb") as raw:
                        raw.seek(row["offset"])
                        sample = json.loads(raw.read(row["length"]))
                    if sample["sample_id"] != row["sample_id"]:
                        raise ValueError("病例索引与事件文件不一致，请重新构建数据")
                    return sample
        return None
    with path.open(encoding="utf-8") as raw:
        for line in raw:
            sample = json.loads(line)
            if ((sample_id is None or sample["sample_id"] == sample_id) and
                    (split is None or sample["split"] == split) and
                    (not require_label or any(sample["y_mask"]))):
                return sample
    return None
