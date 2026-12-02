"""The experiment contract, shared by extraction, training, tests and the UI."""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class TaskSpec:
    version: str = "mimic_iv_31_observed_lab_v1"
    history_hours: float = 24.0
    horizon_hours: float = 24.0
    label_window_start: float = 18.0  # relative to prediction cutoff
    label_window_end: float = 30.0
    bin_hours: float = 1.0
    seed: int = 20261020

    def to_dict(self):
        return asdict(self)


SPEC = TaskSpec()
TARGETS = ["glucose", "creatinine", "potassium", "sodium"]
LABS = {
    50931: ("glucose", "mmol/L", 1 / 18.01559, "mg/dL", 10.0, 2000.0),
    50912: ("creatinine", "μmol/L", 88.4, "mg/dL", 0.05, 30.0),
    50971: ("potassium", "mmol/L", 1.0, "mEq/L", 1.0, 10.0),
    50983: ("sodium", "mmol/L", 1.0, "mEq/L", 80.0, 200.0),
}
VITALS = {
    220045: ("heart_rate", "bpm", 20.0, 300.0),
    220050: ("systolic_bp", "mmHg", 40.0, 300.0),
    220179: ("systolic_bp", "mmHg", 40.0, 300.0),
    220051: ("diastolic_bp", "mmHg", 20.0, 200.0),
    220180: ("diastolic_bp", "mmHg", 20.0, 200.0),
    220210: ("respiratory_rate", "breaths/min", 2.0, 80.0),
    220277: ("spo2", "%", 40.0, 100.0),
    223762: ("temperature", "°C", 25.0, 45.0),
    223761: ("temperature", "°F", 77.0, 113.0),
}
VARIABLES = TARGETS + ["heart_rate", "systolic_bp", "diastolic_bp",
                       "respiratory_rate", "spo2", "temperature"]
LABELS = {
    "glucose": "血糖", "creatinine": "肌酐", "potassium": "钾", "sodium": "钠",
    "heart_rate": "心率", "systolic_bp": "收缩压", "diastolic_bp": "舒张压",
    "respiratory_rate": "呼吸频率", "spo2": "血氧饱和度", "temperature": "体温",
}
UNITS = {row[0]: row[1] for row in LABS.values()}
UNITS.update({row[0]: "°C" if row[0] == "temperature" else row[1] for row in VITALS.values()})
TREATMENTS = ["insulin", "glucose_dextrose", "potassium", "diuretics",
              "antibiotics", "anticoagulants", "steroids", "antihypertensives",
              "other_medication", "executed_procedure"]
HISTORY_GROUPS = ["diabetes", "hypertension", "kidney_disease", "heart_failure",
                  "coronary_disease", "liver_disease", "copd", "cancer"]
STATIC_FEATURES = ["age_capped_90", "male", "age_topcoded", "prior_admissions"] + HISTORY_GROUPS


def medication_category(name: str) -> str:
    text = name.lower()
    patterns = {
        "insulin": ("insulin",),
        "glucose_dextrose": ("dextrose", "glucose"),
        "potassium": ("potassium",),
        "diuretics": ("furosemide", "bumetanide", "torsemide", "spironolactone", "hydrochlorothiazide"),
        "antibiotics": ("vancomycin", "cef", "cillin", "meropenem", "azithromycin", "ciprofloxacin", "metronidazole"),
        "anticoagulants": ("heparin", "enoxaparin", "warfarin", "apixaban"),
        "steroids": ("prednisone", "methylprednisolone", "hydrocortisone", "dexamethasone"),
        "antihypertensives": ("metoprolol", "labetalol", "amlodipine", "lisinopril", "losartan", "hydralazine"),
    }
    return next((key for key, values in patterns.items() if any(v in text for v in values)), "other_medication")


def history_group(code: str, version: str):
    """Coarse prior-record indicators, not adjudicated disease phenotypes."""
    code = code.replace(".", "").upper()
    prefixes = {
        "9": {"diabetes": ("250",), "hypertension": ("401", "402", "403", "404", "405"),
              "kidney_disease": ("585", "586"), "heart_failure": ("428",),
              "coronary_disease": ("410", "411", "412", "413", "414"),
              "liver_disease": ("571", "572"), "copd": ("491", "492", "496"),
              "cancer": tuple(str(x) for x in range(140, 209))},
        "10": {"diabetes": ("E10", "E11", "E13"), "hypertension": ("I10", "I11", "I12", "I13", "I15"),
               "kidney_disease": ("N18", "N19"), "heart_failure": ("I50",),
               "coronary_disease": ("I20", "I21", "I22", "I25"),
               "liver_disease": ("K70", "K72", "K73", "K74", "K76"),
               "copd": ("J41", "J42", "J43", "J44"), "cancer": ("C",)},
    }
    return [key for key, values in prefixes.get(str(version), {}).items() if code.startswith(values)]
