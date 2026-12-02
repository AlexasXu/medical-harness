"""Streamlit display of local structured forecasting artifacts (no model calls)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from .spec import LABELS, TARGETS, UNITS
from .dataset import resolve_dataset_dir


MODEL_LABELS = {"train_mean": "训练均值", "last_value": "最近值保持",
                "ridge_x": "线性修正(X)", "gru_x": "时序GRU(X)", "gru_xa": "时序GRU(X+A)",
                "transformer_x": "共享Transformer＋4预测头(X)",
                "transformer_xa": "共享Transformer＋4预测头(X+A)"}
FEATURE_LABELS = {"base": "原始特征", "trend": "近期趋势增强", "treatment": "治疗增强", "combined": "趋势＋治疗增强"}
NEURAL_MODELS = {"gru_x", "gru_xa", "transformer_x", "transformer_xa"}


def render_architecture_study(root, directory):
    path = root/"simulation_data/mimic_forecast_transformer/architecture_report.json"
    if not path.exists():
        return
    result = json.loads(path.read_text())
    current = json.loads((directory/"evaluation_report.json").read_text())
    if result["data_sha256"] != current["data_sha256"]:
        return
    st.markdown("#### 共享Transformer＋独立预测头 vs GRU（仅验证集）")
    rows = []
    for group, values in result["groups"].items():
        rows.append({"组合": group, "主干": values["backbone"], "特征": FEATURE_LABELS[values["feature_variant"]],
                     "参数": values["parameters"], "种子数": values["runs"],
                     "平均验证标准化MAE": values["mean_validation_macro_mae"],
                     "种子间标准差": values["std_validation_macro_mae"],
                     "平均验证Huber": values["mean_validation_huber"],
                     **{f"{LABELS[t]} MAE": values["mean_target_mae"][t] for t in TARGETS}})
    st.dataframe(pd.DataFrame(rows).round(5), width="stretch", hide_index=True)
    st.caption(f"按平均验证Huber选择：{result['selected_by_validation']}。本轮同时改变主干与输出头，不能单独归因于Transformer或多头；不是独立临床确认。")
    with st.expander("Transformer减同特征GRU：配对差异与95%患者bootstrap区间"):
        pairs = [{"组合": group, "训练种子": p["training_seed"], "Transformer减GRU MAE": p["candidate_minus_reference"],
                  "95%下界": p["ci95"][0], "95%上界": p["ci95"][1]}
                 for group, values in result["groups"].items() for p in values.get("paired_comparisons", [])]
        st.dataframe(pd.DataFrame(pairs).round(5), width="stretch", hide_index=True)
        st.caption("负值有利于Transformer；区间仅表示该种子的患者抽样不确定性。")


def render_diagnostics(directory, root):
    render_architecture_study(root, directory)
    study_path = root/"simulation_data/mimic_forecast_v2/feature_report.json"
    if study_path.exists():
        study = json.loads(study_path.read_text())
        st.markdown("#### 同队列、多种子特征消融（仅验证集）")
        rows = []
        for variant, values in study["variants"].items():
            rows.append({"特征": FEATURE_LABELS[variant], "种子数": values["runs"],
                         "平均验证标准化MAE": values["mean_validation_macro_mae"],
                         "种子间标准差": values["std_validation_macro_mae"],
                         "平均验证Huber": values["mean_validation_huber"],
                         **{f"{LABELS[t]} MAE": values["mean_target_mae"][t] for t in TARGETS}})
        st.dataframe(pd.DataFrame(rows).round(5), width="stretch", hide_index=True)
        st.caption(f"预先固定规则按平均验证Huber选择：{FEATURE_LABELS[study['selected_by_validation']]}。不能据此声称独立测试集或临床效果提升。")
        with st.expander("逐种子的配对差异与95%患者bootstrap区间"):
            pairs = [{"特征": FEATURE_LABELS[variant], "训练种子": p["training_seed"],
                      "增强减基准MAE": p["candidate_minus_reference"],
                      "95%下界": p["ci95"][0], "95%上界": p["ci95"][1]}
                     for variant, values in study["variants"].items()
                     for p in values.get("paired_validation_comparisons", [])]
            st.dataframe(pd.DataFrame(pairs).round(5), width="stretch", hide_index=True)
            st.caption("负值有利于增强模型；区间跨0表示该次比较尚不明确。区间仅反映患者抽样不确定性，并非独立确认。")
    path = directory/"diagnostic_report.json"
    if not path.exists():
        st.info("当前版本尚无诊断报告。运行 scripts/diagnose_mimic_forecast.py --run-dir 对应目录。")
        return
    report = json.loads(path.read_text())
    st.markdown("#### 当前版本的误差分层")
    st.caption("只分析验证集。上升/下降阈值由训练集变化量预先确定，不是疾病异常或就医阈值。")
    target = st.selectbox("诊断指标", TARGETS, format_func=lambda t: LABELS[t], key="forecast_diagnostic_target")
    item = report["targets"][target]
    st.write(f"变化分层阈值：±{item['change_threshold']:.3f} {item['unit']}")
    groups = {"all": "全部", "no_history": "无历史测量", "sparse_history_1_2": "历史1～2次",
              "dense_history_3_plus": "历史≥3次", "up": "明显上升", "down": "明显下降", "stable": "基本稳定"}
    rows = []
    for group, models in item["slices"].items():
        for model, metrics in models.items():
            if model != "last_value" and model not in NEURAL_MODELS:
                continue
            rows.append({"分组": groups[group], "模型": MODEL_LABELS[model], "n": metrics["n"],
                         "MAE": metrics["mae"], "偏差(预测减真实)": metrics["bias"],
                         "方向准确率": metrics["direction_accuracy"],
                         "类别平衡方向准确率": metrics["balanced_direction_accuracy"],
                         "预测/真实变化幅度": metrics["change_amplitude_ratio"]})
    st.dataframe(pd.DataFrame(rows).round(4), width="stretch", hide_index=True)
    with st.expander("误差最大的验证病例（用于排查，不代表总体表现）"):
        st.dataframe(pd.DataFrame(report["worst_cases"].get(target, [])).round(4), width="stretch", hide_index=True)
        st.caption("复制sample_id，到“查看一个病例”选择验证集即可查看完整时间线。")


@st.cache_data(show_spinner=False)
def load_forecast_artifacts(directory: str, report_mtime: float, samples_mtime: float):
    del report_mtime, samples_mtime
    path = Path(directory)
    data_path = resolve_dataset_dir(path)
    def read(name, base=path):
        return json.loads((base/name).read_text(encoding="utf-8"))
    def jsonl(name, base=path):
        return [json.loads(line) for line in (base/name).read_text(encoding="utf-8").splitlines() if line.strip()]
    audit = read("audit_report.json") if (path/"audit_report.json").exists() else None
    cases = jsonl("sample_index.jsonl", data_path) if (data_path/"sample_index.jsonl").exists() else jsonl("samples.jsonl", data_path)
    return read("dataset_report.json", data_path), read("evaluation_report.json"), audit, jsonl("predictions.jsonl"), cases


@st.cache_data(show_spinner=False, max_entries=16)
def load_forecast_case(directory: str, sample_id: str, samples_mtime: float):
    del samples_mtime
    from .dataset import load_one_sample
    return load_one_sample(resolve_dataset_dir(Path(directory))/"samples.jsonl", sample_id=sample_id)


def render_forecast_demo(root: Path):
    st.subheader("MIMIC-IV v3.1 · 未来指标预测")
    configured = os.environ.get("MIMIC_FORECAST_DIR")
    if configured:
        directory = Path(configured)
    else:
        candidates = [root/"simulation_data/mimic_forecast_effective_10000",
                      root/"simulation_data/mimic_forecast_depths/layers_2",
                      root/"simulation_data/mimic_forecast_depths/layers_3",
                      root/"simulation_data/mimic_forecast_v1"]
        candidates += sorted((root/"simulation_data/mimic_forecast_v2").glob("*_seed_*"))
        candidates += sorted((root/"simulation_data/mimic_forecast_transformer").glob("*_seed_*"))
        completed = [p for p in candidates if (p/"evaluation_report.json").exists() and
                     (p/"audit_report.json").exists()]
        def run_label(path):
            if path.parent.name == "mimic_forecast_transformer":
                variant, seed = path.name.split("_seed_")
                return f"Transformer＋4预测头 · {FEATURE_LABELS[variant]} · 种子{seed}"
            if path.parent.name == "mimic_forecast_v2":
                variant, seed = path.name.split("_seed_")
                return f"V2 · {FEATURE_LABELS[variant]} · 种子{seed}"
            if path.parent.name == "mimic_forecast_depths":
                return f"10,000例有效病例 · {path.name.split('_')[-1]}层GRU"
            return "10,000例有效病例 · 1层GRU" if path.name.endswith("10000") else "初版1,000位候选患者"
        chosen = st.selectbox("实验版本", completed or [candidates[-1]], format_func=run_label)
        directory = chosen
    data_dir = resolve_dataset_dir(directory)
    report_path = directory/"evaluation_report.json"
    if not report_path.exists():
        st.info("尚无已完成实验。先运行本地MIMIC指标预测脚本。")
        st.code(".venv/bin/python scripts/run_mimic_forecast.py --patients 1000 --epochs 50", language="bash")
        return
    data, report, audit, predictions, samples = load_forecast_artifacts(
        str(directory), report_path.stat().st_mtime, (data_dir/"samples.jsonl").stat().st_mtime)
    st.write("用入院后前24小时已知的结构化历史，预测第42～54小时内最接近第48小时的真实检验值。")
    st.caption("预测的是未来窗口内实际观测值。治疗历史仅用于比较预测价值；此实验不估计治疗因果效应。")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("有真实Y的有效病例", sum(v["samples_with_any_y"] for v in data["coverage"].values()))
    c2.metric("历史指标事件", data["x_events"])
    c3.metric("已执行治疗事件", data["a_events"])
    c4.metric("测试有效病例", data["coverage"]["test"]["samples_with_any_y"])
    st.caption(f"保留候选患者共 {data['patients']:,} 位，包括未来窗口内没有测量的病例。")
    backbone = report.get("backbone", "gru")
    family = "Transformer" if backbone == "transformer" else "GRU"
    st.caption(f"当前模型：{report.get('num_layers', 1)}层{family}，隐藏维度{report.get('hidden_size', 48)}。")
    if backbone == "transformer":
        st.caption(f"共享主干内部{report['attention_heads']}个注意力头；输出端{report['independent_prediction_heads']}个独立预测头，分别预测血糖、肌酐、钾、钠。")
    st.caption(f"特征：{FEATURE_LABELS[report.get('feature_variant', 'base')]}；模型训练种子不改变患者切分。")
    if audit:
        if audit["passed"]:
            st.success("数据核验通过：患者无跨集合，输入时间和未来标签均可追溯。")
        else:
            st.error("数据核验未通过，请先检查实验报告。")
            st.json(audit)

    overview, diagnostic_tab, case_tab, definition_tab = st.tabs(["实验结果", "误差分析与增强实验", "查看一个病例", "任务与方法"])
    with overview:
        st.markdown("#### 真实标签覆盖率")
        coverage = []
        for split, values in data["coverage"].items():
            row = {"集合": split, "患者": values["patients"], "至少一项真实Y": values["samples_with_any_y"],
                   "有历史X": values["samples_with_x"], "有治疗A": values["samples_with_a"],
                   "有ICU体征": values["samples_with_icu_vitals"]}
            row.update({LABELS[t]: f"{values['labels'][t]}/{values['patients']}" for t in TARGETS})
            coverage.append(row)
        st.dataframe(coverage, width="stretch", hide_index=True)
        st.caption("缺少未来测量的目标不计入误差；没有任何真实Y的病例保留在覆盖率分母中。")
        if report.get("test_metrics_withheld"):
            st.info("本版本为开发实验：仅展示验证集误差，未计算新的测试集指标。")
        metric_split = st.selectbox("评估集合", list(report["evaluation"]),
                                    index=0 if report.get("test_metrics_withheld") else len(report["evaluation"])-1,
                                    key="forecast_metric_split")
        st.markdown(f"#### {'验证' if metric_split == 'validation' else '测试'}集模型对比")
        st.caption("MAE越低越好；四项单位不同，跨指标总体比较使用训练集标准差归一化后的平均MAE。")
        metrics = report["evaluation"][metric_split]
        table = []
        for name, values in metrics.items():
            row = {"模型": MODEL_LABELS[name], "平均标准化MAE": values["macro_normalized_mae"]}
            row.update({f"{LABELS[t]} MAE ({UNITS[t]})": values["targets"][t]["mae"] for t in TARGETS})
            table.append(row)
        st.dataframe(pd.DataFrame(table).round(4), width="stretch", hide_index=True)
        depth_path = root/"simulation_data/mimic_forecast_depths/depth_report.json"
        if depth_path.exists() and metric_split == "test" and backbone == "gru":
            depths = json.loads(depth_path.read_text(encoding="utf-8"))
            if depths["data_sha256"] == report["data_sha256"]:
                st.markdown("#### 相同数据下的GRU层数比较")
                depth_rows = []
                for run in depths["runs"]:
                    x, xa = run["models"]["gru_x"], run["models"]["gru_xa"]
                    depth_rows.append({"层数": run["num_layers"], "X 标准化MAE": x["test_macro_normalized_mae"],
                                       "X+A 标准化MAE": xa["test_macro_normalized_mae"],
                                       "X参数": x["parameters"], "X+A参数": xa["parameters"],
                                       "X最佳轮数": x["best_epoch"], "X+A最佳轮数": xa["best_epoch"]})
                st.dataframe(pd.DataFrame(depth_rows).round(4), width="stretch", hide_index=True)
                chosen = depths["selected_by_validation"]
                st.caption(f"仅按验证集损失选择层数：X为{chosen['gru_x']['num_layers']}层，X+A为{chosen['gru_xa']['num_layers']}层。隐藏维度、数据和其他训练设置一致。")
                with st.expander("各层数的训练/验证差距"):
                    rows = [{"层数": run["num_layers"], "模型": MODEL_LABELS[name],
                             "训练损失": value["training_loss_at_selected_epoch"],
                             "验证损失": value["validation_loss"], "验证减训练": value["validation_train_gap"]}
                            for run in depths["runs"] for name, value in run["models"].items()]
                    st.dataframe(pd.DataFrame(rows).round(5), width="stretch", hide_index=True)
        comparison_path = directory/"comparison_report.json"
        if comparison_path.exists():
            comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
            with st.expander("与基准实验在相同测试病例上比较"):
                st.caption(f"固定 {comparison['common_test_patients']} 位测试患者，其中 {comparison['common_effective_patients']} 位有真实Y；两次训练均未使用这些患者。")
                records = []
                for name, entry in comparison["models"].items():
                    for target, values in entry["targets"].items():
                        records.append({"模型": MODEL_LABELS[name], "指标": LABELS[target],
                                        "单位": UNITS[target], "n": values["n"],
                                        "基准MAE": values["old_mae"], "当前MAE": values["new_mae"]})
                st.dataframe(pd.DataFrame(records).round(4), width="stretch", hide_index=True)
                st.caption("相同病例比较控制了测试人群变化；请结合各指标和样本数，区分数据规模实验与模型层数实验。")
        x = metrics.get(backbone+"_x", {}).get("macro_normalized_mae")
        xa = metrics.get(backbone+"_xa", {}).get("macro_normalized_mae")
        if x and xa is not None:
            change = (x-xa)/x*100
            st.write(f"本次治疗历史消融：加入A后平均标准化MAE{'降低' if change >= 0 else '升高'} {abs(change):.2f}%。")
        groups = []
        for target in TARGETS:
            for name in ["last_value", backbone+"_x", backbone+"_xa"]:
                if name not in metrics:
                    continue
                row = metrics[name]["targets"][target]
                groups.append({"指标": LABELS[target], "模型": MODEL_LABELS[name],
                               "有历史测量 n": row["with_history"]["n"],
                               "有历史测量 MAE": row["with_history"]["mae"],
                               "无历史测量 n": row["no_history"]["n"],
                               "无历史测量 MAE": row["no_history"]["mae"],
                               "变化量 MAE": row["delta_mae"],
                               "预测平均变化幅度": row["mean_absolute_predicted_change"],
                               "真实平均变化幅度": row["mean_absolute_true_change"]})
        with st.expander("按是否有历史测量分组，以及是否只复制最近值"):
            st.dataframe(pd.DataFrame(groups).round(4), width="stretch", hide_index=True)
            st.caption("变化量误差与同组未来值误差在数学上相等；变化幅度用于检查模型是否几乎只复制最近值。")
        with st.expander("训练和验证曲线"):
            curves = []
            for name, run in report["training"].items():
                for row in run["history"]:
                    curves.append({"epoch": row["epoch"], "模型": MODEL_LABELS[name], "验证损失": row["validation_loss"]})
                st.write(f"{MODEL_LABELS[name]}：验证集选择第 {run['best_epoch']} 轮，参数量 {run['parameters']:,}")
            st.altair_chart(alt.Chart(pd.DataFrame(curves)).mark_line().encode(
                x="epoch:Q", y="验证损失:Q", color="模型:N"), use_container_width=True)

    with diagnostic_tab:
        render_diagnostics(directory, root)

    with case_tab:
        split = st.selectbox("病例集合", ["validation", "train"] if report.get("test_metrics_withheld")
                             else ["test", "validation", "train"], key="forecast_split")
        available = sorted([p for p in predictions if p["split"] == split],
                           key=lambda p: (-sum(t["y_mask"] for t in p["targets"]), p["sample_id"]))
        if not available:
            st.info("该集合没有病例")
            return
        sample_id = st.selectbox("住院病例", [p["sample_id"] for p in available], key="forecast_case")
        prediction = next(p for p in available if p["sample_id"] == sample_id)
        sample = load_forecast_case(str(directory), sample_id, (data_dir/"samples.jsonl").stat().st_mtime)
        st.write(f"患者 {sample['subject_id']} · 住院 {sample['hadm_id']} · {sample['static']['age_capped_90']:g}岁 · "
                 f"{'男' if sample['static']['male'] else '女'}")
        st.caption(f"入院：{sample['admittime']}｜预测截点：{sample['cutoff']}（MIMIC脱敏时间）")
        model = st.selectbox("查看模型", [m for m in [backbone+"_xa", backbone+"_x", "last_value", "ridge_x", "train_mean"]
                                              if m in prediction["targets"][0]["predictions"]],
                             format_func=lambda n: MODEL_LABELS[n], key="forecast_model")
        rows = []
        for target in prediction["targets"]:
            y = target["observed_y"]
            pred = target["predictions"][model]
            rows.append({"指标": LABELS[target["target"]], "单位": target["unit"],
                         "输入最近值": target["last_value"], "模型预测": pred, "真实未来Y": y,
                         "真实测量时点(h)": target["label_time_hours"],
                         "绝对误差": abs(pred-y) if y is not None else None,
                         "标签状态": "有真实测量" if target["y_mask"] else "未来窗口无测量，不计分",
                         "输入缺失回退": target["fallback"] or "无需回退"})
        st.dataframe(pd.DataFrame(rows).round(3), width="stretch", hide_index=True)
        if model in NEURAL_MODELS and st.button("重新加载模型预测该病例", key="forecast_reload"):
            with st.spinner("读取已训练模型并计算…"):
                # Keep PyTorch outside the FAISS-backed resident-agent process:
                # their macOS wheels can contain different OpenMP runtimes.
                process = subprocess.run(
                    [sys.executable, str(root/"scripts/predict_mimic_forecast.py"),
                     "--output-dir", str(directory), "--sample-id", sample_id, "--model", model],
                    capture_output=True, text=True, timeout=60)
                if process.returncode:
                    st.error(process.stderr or "模型重载失败")
                else:
                    st.json(json.loads(process.stdout))
        target = st.selectbox("查看指标时间线", TARGETS, format_func=lambda t: f"{LABELS[t]} ({UNITS[t]})")
        selected = next(row for row in prediction["targets"] if row["target"] == target)
        points = [{"入院后小时": e["time_since_admission_hours"], "数值": e["value"], "类型": "输入真实值",
                   "当时入库小时": e["available_since_admission_hours"]}
                  for e in sample["x_events"] if e["variable"] == target]
        if selected["y_mask"]:
            points.append({"入院后小时": selected["label_time_hours"], "数值": selected["observed_y"], "类型": "未来真实Y", "当时入库小时": None})
        points.append({"入院后小时": 48, "数值": selected["predictions"][model], "类型": "模型预测", "当时入库小时": None})
        chart = alt.Chart(pd.DataFrame(points)).mark_circle(size=95).encode(
            x=alt.X("入院后小时:Q", scale=alt.Scale(domain=[0, 54])),
            y=alt.Y("数值:Q", scale=alt.Scale(zero=False)), color="类型:N",
            tooltip=["类型:N", "入院后小时:Q", "数值:Q", "当时入库小时:Q"])
        rules = alt.Chart(pd.DataFrame({"入院后小时": [24, 48]})).mark_rule(strokeDash=[4, 4], color="gray").encode(x="入院后小时:Q")
        st.altair_chart(chart + rules, use_container_width=True)
        st.caption("虚线分别为24小时截点和48小时预测锚点；真实Y按最近测量规则选择。")
        with st.expander(f"历史指标事件 X（{len(sample['x_events'])}条）"):
            frame = pd.DataFrame(sample["x_events"])
            if "source_id" in frame:
                frame["source_id"] = frame["source_id"].astype(str)
            st.dataframe(frame, width="stretch", hide_index=True)
        with st.expander(f"实际治疗历史 A（{len(sample['a_events'])}条）"):
            if sample["a_events"]:
                st.dataframe(pd.DataFrame(sample["a_events"]), width="stretch", hide_index=True)
            else:
                st.write("截点前没有可用的实际给药/已完成操作记录。")
        if report.get("feature_variant") in {"treatment", "combined"}:
            from .treatment import attach_context
            manifest = json.loads((directory/"training_manifest.json").read_text())
            attach_context([sample], Path(manifest["context_dir"]))
            context = sample["treatment_context"]
            with st.expander("治疗增强：实际剂量、途径与已完成补液"):
                details = [{"name": e["name"], "source_id": str(e["source_id"]),
                            **context["emar_details"].get(str(e["source_id"]), {})}
                           for e in sample["a_events"] if e["source_table"] == "hosp/emar.csv"]
                st.dataframe(pd.DataFrame(details), width="stretch", hide_index=True)
                st.dataframe(pd.DataFrame(context["fluids"]), width="stretch", hide_index=True)
                st.caption("剂量只取实际给药子项，不取医嘱应给剂量；明细无独立入库时间，沿用父级eMAR可用时间，仍有回顾性修订时序局限。补液仅覆盖部分已完成ICU记录，不是完整出入量。")
        with st.expander("未来真实标签与原始表溯源"):
            st.json({"Y": sample["y"], "M": sample["y_mask"], "label_events": sample["label_events"]})

    with definition_tab:
        st.markdown(f"""- 输入窗：入院0～24小时；同时检查采集与入库时间。
- 标签窗：入院42～54小时；取最接近48小时的一次，等距取较早一次。
- 模型：24步、{report.get('num_layers', 1)}层{family}，直接编码数值、变量、mask、次数与时间间隔；A独立编码。
- 输出：最近值加模型修正量；历史未测项目用训练集目标均值回退。
- 训练：患者分组、训练集归一化、masked Huber损失；验证集选epoch。
- 对照：训练均值、最近值、线性修正与独立保存的神经模型实验。""")
        if backbone == "transformer":
            st.code("24小时X/A → 线性投影＋小时位置编码 → 共享Transformer Encoder\n"
                    "                                      ├─ 血糖预测头\n"
                    "       静态信息＋最近值＋缺失标记 ──────┼─ 肌酐预测头\n"
                    "                                      ├─ 钾预测头\n"
                    "                                      └─ 钠预测头", language="text")
            st.caption("历史窗口内双向注意力不读取24小时后的事件；四个预测头参数独立，共享同一主干。预测头输出各自的最近值修正量，目标缺失时不计该项损失。")
        if report.get("feature_variant") in {"treatment", "combined"}:
            st.caption("治疗增强：原类别计数＋给药间隔/缺失标记/途径＋训练集确定的药物-单位剂量特征＋已完成ICU补液；不解释为治疗因果效果。")
        else:
            st.caption("本版eMAR只编码已给药记录的类别计数，不包含剂量；ICU操作仅包含截点前完成并入库的事件。")
        if report.get("feature_variant") in {"trend", "combined"}:
            st.caption("趋势增强：每小时时点仅用当时已可得、采集于最近6小时的测量，计算斜率、范围、波动和可计算标记。")
        st.json({"task": report["task"], "split_patients": report["split_patients"], "source": data["data_source"]})
        st.write(f"产物目录：{directory}")
