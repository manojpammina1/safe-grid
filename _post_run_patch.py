"""Run this AFTER you execute the notebook end-to-end. It reads the generated
CSVs and replaces every `<pending re-run>`, `<run>`, `[eps_X]`, `[R2_X]`
placeholder in v4_dpsgd.docx with concrete numbers. Saves as v5_final.docx.

Inputs (all written by the notebook):
  model_comparison.csv          (Step 9, cell 48)
  fl_per_client_metrics.csv     (cell 46)
  fl_comms_cost.csv             (cell 46)
  ablation_results.csv          (cell 50)
  multiseed_results.csv         (cell 51)
  dp_sgd_results.csv            (cell 52)
  shap_feature_ranking.csv      (cell 47)
"""
from docx import Document
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(r".")
SRC = ROOT / "manuscript_v4.docx"
OUT = ROOT / "manuscript_v5_final.docx"

def safe_read(p):
    p = ROOT / p
    if not p.exists():
        print(f"  [warn] missing: {p}")
        return None
    return pd.read_csv(p)

cmp_df   = safe_read("model_comparison.csv")
fl_cli   = safe_read("fl_per_client_metrics.csv")
fl_com   = safe_read("fl_comms_cost.csv")
abl_df   = safe_read("ablation_results.csv")
mseed_df = safe_read("multiseed_results.csv")
dp_df    = safe_read("dp_sgd_results.csv")
shap_df  = safe_read("shap_feature_ranking.csv")

doc = Document(SRC)

def fmt(x, d=4):
    try: return f"{float(x):.{d}f}"
    except Exception: return str(x)

# ---- Table 4: model comparison ----
if cmp_df is not None:
    t4 = doc.tables[4]
    # Header rows 0,1; data rows 2..7
    by_name = {r["Model"]: r for _, r in cmp_df.iterrows()}
    name_map = {
        "CNN-Attention-GRU + PSO (Proposed)": "Proposed (CNN-GRU-Attn + PSO)",
        "Ensemble (RF + GB + GRU, weighted)": "Ensemble (RF+GB+GRU)",
        "LSTM (target-scaled)": "LSTM",
        "BiLSTM (target-scaled)": "BiLSTM",
        "GRU (target-scaled)": "GRU",
        "ARIMA (full training series)": "ARIMA",
    }
    for r_idx in range(2, len(t4.rows)):
        cells = t4.rows[r_idx].cells
        label = cells[0].text.strip()
        key = name_map.get(label)
        if key and key in by_name:
            row = by_name[key]
            cells[1].text = fmt(row["R2"], 4)
            cells[2].text = fmt(row["MAE"], 2)
            cells[3].text = fmt(row["RMSE"], 2)

# ---- Find appended tables by header keyword ----
def find_table_after(keyword):
    for ti, t in enumerate(doc.tables):
        if any(keyword.lower() in c.text.lower() for c in t.rows[0].cells):
            return t
    return None

# Table 6: Ablation
if abl_df is not None:
    t6 = find_table_after("Variant")
    if t6 is not None and "variant" in abl_df.columns:
        for i, row in enumerate(abl_df.itertuples(index=False), start=1):
            if i < len(t6.rows):
                cells = t6.rows[i].cells
                cells[1].text = fmt(row.R2, 4)
                cells[2].text = fmt(row.MAE, 2)
                cells[3].text = fmt(row.RMSE, 2)
                cells[4].text = f"{int(row.params):,}"
                cells[5].text = fmt(row.train_time_s, 1)

# Table 7: Comms cost  (keyword "Bytes/round" is unique to this table;
# "Configuration" would also match Table 3 System Configuration)
if fl_com is not None:
    t7 = find_table_after("Bytes/round")
    if t7 is not None:
        n_rounds = len(fl_com)
        dense_mean = fl_com["bytes_dense"].mean()
        sparse_mean = fl_com["bytes_sparse"].mean()
        dense_total = fl_com["bytes_dense"].sum()
        sparse_total = fl_com["bytes_sparse"].sum()
        saved_pct = 100 * (1 - sparse_total / dense_total) if dense_total else 0
        rows_to_fill = [
            ("Dense FedAvg (no pruning)", dense_mean, dense_total, "—"),
            ("FedAvg + Pruning (ratio 0.10, client-side)", sparse_mean, sparse_total, f"{saved_pct:.1f}%"),
        ]
        for i, (cfg, a, b, c) in enumerate(rows_to_fill, start=1):
            if i < len(t7.rows):
                cells = t7.rows[i].cells
                cells[0].text = cfg
                cells[1].text = f"{a/1024:.1f} KB" if isinstance(a, (int, float)) else str(a)
                cells[2].text = f"{b/1024:.1f} KB" if isinstance(b, (int, float)) else str(b)
                cells[3].text = c

# Table 8: Per-client FL  (keyword "n_test" is unique to this table)
if fl_cli is not None:
    t8 = find_table_after("n_test")
    if t8 is not None:
        for _, row in fl_cli.iterrows():
            for ri in range(1, len(t8.rows)):
                cells = t8.rows[ri].cells
                if cells[0].text.strip().lower() == str(row["client"]).strip().lower():
                    cells[1].text = str(int(row["n_test"]))
                    cells[2].text = fmt(row["R2"], 4)
                    cells[3].text = fmt(row["MAE"], 2)
                    cells[4].text = fmt(row["RMSE"], 2)
                    break

# Table 10: DP-SGD
if dp_df is not None:
    vic = dp_df[dp_df["client"].str.lower() == "victoria"].sort_values("sigma")
    t10 = find_table_after("sigma")
    if t10 is not None:
        for i, row in enumerate(vic.itertuples(index=False), start=1):
            if i < len(t10.rows):
                cells = t10.rows[i].cells
                cells[1].text = fmt(row.epsilon, 2)
                cells[2].text = fmt(row.R2, 4)
                cells[3].text = fmt(row.MAE, 2)
                cells[4].text = fmt(row.RMSE, 2)

# Replace [eps_1.0], [R2_1.0], [eps_2.0] in §5.4 prose
if dp_df is not None:
    vic = dp_df[dp_df["client"].str.lower() == "victoria"]
    def vget(sigma, col):
        sub = vic[np.isclose(vic["sigma"], sigma)]
        return float(sub.iloc[0][col]) if len(sub) else None
    sub_map = {
        "[eps_1.0]": vget(1.0, "epsilon"),
        "[R2_1.0]": vget(1.0, "R2"),
        "[eps_2.0]": vget(2.0, "epsilon"),
    }
    for para in doc.paragraphs:
        if any(k in para.text for k in sub_map):
            txt = para.text
            for k, v in sub_map.items():
                if v is not None:
                    txt = txt.replace(k, f"{v:.3f}" if "R2" in k else f"{v:.2f}")
            for r in list(para.runs): r.text = ""
            if para.runs:
                para.runs[0].text = txt
            else:
                para.add_run(txt)

# Replace [X]% and [Y] in §5.3 if comms numbers available
if fl_com is not None:
    dense_total = fl_com["bytes_dense"].sum()
    sparse_total = fl_com["bytes_sparse"].sum()
    saved_pct = 100 * (1 - sparse_total / dense_total) if dense_total else 0
    for para in doc.paragraphs:
        if "[X]%" in para.text or "[Y]" in para.text:
            txt = para.text.replace("[X]%", f"{saved_pct:.1f}%").replace("[Y]", "0.05")
            for r in list(para.runs): r.text = ""
            if para.runs:
                para.runs[0].text = txt
            else:
                para.add_run(txt)

# Replace top-3 SHAP features placeholder in §5.2 prose
if shap_df is not None:
    top3 = shap_df["feature"].head(3).tolist()
    for para in doc.paragraphs:
        if "[NOTE: this paragraph will be updated" in para.text:
            new_text = (
                f"Figure 3 shows the SHAP bee-swarm plot for the Random Forest "
                f"model after aggregation across the 48-step lookback. The "
                f"top-three features driving predictions are {top3[0]}, "
                f"{top3[1]}, and {top3[2]}. Exact rankings are in "
                f"shap_feature_ranking.csv.")
            for r in list(para.runs): r.text = ""
            if para.runs:
                para.runs[0].text = new_text
            else:
                para.add_run(new_text)

doc.save(OUT)
print(f"Saved: {OUT}")
print("Run this script AFTER the notebook completes end-to-end.")
