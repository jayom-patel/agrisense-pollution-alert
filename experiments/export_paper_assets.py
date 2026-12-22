"""Module H4: Publication-Grade 300-DPI Figures & Auto-Formatted LaTeX Tables."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image, ImageDraw

from src.config import ROOT_DIR

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover - Pillow 300-DPI fallback if matplotlib not yet installed
    plt = None  # type: ignore[assignment]


OUTPUTS_DIR = ROOT_DIR / "experiments" / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
TABLES_DIR = OUTPUTS_DIR / "tables"


def _save_pil_fallback_300dpi(out_path: Path, title: str, lines: List[str]) -> None:
    img = Image.new("RGB", (1800, 1100), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 40, 1760, 140], fill=(27, 122, 67))
    draw.text((70, 75), title, fill=(255, 255, 255))
    y = 190
    for ln in lines:
        draw.text((70, y), ln, fill=(20, 38, 28))
        y += 55
    img.save(out_path, format="PNG", dpi=(300, 300))


def export_ablation_figure(ablation_rows: List[Dict[str, Any]], out_dir: Path = FIGURES_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "fig1_ablation_comparison.png"

    models = [r["model"] for r in ablation_rows]
    f1_scores = [float(r["f1_score"]) for r in ablation_rows]
    far_scores = [float(r["false_alarm_rate"]) for r in ablation_rows]

    if plt is not None:
        x = np.arange(len(models))
        width = 0.36
        fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=300)
        ax.bar(x - width / 2, f1_scores, width, label="F1 Score (higher better)", color="#1B7A43")
        ax.bar(x + width / 2, far_scores, width, label="False Alarm Rate (lower better)", color="#D95F02")
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=15, ha="right", fontsize=8.5)
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("Score")
        ax.set_title("AgriGuard-VS Ablation Study: Detection F1 vs. False Alarm Rate")
        ax.legend(frameon=False)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        fig.tight_layout()
        fig.savefig(out_path, dpi=300)
        plt.close(fig)
    else:  # pragma: no cover
        lines = [f"{m}: F1={f:.3f}, FAR={far:.3f}" for m, f, far in zip(models, f1_scores, far_scores)]
        _save_pil_fallback_300dpi(out_path, "AgriGuard-VS Ablation Study (300 DPI)", lines)
    return out_path


def export_did_figure(did_result: Dict[str, Any], out_dir: Path = FIGURES_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "fig2_spatial_did_parallel_trends.png"

    if plt is not None:
        fig, ax = plt.subplots(figsize=(6.8, 4.4), dpi=300)
        periods = ["Pre-Plume", "Post-Plume"]
        ax.plot(periods, [did_result["control_pre_mean"], did_result["control_post_mean"]], marker="o", linewidth=2.4, label="Upwind Control Parcels", color="#1B7A43")
        ax.plot(periods, [did_result["treated_pre_mean"], did_result["treated_post_mean"]], marker="s", linewidth=2.4, label="Downwind Exposed Parcels", color="#B71C1C")
        ax.set_ylabel("Mean Sentinel-2 NDRE")
        ax.set_title(f"Spatial DiD Quasi-Experiment (DiD = {did_result['did_estimate']:+.4f}, p = {did_result['p_value']:.4g})")
        ax.legend(frameon=False)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        fig.tight_layout()
        fig.savefig(out_path, dpi=300)
        plt.close(fig)
    else:  # pragma: no cover
        lines = [
            f"Upwind Control: {did_result['control_pre_mean']} -> {did_result['control_post_mean']}",
            f"Downwind Treated: {did_result['treated_pre_mean']} -> {did_result['treated_post_mean']}",
            f"DiD={did_result['did_estimate']:+.4f}, p={did_result['p_value']:.4g}",
        ]
        _save_pil_fallback_300dpi(out_path, "Spatial DiD Quasi-Experiment (300 DPI)", lines)
    return out_path


def export_latex_tables(
    ablation_rows: List[Dict[str, Any]],
    qa_rows: List[Dict[str, Any]],
    did_result: Dict[str, Any],
    out_dir: Path = TABLES_DIR,
) -> Dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)

    # Table 1: Ablation Study
    t1_lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Ablation Study Comparing Baseline Proxies vs. Full AgriGuard-VS}",
        "\\begin{tabular}{lcccc}",
        "\\hline",
        "Model Variant & Precision & Recall & F1-Score & False Alarm Rate \\\\",
        "\\hline",
    ]
    for r in ablation_rows:
        t1_lines.append(
            f"{r['model']} & {r['precision']:.3f} & {r['recall']:.3f} & {r['f1_score']:.3f} & {r['false_alarm_rate']:.3f} \\\\"
        )
    t1_lines.extend(["\\hline", "\\end{tabular}", "\\end{table}"])
    t1_path = out_dir / "table1_ablation_study.tex"
    t1_path.write_text("\n".join(t1_lines), encoding="utf-8")

    # Table 2: QA Calibration
    t2_lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{QA-Filtered Sentinel-5P to OpenAQ Calibration Comparison}",
        "\\begin{tabular}{lcccc}",
        "\\hline",
        "Model & $R^2$ & Pearson $r$ & RMSE ($\\mu$g/m$^3$) & MAE ($\\mu$g/m$^3$) \\\\",
        "\\hline",
    ]
    for r in qa_rows:
        t2_lines.append(
            f"{r['model_name']} & {r['r2']:.3f} & {r['pearson_r']:.3f} & {r['rmse_ug_m3']:.2f} & {r['mae_ug_m3']:.2f} \\\\"
        )
    t2_lines.extend(["\\hline", "\\end{tabular}", "\\end{table}"])
    t2_path = out_dir / "table2_qa_calibration.tex"
    t2_path.write_text("\n".join(t2_lines), encoding="utf-8")

    # Table 3: Spatial DiD
    t3_lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Upwind vs. Downwind Spatial Difference-in-Differences (NDRE)}",
        "\\begin{tabular}{cccc}",
        "\\hline",
        "DiD Estimate & Std. Error & $t$-statistic & $p$-value \\\\",
        "\\hline",
        f"{did_result['did_estimate']:+.4f} & {did_result['std_error']:.4f} & {did_result['t_stat']:.3f} & {did_result['p_value']:.4g} \\\\",
        "\\hline",
        "\\end{tabular}",
        "\\end{table}",
    ]
    t3_path = out_dir / "table3_spatial_did.tex"
    t3_path.write_text("\n".join(t3_lines), encoding="utf-8")

    return {"ablation": t1_path, "qa_calibration": t2_path, "spatial_did": t3_path}
