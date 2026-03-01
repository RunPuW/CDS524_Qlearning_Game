# -*- coding: utf-8 -*-
"""
科研绘图脚本：绘制强化学习模型评估结果对比图

适用输入：
    由 evaluate.py compare 模式生成的 JSON 文件，例如：
    results/dqn_compare_final_5seeds.json
    results/dqn_compare_final_5seeds.json

可输出图：
    1. overall_mean_score_line.png/pdf
    2. per_seed_mean_score_lines.png/pdf
    3. multi_metric_line.png/pdf

使用示例：
    python plot_results.py --input results/dqn_compare_final_5seeds.json --output-dir figures

说明：
    - 当前 JSON 是“最终评估结果”，适合画模型对比图，不是训练过程图
    - 如果想画训练过程折线图，请改读 *_train_history.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Any

import matplotlib.pyplot as plt
import numpy as np


# -----------------------------
# 颜色与标签映射
# -----------------------------
MODEL_COLORS: Dict[str, str] = {
    "vanilla_dqn": "#1f77b4",       # 蓝
    "double_dqn": "#ff7f0e",        # 橙
    "dueling_dqn": "#2ca02c",       # 绿
    "full_dqn": "#d62728",          # 红
    "full_dqn_shaped": "#9467bd",   # 紫
    "tabular": "#8c564b",           # 棕
}

MODEL_LABELS: Dict[str, str] = {
    "vanilla_dqn": "Vanilla DQN",
    "double_dqn": "Double DQN",
    "dueling_dqn": "Dueling DQN",
    "full_dqn": "Full DQN",
    "full_dqn_shaped": "Full DQN + Shaped Reward",
    "tabular": "Tabular Q-learning",
}


# -----------------------------
# 全局绘图风格
# -----------------------------
def set_plot_style() -> None:
    plt.rcParams["figure.dpi"] = 160
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["font.size"] = 12
    plt.rcParams["axes.labelsize"] = 13
    plt.rcParams["axes.titlesize"] = 14
    plt.rcParams["legend.fontsize"] = 11
    plt.rcParams["xtick.labelsize"] = 11
    plt.rcParams["ytick.labelsize"] = 11
    plt.rcParams["lines.linewidth"] = 2.2
    plt.rcParams["lines.markersize"] = 7
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.3
    plt.rcParams["grid.linestyle"] = "--"
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False


# -----------------------------
# 读取 JSON
# -----------------------------
def load_results(json_path: str | Path) -> Dict[str, Any]:
    json_path = Path(json_path)
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


# -----------------------------
# 排序：按 mean score 从高到低
# -----------------------------
def sort_models_by_mean(details: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return sorted(
        details,
        key=lambda x: x["overall"]["mean_score"],
        reverse=True,
    )


# -----------------------------
# 图1：总体 mean score 折线图
# -----------------------------
def plot_overall_mean_score(details: List[Dict[str, Any]], output_dir: Path) -> None:
    details = sort_models_by_mean(details)

    model_names = [d["run_name"] for d in details]
    x = np.arange(len(model_names))
    y = [d["overall"]["mean_score"] for d in details]
    yerr = [d["overall"]["seed_mean_score_std"] for d in details]

    fig, ax = plt.subplots(figsize=(10, 6))

    for i, d in enumerate(details):
        run_name = d["run_name"]
        label = MODEL_LABELS.get(run_name, run_name)
        color = MODEL_COLORS.get(run_name, None)

        ax.errorbar(
            x[i],
            y[i],
            yerr=yerr[i],
            fmt="o-",
            color=color,
            capsize=5,
            label=label,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS.get(n, n) for n in model_names], rotation=20, ha="right")
    ax.set_ylabel("Mean Score")
    ax.set_xlabel("Model")
    ax.set_title("Overall Mean Score Comparison Across Models")
    ax.legend(frameon=False)

    plt.tight_layout()
    fig.savefig(output_dir / "overall_mean_score_line.png", bbox_inches="tight")
    fig.savefig(output_dir / "overall_mean_score_line.pdf", bbox_inches="tight")
    plt.close(fig)


# -----------------------------
# 图2：每个 seed 下各模型 mean score 折线图
# 横轴是 seed，纵轴是 mean score
# 每条线代表一个模型
# -----------------------------
def plot_per_seed_mean_score(details: List[Dict[str, Any]], output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))

    for d in details:
        run_name = d["run_name"]
        label = MODEL_LABELS.get(run_name, run_name)
        color = MODEL_COLORS.get(run_name, None)

        per_seed = sorted(d["per_seed"], key=lambda x: x["seed"])
        seeds = [item["seed"] for item in per_seed]
        mean_scores = [item["mean_score"] for item in per_seed]

        ax.plot(
            seeds,
            mean_scores,
            marker="o",
            label=label,
            color=color,
        )

    ax.set_xlabel("Random Seed")
    ax.set_ylabel("Mean Score")
    ax.set_title("Mean Score Across Different Random Seeds")
    ax.set_xticks(sorted(details[0]["seeds"]))
    ax.legend(frameon=False)
    plt.tight_layout()

    fig.savefig(output_dir / "per_seed_mean_score_lines.png", bbox_inches="tight")
    fig.savefig(output_dir / "per_seed_mean_score_lines.pdf", bbox_inches="tight")
    plt.close(fig)


# -----------------------------
# 图3：多指标折线图
# 横轴是模型，纵轴统一归一化到 [0,1]，方便比较不同量纲
# 指标：
#   - mean_score
#   - median_score
#   - success_rate_500
# -----------------------------
def normalize(values: List[float]) -> List[float]:
    arr = np.array(values, dtype=float)
    vmin, vmax = arr.min(), arr.max()
    if np.isclose(vmax, vmin):
        return [1.0 for _ in arr]
    return ((arr - vmin) / (vmax - vmin)).tolist()


def plot_multi_metric(details: List[Dict[str, Any]], output_dir: Path) -> None:
    details = sort_models_by_mean(details)

    model_names = [d["run_name"] for d in details]
    x = np.arange(len(model_names))

    mean_scores = [d["overall"]["mean_score"] for d in details]
    median_scores = [d["overall"]["median_score"] for d in details]
    success_500 = [d["overall"]["success_rate_500"] for d in details]

    mean_scores_n = normalize(mean_scores)
    median_scores_n = normalize(median_scores)
    success_500_n = normalize(success_500)

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(x, mean_scores_n, marker="o", label="Normalized Mean Score")
    ax.plot(x, median_scores_n, marker="s", label="Normalized Median Score")
    ax.plot(x, success_500_n, marker="^", label="Normalized Success Rate > 500")

    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS.get(n, n) for n in model_names], rotation=20, ha="right")
    ax.set_xlabel("Model")
    ax.set_ylabel("Normalized Value")
    ax.set_title("Multi-Metric Comparison Across Models")
    ax.legend(frameon=False)

    plt.tight_layout()
    fig.savefig(output_dir / "multi_metric_line.png", bbox_inches="tight")
    fig.savefig(output_dir / "multi_metric_line.pdf", bbox_inches="tight")
    plt.close(fig)


# -----------------------------
# 额外：导出一个简单文本摘要，便于写报告
# -----------------------------
def save_summary_text(details: List[Dict[str, Any]], output_dir: Path) -> None:
    details = sort_models_by_mean(details)
    lines = []
    lines.append("Model Comparison Summary\n")
    lines.append("=" * 60 + "\n")
    for d in details:
        o = d["overall"]
        run_name = d["run_name"]
        label = MODEL_LABELS.get(run_name, run_name)
        lines.append(
            f"{label:28s} | "
            f"mean={o['mean_score']:.1f}, "
            f"std={o['std_score']:.1f}, "
            f"median={o['median_score']:.1f}, "
            f"max={o['max_score']:.0f}, "
            f">500={o['success_rate_500']:.1f}%, "
            f"seed_std={o['seed_mean_score_std']:.1f}\n"
        )

    with open(output_dir / "summary.txt", "w", encoding="utf-8") as f:
        f.writelines(lines)


# -----------------------------
# 主函数
# -----------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Plot RL experiment comparison figures")
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to comparison JSON, e.g. results/dqn_compare_final_5seeds.json",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="figures",
        help="Directory to save figures",
    )
    args = parser.parse_args()

    set_plot_style()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data = load_results(args.input)
    details = data["details"]

    plot_overall_mean_score(details, output_dir)
    plot_per_seed_mean_score(details, output_dir)
    plot_multi_metric(details, output_dir)
    save_summary_text(details, output_dir)

    print(f"Done. Figures saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()