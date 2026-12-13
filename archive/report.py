"""Generate the compact Chinese comparison from the CSV tables with the stdlib."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "results"
DATASETS = ("MQPS", "Humas", "MicroSS")
BASELINES = {
    "persistence": "Last Value", "yesterday": "Seasonal Naive", "ridge": "Ridge",
    "lstm": "LSTM", "dlinear": "DLinear", "nlinear": "NLinear",
    "patchtst_small": "PatchTST（小型）", "cyclenet": "CycleNet（线性）",
    "kae_informer_small": "KAE-Informer（适配版）",
}
FULL = "multi_reliable_feedback"
ABLATIONS = {
    "context_both": "旧版 40 分钟匹配与幅度校准",
    "local_120": "只看最近两小时",
    "context_120": "同输入，无显式匹配",
    "single_match": "40 分钟单尺度匹配",
    "multi_match": "三尺度匹配",
    "multi_fixed": "三尺度＋固定融合",
    "multi_reliable": "三尺度＋相似性与分歧门控",
    "context_fixed_feedback": "无显式匹配＋固定先验＋反馈",
    "single_fixed_feedback": "单尺度＋固定先验＋反馈",
    "single_reliable_feedback": "单尺度＋门控＋反馈",
    "multi_fixed_feedback": "三尺度＋固定先验＋反馈",
    FULL: "三尺度＋门控＋反馈",
}


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    summary = {(r["dataset"], r["model"], r["group"]): r for r in read("summary")}
    rows = read("metrics")
    partitions = read("partitions")
    folds = {(d, m): {(r["series"], r["fold"]): float(r["z_mae"]) for r in rows
                      if r["dataset"] == d and r["model"] == m and r["group"] == "all"}
             for d in DATASETS for m in BASELINES | ABLATIONS}
    lines = ["# 负载预测对照与消融", "",
             f"共 {len(partitions)} 个时间划分，{sum(int(p['test_n']) for p in partitions):,} 个滚动测试窗口。"
             "每 5 分钟预测未来 12 步。各划分等权，误差越小越好。", "",
             "带反馈的方法每步读取已到期的历史预测误差，其余模型在测试段固定参数。"
             "各方法都可读到预测起点的真实负载。神经网络仅跑一个随机种子，结果属于预实验。", ""]

    def value(d, m, k="z_mae", g="all"):
        return float(summary[d, m, g][k])

    for d in DATASETS:
        unit = "请求数/5 分钟" if d == "MicroSS" else "QPS"
        lines += [f"## {d}", "", f"绝对误差单位为 {unit}。zMAE 和 zRMSE 用各划分训练段的标准差折算。",
                  "", "|方法|zMAE|zRMSE|MAE|RMSE|MAPE %|WAPE %|",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for m, title in (BASELINES | ABLATIONS).items():
            vals = [value(d, m, k) for k in ("z_mae", "z_rmse", "mae", "rmse", "mape_pct", "wape_pct")]
            lines.append(f"|{title}|{vals[0]:.6f}|{vals[1]:.6f}|{vals[2]:,.2f}|{vals[3]:,.2f}|{vals[4]:.3f}|{vals[5]:.3f}|")
        lines += ["", "### 各模块对 zMAE 的影响", "",
                  "正数表示误差下降，负数表示误差上升。胜出次数按划分统计。", "",
                  "|对照|相对改善|胜出次数|", "|---|---:|---:|"]
        comparisons = [
            ("多尺度相对单尺度，均无融合", "multi_match", "single_match"),
            ("门控相对固定融合，均无反馈", "multi_reliable", "multi_fixed"),
            ("增加到期误差反馈", FULL, "multi_reliable"),
            ("已用反馈时，增加门控", FULL, "multi_fixed_feedback"),
            ("已用反馈时，多尺度相对单尺度", FULL, "single_reliable_feedback"),
            ("固定先验与反馈相同，增加多尺度匹配", "multi_fixed_feedback", "context_fixed_feedback"),
            ("完整方案相对旧版", FULL, "context_both"),
        ]
        for label, m, b in comparisons:
            a, ref = folds[d, m], folds[d, b]
            assert a.keys() == ref.keys()
            wins = sum(a[k] < ref[k] for k in a)
            lines.append(f"|{label}|{100*(1-value(d,m)/value(d,b)):+.3f}%|{wins}/{len(a)}|")
        lines += ["", "### 各预测时长及场景的 zMAE", "",
                  "|方法|15 分钟|30 分钟|60 分钟|高负载|高波动|高偏移|",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        groups = ("lead_15min", "lead_30min", "lead_60min", "high_load", "high_volatility", "higher_shift")
        for m, title in (BASELINES | ABLATIONS).items():
            values = "|".join(f"{value(d,m,g=g):.6f}" for g in groups)
            lines.append(f"|{title}|{values}|")
        lines.append("")
    (ROOT / "comparison.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
