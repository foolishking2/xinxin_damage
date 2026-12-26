"""选取一组战例，查看参考值、公式与模拟的差异。例：python -m tests.simulate 毒丧尸"""
import argparse
import math
import random

from damage import MagicTowerSimulator
from tests.cases import battles


def percentage(value):
    if 0 < value < 1e-6:
        return f"{100 * value:.6g}%"
    return f"{value:.4%}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("keyword", nargs="?", default="绿色史莱姆", help="按名称筛选，默认绿色史莱姆")
    parser.add_argument("--trials", type=int, default=20000, help="每项模拟场数，默认 20000")
    parser.add_argument("--seed", type=int, default=42, help="每个样例的随机种子，默认 42")
    parser.add_argument("--list", action="store_true", help="列出全部战例名称")
    args = parser.parse_args()
    if args.list:
        for name, _, _ in battles():
            print(name)
        return
    if args.trials < 2:
        parser.error("每项模拟至少需要两场")
    selected = [case for case in battles() if args.keyword in case[0]]
    if not selected:
        parser.error("没有匹配的战例，请用 --list 查看名称")

    for name, params, (loss, risk) in selected:
        print(f"\n{name}  ·  每项 {args.trials} 场  ·  种子 {args.seed}")
        # 每组单独设种子，筛选单组或批量运行时均可复现。
        random.seed(args.seed)
        sim = MagicTowerSimulator(**params)
        value = sim.calculate_formula_expectation()
        prob = sim.calculate_abnormal_probability()
        stats = sim.monte_carlo_simulation(args.trials)
        freq = sim.monte_carlo_simulation_abnormal(args.trials)
        if math.isnan(loss) and math.isnan(value) and math.isnan(stats["mean"]):
            print("参考值、公式和模拟均判定无法击败。")
            continue
        print(f"期望损血    参考 {loss:.6f}    公式 {value:.6f}    模拟 {stats['mean']:.6f}")
        print(f"异常概率    参考 {percentage(risk)}    公式 {percentage(prob)}"
              f"    模拟 {percentage(freq['abnormal_rate'])}")


if __name__ == "__main__":
    main()
