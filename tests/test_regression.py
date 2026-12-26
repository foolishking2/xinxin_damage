"""复杂战斗与固定参考值对照。测试运行时不读取 notebook，也不用模拟结果更新参考值。"""
import math
import unittest

from damage import MagicTowerSimulator
from tests.cases import battles


class Regression(unittest.TestCase):
    def test_reference_values(self):
        """逐行比较期望损血和异常概率。NaN 只与 NaN 相符。"""
        seen = set()
        for name, params, expected in battles():
            self.assertNotIn(name, seen)
            seen.add(name)
            with self.subTest(case=name):
                sim = MagicTowerSimulator(**params)
                actual = sim.calculate_formula_expectation(), sim.calculate_abnormal_probability()
                for metric, value, target in zip(("期望损血", "异常概率"), actual, expected):
                    with self.subTest(metric=metric):
                        if math.isnan(target):
                            self.assertTrue(math.isnan(value), f"预期 NaN，实际 {value}")
                        else:
                            if metric == "异常概率":
                                self.assertTrue(0 <= value <= 1, f"概率越界 {value}")
                            self.assertTrue(
                                math.isclose(value, target, rel_tol=1e-10, abs_tol=1e-10),
                                f"预期 {target}，实际 {value}，参数 {params}",
                            )
        self.assertGreaterEqual(len(seen), 83, "请检查战例表是否缺行")
