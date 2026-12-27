"""用确定的掷点检查单次战斗。统计检验另用指定观测值，避免抽样偶然性。"""
import io
import math
import random
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from damage import MagicTowerSimulator, run_test_case, run_test_case2
from tests.cases import battle


class Simulation(unittest.TestCase):
    def test_zero_counter_can_still_kill(self):
        """让三阶霸者第一下就反弹。1 血可以反死并判异常，2 血则无法击败。"""
        params = dict(m_atk=1, m_def=10, emblem_type="overlord", emblem_level=3)
        with patch("damage.random.random", side_effect=[0.0] * 20):
            sim = battle(m_hp=1, **params)
            self.assertEqual(sim.simulate_once(), 0)
            self.assertEqual(sim.simulate_once(return_abnormal=True), 1)
            self.assertTrue(math.isnan(battle(m_hp=2, **params).simulate_once()))
            self.assertTrue(math.isnan(battle(m_hp=1, special_type="magic", **params).simulate_once()))

    def test_tiny_risk_is_not_zero(self):
        """固定掷点低于十亿分之一时能触发异常，零概率和魔攻仍不触发。"""
        with patch("damage.random.random", return_value=1e-10):
            self.assertEqual(battle(abnormal_prob=1e-9).simulate_once(return_abnormal=True), 1)
            self.assertEqual(battle(abnormal_prob=0).simulate_once(return_abnormal=True), 0)
            magic = battle(abnormal_prob=1e-9, special_type="magic")
            self.assertEqual(magic.simulate_once(return_abnormal=True), 0)

    def test_critical_energy(self):
        """让二阶贤者必定集能。减 50 后再暴击，最后回血 29。"""
        sim = battle(emblem_type="sage", emblem_level=2, m_crit=1)
        with patch("damage.random.random", return_value=0), patch("damage.random.randint", return_value=29):
            self.assertEqual(sim.simulate_once(), (10 - 50) * 2 - 29)

    def test_lethal_counter_still_rolls_status(self):
        """首段反弹直接致死。它不扣血，但命中仍可能附加异常。"""
        sim = battle(emblem_type="overlord", emblem_level=1, abnormal_prob=1,
                     special_type="k_combo", k_value=3)
        with patch("damage.random.random", return_value=0):
            self.assertEqual(sim.simulate_once(), 0)
            self.assertEqual(sim.simulate_once(return_abnormal=True), 1)

    def test_instant_kill_skips_status(self):
        """同样是零损血，秒杀跳过异常判定，普通格挡仍会判定。"""
        sim = battle(h_def=11, abnormal_prob=1)
        with patch("damage.random.random", return_value=0):
            self.assertEqual(sim.simulate_once(return_abnormal=True), 0)
        with patch("damage.random.random", return_value=0.5):
            self.assertEqual(sim.simulate_once(return_abnormal=True), 1)

    def test_dodge_skips_status(self):
        """按仓库规则，勇士闪避时没有异常判定。"""
        sim = battle(h_eva=0.5, abnormal_prob=1)
        with patch("damage.random.random", return_value=0):
            self.assertEqual(sim.simulate_once(return_abnormal=True), 0)

    def test_unwinnable(self):
        """无法击败时，伤害和有异常判定的模拟都返回 NaN。"""
        sim = battle(m_def=2)
        self.assertTrue(math.isnan(sim.simulate_once()))
        self.assertTrue(math.isnan(sim.simulate_once(return_abnormal=True)))

    def test_monte_carlo_totals(self):
        """固定两次反击，每次打 10 且必定触发异常，直接检查两种统计输出。"""
        sim = battle(m_hp=3, abnormal_prob=1)
        with patch("damage.random", random.Random(42)):
            self.assertEqual(sim.monte_carlo_simulation(20), {
                "count": 20, "mean": 20, "median": 20, "min": 20, "max": 20, "std": 0,
            })
            self.assertEqual(sim.monte_carlo_simulation_abnormal(20), {
                "count": 20, "abnormal_count": 20, "abnormal_rate": 1,
            })


class StatisticalChecks(unittest.TestCase):
    params = dict(m_hp=2, m_atk=10, m_def=0, m_eva=0, m_crit=0,
                  h_atk=1, h_def=0, h_eva=0, h_crit=0, abnormal_prob=0.01)

    def test_zero_variance_cannot_reject_rare_damage(self):
        """二阶勇者面对 1% 闪避，连续两万场无伤的概率仍约为 13.53%。"""
        params = dict(self.params, m_hp=1, m_eva=0.01, emblem_type="hero", emblem_level=2)
        self.assertAlmostEqual(MagicTowerSimulator(**params).calculate_formula_expectation(), 10 / 9999)
        with patch("damage.random", random.Random(6)), redirect_stdout(io.StringIO()) as log:
            run_test_case("整批无伤", "", params, 20000)
        self.assertIn("样本信息不足", log.getvalue())
        self.assertNotIn("P值", log.getvalue())
        self.assertNotIn("检验通过", log.getvalue())

    def test_insufficient_or_invalid_trials(self):
        """一场不能估计样本方差。模拟次数为零或负数应明确报错。"""
        with patch("damage.random", random.Random(42)), redirect_stdout(io.StringIO()) as log:
            run_test_case("单次", "", self.params, 1)
        self.assertIn("样本信息不足", log.getvalue())
        sim = battle(abnormal_prob=0)
        for method in (sim.monte_carlo_simulation, sim.monte_carlo_simulation_abnormal):
            for n in (0, -1, 1.5):
                with self.subTest(method=method.__name__, n=n), self.assertRaisesRegex(ValueError, "n_trials"):
                    method(n)

    def test_damage_test_still_rejects_a_clear_mismatch(self):
        """样本存在变异时仍正常检验，不放过明显错误的公式。"""
        params = dict(self.params, m_crit=0.5)
        with patch.object(MagicTowerSimulator, "calculate_formula_expectation", return_value=100), \
             patch("damage.random", random.Random(42)), redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(Exception, "P值"):
                run_test_case("明显差异", "", params, 100)

    def test_rare_event(self):
        """理论概率 1%，100 场出现 2 次合理，出现 15 次则应报错。"""
        def observe(count):
            result = dict(count=100, abnormal_count=count, abnormal_rate=count / 100)
            with patch.object(MagicTowerSimulator, "monte_carlo_simulation_abnormal", return_value=result):
                run_test_case2("低频异常", "", self.params, 100)

        with redirect_stdout(io.StringIO()):
            observe(2)
            with self.assertRaisesRegex(Exception, "P值过低"):
                observe(15)

    def test_one_sided_nan(self):
        """仅公式判为无法击败时，两种检验都必须报错。"""
        pairs = [(run_test_case, "calculate_formula_expectation"),
                 (run_test_case2, "calculate_abnormal_probability")]
        for run, method in pairs:
            with self.subTest(method=method), redirect_stdout(io.StringIO()):
                with patch.object(MagicTowerSimulator, method, return_value=math.nan), \
                     patch("damage.random", random.Random(42)):
                    with self.assertRaisesRegex(AssertionError, "判定不一致"):
                        run("单侧 NaN", "", self.params, 20)
