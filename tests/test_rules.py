"""手算战例。默认勇士每击打 1，怪物 2 血、每击打 10，命中后有 20% 概率附加异常。
双方均无闪避、暴击和临界加成，因此默认战斗中怪物恰好出手一次。
"""
import math
import unittest

from tests.cases import battle


class BattleCase(unittest.TestCase):
    def check(self, damage, risk, **changes):
        sim = battle(**changes)
        self.assertAlmostEqual(sim.calculate_formula_expectation(), damage, places=10,
                               msg=f"期望损血，参数 {changes}")
        self.assertAlmostEqual(sim.calculate_abnormal_probability(), risk, places=10,
                               msg=f"异常概率，参数 {changes}")


class BasicRules(BattleCase):
    def test_first_strike(self):
        """勇士先手，最后一刀杀敌后怪物没有反击机会。"""
        for hp, retaliations in [(10, 0), (11, 1), (20, 1), (21, 2)]:
            with self.subTest(hp=hp):
                self.check(10 * retaliations, 1 - 0.8**retaliations, m_hp=hp, h_atk=10)

    def test_attack_threshold(self):
        """攻加临界刚好等于防时打 1，再差一点就无法获胜。"""
        self.check(10, 0.2, h_atk=10, h_atk_thresh=3, m_def=13)
        sim = battle(h_atk=10, h_atk_thresh=3, m_def=14)
        self.assertTrue(math.isnan(sim.calculate_formula_expectation()))
        self.assertTrue(math.isnan(sim.calculate_abnormal_probability()))

    def test_defense_threshold(self):
        """防御多 1 点，从强制扣 1 变为零伤。此时有 16% 概率秒杀并跳过异常判定。"""
        self.check(1, 0.2, h_def=13, h_def_thresh=3)
        self.check(0, 0.84 * 0.2, h_def=14, h_def_thresh=3)
        # 若勇士恰好等攻防，仍能打 1，却不满足秒杀的严格大于条件。
        self.check(0, 0.2, h_def=14, h_def_thresh=3, m_def=1)

    def test_dodge_loop(self):
        """一击必杀的敌人闪避 25%。每次回到开局须同时满足闪避且未附加异常。"""
        self.check(10 * 0.25 / 0.75, 0.25 * 0.2 / (1 - 0.25 * 0.8), m_hp=1, m_eva=0.25)

    def test_crit_is_one_hit(self):
        """勇士暴击直接结束战斗。怪物暴击只增加伤害，不增加异常判定次数。"""
        self.check(0.75 * 0.8 * 15, 0.75 * 0.8 * 0.2, h_crit=0.25, h_eva=0.2, m_crit=0.5)

    def test_combo(self):
        """同一轮中每段连击独立判定闪避和异常。"""
        for k in (1, 2, 3, 4):
            with self.subTest(k=k):
                self.check(5 * k, 1 - 0.9**k, special_type="k_combo", k_value=k, h_eva=0.5)

    def test_solid_and_mimic(self):
        """坚固把怪防抬到勇士攻击，仿攻只提升怪攻，不会降低原本更高的攻击。"""
        self.check(10, 0.2, special_type="solid", h_atk=20)
        self.check(20, 0.2, special_type="mimic", h_atk=20, m_hp=21)
        self.check(10, 0.2, special_type="mimic", h_atk=1)

    def test_magic(self):
        """魔攻无视防御，不附加异常，霸者也不能反弹或发动霸体。"""
        self.check(10, 0, special_type="magic", h_def=999, abnormal_prob=1,
                   emblem_type="overlord", emblem_level=2)


class Hero(BattleCase):
    def test_odd_and_even(self):
        """二阶每轮出手两次。第三刀和第四刀击杀时，怪物都只反击一次。"""
        for hp, attacks in [(1, 0), (2, 0), (3, 1), (4, 1), (5, 2)]:
            with self.subTest(hp=hp):
                self.check(10 * attacks, 1 - 0.8**attacks, m_hp=hp,
                           emblem_type="hero", emblem_level=2)

    def test_two_independent_attacks(self):
        """只剩 1 血时，两次都被闪避才给怪物出手机会，概率为 1/4。"""
        self.check(10 / 3, 1 / 16, m_hp=1, m_eva=0.5, emblem_type="hero", emblem_level=2)

    def test_extra_damage_before_crit(self):
        """三阶每击必暴击。两刀中至少一次附伤才能打满 6，怪物才没有反击机会。"""
        params = dict(m_hp=6, h_crit=1, h_def=4, emblem_type="hero", emblem_level=3)
        self.check(6 * 0.84**2, 0.2 * 0.84**2, **params)
        self.check(6, 0.2, special_type="solid", **params)


class Sage(BattleCase):
    def test_energy_before_crit(self):
        """集能减伤先于暴击，战后回血均值 14.5 不翻倍。三阶能产生负损血。"""
        for level, chance in [(1, 0), (2, 0.11), (3, 0.31)]:
            with self.subTest(level=level):
                self.check(20 - chance * (2 * 50 + 14.5), 0.2, m_crit=1,
                           emblem_type="sage", emblem_level=level)

    def test_magic_energy(self):
        """只有三阶对魔攻集能。减伤 100，战后再回复怪攻加 0 到 19。"""
        self.check(20, 0, m_crit=1, special_type="magic", emblem_type="sage", emblem_level=2)
        self.check(20 - 0.21 * (2 * 100 + 10 + 9.5), 0, m_crit=1,
                   special_type="magic", emblem_type="sage", emblem_level=3)

    def test_instant_kill_cuts_healing_short(self):
        """最多反击两次。首击秒杀会少一次回血机会，首击异常则只影响风险计算。"""
        kill = 0.5 * 0.16
        risk = 0.5 * 0.84 * 0.2
        for level, heal in [(1, 0.61), (2, 0.81), (3, 1)]:
            with self.subTest(level=level):
                self.check(-0.5 * heal * 2 * (2 - kill), risk * (2 - kill - risk),
                           m_hp=3, h_eva=0.5, h_def=11, emblem_type="sage", emblem_level=level)


class Overlord(BattleCase):
    def test_only_counter_can_win(self):
        """普攻和破防都打不动。第一次反弹即获胜，致死这一击仍判定异常。"""
        for level, r in [(1, 0.06), (2, 0.11), (3, 0.16)]:
            with self.subTest(level=level):
                self.check(10 * (1 - r) / r, 0.2 / (1 - 0.8 * (1 - r)),
                           m_hp=1, m_def=9, emblem_type="overlord", emblem_level=level)

    def test_counter_stops_combo(self):
        """一级反弹能直接杀死残血怪，三连击只执行到第一次反弹。"""
        loss = 10 * (0.94 + 0.94**2 + 0.94**3)
        next_hit = 0.94 * 0.8  # 既未反弹，也未异常
        self.check(loss, 0.2 * (1 + next_hit + next_hit**2),
                   special_type="k_combo", k_value=3, emblem_type="overlord", emblem_level=1)

    def test_body_only_after_failed_counter(self):
        """二阶反弹直接致死。否则有 11% 触发霸体，将基础损血从 6 降至 2。"""
        self.check(0.89 * (0.89 * 6 + 0.11 * 2) * 1.5, 0.2,
                   h_def=4, m_crit=0.5, emblem_type="overlord", emblem_level=2)

    def test_lethal_threshold(self):
        """怪攻 9，三阶普通反伤 3，致死线却是 5。第一刀后分别剩 5、6 血。"""
        params = dict(h_atk=6, m_atk=9, emblem_type="overlord", emblem_level=3)
        self.check(0.84 * 9, 0.2, m_hp=11, **params)
        self.check(0.84 * 9 + 0.16 * 3, 0.2, m_hp=12, **params)

    def test_breach_against_magic(self):
        """魔攻怪不受反弹，三阶仍有 11% 破防，把 13 防降到 3，恰好打 1。"""
        self.check(10 * 0.89 / 0.11, 0, m_hp=1, m_def=13, h_atk=3,
                   special_type="magic", emblem_type="overlord", emblem_level=3)


class ParameterChecks(unittest.TestCase):
    def test_emblem_and_combo_must_match(self):
        """不接受无章却有等级、非连击却多次攻击的配置。"""
        for level in (1, 2, 3):
            with self.subTest(level=level), self.assertRaisesRegex(ValueError, "emblem_level"):
                battle(emblem_level=level)
        for kind in (None, "solid", "mimic", "magic"):
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, "k_value"):
                battle(special_type=kind, k_value=3)
        self.assertEqual(battle(special_type="k_combo", k_value=3).k_value, 3)

    def test_evasion_interval(self):
        """闪避可以接近 100%，不能达到 100%。必定暴击仍然合法。"""
        for field in ("m_eva", "h_eva"):
            for rate in (0, 0.992, 0.999, math.nextafter(1, 0)):
                with self.subTest(field=field, rate=rate):
                    self.assertEqual(getattr(battle(**{field: rate}), field), rate)
            for rate in (-0.1, 1, math.nan):
                with self.subTest(field=field, rate=rate), self.assertRaisesRegex(ValueError, field):
                    battle(**{field: rate})
        self.assertEqual(battle(h_crit=1, m_crit=1).calculate_formula_expectation(), 0)


class Precision(unittest.TestCase):
    def test_no_retaliation_is_exactly_zero(self):
        """首刀必杀时，暴击率不应让勇士多扣血或回血。"""
        for badge, level in [(None, 0), ("hero", 1), ("sage", 3)]:
            for crit in (0.07, 0.13, 0.20, 1):
                with self.subTest(badge=badge, crit=crit):
                    sim = battle(m_hp=1, h_crit=crit, emblem_type=badge, emblem_level=level)
                    self.assertEqual(sim.calculate_formula_expectation(), 0)

    def test_rare_retaliation_is_not_rounded_away(self):
        """命中就能击杀。单击勇士被闪避一次，双击勇士连续被闪避两次，才会受到反击。"""
        p = 1e-12
        for params, misses in [({}, 1), (dict(emblem_type="hero", emblem_level=2), 2),
                               (dict(emblem_type="overlord", emblem_level=3, special_type="magic"), 1)]:
            with self.subTest(params=params):
                sim = battle(m_hp=1, m_eva=p, **params)
                expected = 10 * p**misses / (1 - p**misses)
                self.assertTrue(math.isclose(sim.calculate_formula_expectation(), expected, rel_tol=1e-12))
        # 暴击几乎必杀，只有不暴击时才会受到一次反击。
        crit = math.nextafter(1, 0)
        self.assertEqual(battle(h_crit=crit).calculate_formula_expectation(), 10 * (1 - crit))

    def test_near_total_evasion(self):
        """闪避率接近 1 时，按几何分布核对反击次数和异常概率。"""
        p = math.nextafter(1, 0)
        for badge, level, shots in [(None, 0, 1), ("hero", 2, 2), ("sage", 1, 1), ("overlord", 2, 1)]:
            with self.subTest(badge=badge):
                # 霸者对魔攻怪没有反弹，便于用同一个闭式解验证。
                magic = badge == "overlord"
                sim = battle(m_hp=1, m_eva=p, emblem_type=badge, emblem_level=level,
                             special_type="magic" if magic else None, abnormal_prob=1-p)
                expected = 10 * p**shots / (1 - p**shots)
                risk = 0 if magic else p**shots * (1 - p) / ((1 - p**shots) + p**shots * (1 - p))
                self.assertTrue(math.isclose(sim.calculate_formula_expectation(), expected, rel_tol=1e-12))
                self.assertAlmostEqual(sim.calculate_abnormal_probability(), risk)

    def test_rare_counter_or_instant_kill(self):
        """勇士几乎总能闪避。以命中为条件，纯反弹击杀的期望损血不变。"""
        u = math.nextafter(1, 0)
        sim = battle(m_hp=1, m_def=20, h_eva=u, emblem_type="overlord", emblem_level=1)
        self.assertAlmostEqual(sim.calculate_formula_expectation(), 10 * 0.94 / 0.06)
        self.assertAlmostEqual(sim.calculate_abnormal_probability(), 0.2 / (1 - 0.8 * 0.94))
        # 贤者每次闪避回复 2，第二次反击仅在第一次没有秒杀时发生。
        sage = battle(m_hp=3, h_def=11, h_eva=u, emblem_type="sage", emblem_level=3)
        self.assertAlmostEqual(sage.calculate_formula_expectation(), -2 * u * (2 - 0.16 * (1 - u)))


class BoundaryCases(unittest.TestCase):
    """普通反伤为零以及单次异常概率极小时的边界。"""

    def test_lethal_counter_with_zero_regular_damage(self):
        """三阶反伤虽然为 0，1 点攻击的反弹致死线仍为 1。"""
        for k in (1, 3):
            with self.subTest(k=k):
                sim = battle(m_hp=1, m_atk=1, m_def=10, emblem_type="overlord", emblem_level=3,
                             special_type="k_combo", k_value=k)
                self.assertAlmostEqual(sim.calculate_formula_expectation(), 0.84 / 0.16)
                self.assertAlmostEqual(sim.calculate_abnormal_probability(), 0.2 / (1 - 0.84 * 0.8))

    def test_counter_cannot_reach_lethal_threshold(self):
        """反伤为 0，怪物有 2 血时永远到不了致死线。魔攻怪即使 1 血也不会触发反弹。"""
        params = dict(m_atk=1, m_def=10, emblem_type="overlord", emblem_level=3)
        sim = battle(m_hp=2, **params)
        self.assertTrue(math.isnan(sim.calculate_formula_expectation()))
        self.assertTrue(math.isnan(sim.calculate_abnormal_probability()))
        magic = battle(m_hp=1, special_type="magic", **params)
        self.assertTrue(math.isnan(magic.calculate_formula_expectation()))
        self.assertEqual(magic.calculate_abnormal_probability(), 0)

    def test_tiny_risk_accumulates(self):
        """每击百万分之一，固定反击一万次，战后风险接近 1%。"""
        sim = battle(m_hp=10001, abnormal_prob=1e-6)
        expected = -math.expm1(10000 * math.log1p(-1e-6))
        self.assertAlmostEqual(sim.calculate_abnormal_probability(), expected, places=13)

    def test_tiny_combo_risk(self):
        """让怪物恰好出手一轮。单击概率小于浮点数在 1 附近的分辨率时也不能丢失。"""
        for emblem, level, hp in [(None, 0, 2), ("sage", 1, 2), ("hero", 2, 3)]:
            for p in (0, 1e-20, 1e-8, 1):
                with self.subTest(emblem=emblem, p=p):
                    sim = battle(m_hp=hp, emblem_type=emblem, emblem_level=level,
                                 special_type="k_combo", k_value=3, abnormal_prob=p)
                    expected = p * (1 + (1 - p) + (1 - p)**2)
                    actual = sim.calculate_abnormal_probability()
                    self.assertTrue(math.isclose(actual, expected, rel_tol=1e-12),
                                    f"预期 {expected}，实际 {actual}")

    def test_tiny_risk_with_counter(self):
        """每段 6% 可能反死，致死这一段仍判异常。"""
        p = 1e-20
        sim = battle(emblem_type="overlord", emblem_level=1, special_type="k_combo",
                     k_value=3, abnormal_prob=p)
        more = 0.94 * (1 - p)
        expected = p * (1 + more + more**2)
        self.assertTrue(math.isclose(sim.calculate_abnormal_probability(), expected, rel_tol=1e-12))
