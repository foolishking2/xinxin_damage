"""手算战斗的默认参数和表格战例的读取方法。"""
import csv
from pathlib import Path

from damage import MagicTowerSimulator


def battle(**changes):
    params = dict(
        m_hp=2, m_atk=10, m_def=0, m_eva=0, m_crit=0,
        h_atk=1, h_def=0, h_eva=0, h_crit=0,
        abnormal_prob=0.2,
    )
    return MagicTowerSimulator(**(params | changes))


def battles():
    path = Path(__file__).with_name("battles.csv")
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            name = row.pop("case")
            expected = float(row.pop("damage")), float(row.pop("risk"))
            params = {}
            for key, value in row.items():
                if key in ("special_type", "emblem_type"):
                    params[key] = value or None
                elif key in ("m_eva", "m_crit", "h_eva", "h_crit", "abnormal_prob"):
                    params[key] = float(value)
                else:
                    params[key] = int(value)
            yield name, params, expected
