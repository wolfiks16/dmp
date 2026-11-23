import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("gmsh")

from magcore.domain.magnet_model import n42sh_magnet  # noqa: E402
from magcore.domain.steel_curves import m270_35a_bh_curve  # noqa: E402
from magcore.fem2d.machines.pmsm_outrunner import OutrunnerPMSMParams, Region  # noqa: E402
from magcore.fem2d.machines.rotor_sweep import swept_fundamental_ratio  # noqa: E402
from magcore.fem2d.machines.scenario import machine_scenario  # noqa: E402
from magcore.fem2d.machines.thermal_scenario import KE_PROXY_REL_TOL, magnet_fundamental_ratio  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "docs" / "papers" / "experiments"))
import scenario_paper1 as cfg  # noqa: E402

# СВЕРКА ПРОКСИ С ПРОГОНКОЙ В ТОЧКАХ ПУБЛИКАЦИИ (Л-125): `scenario_paper1.ke_drop_cross_check` — то, через что сборы статьи
# (карта B-full, карта риска, чувствительность) печатают падение K_e прокси рядом с честной прогонкой ротора и решают,
# идёт ли число в статью. Проверяется сама логика сверки: честное — действительно прогонка, согласие — по допуску,
# расхождение и сбой прогонки — помечаются, а не проходят молча. Физика согласия прокси с прогонкой —
# `test_fundamental_ratio_vs_sweep.py`.

T_HOT = 150.0


@pytest.fixture(scope="module")
def sc():
    # Однородное r: прокси точна при любой сетке ⇒ грубая сетка достаточна, проверяется логика, а не разрешение слоя.
    return machine_scenario(OutrunnerPMSMParams(n_slots=12, n_poles=14, mesh_size=0.003),
                            n42sh_magnet((1.0, 0.0, 0.0)), m270_35a_bh_curve())


def _res(sc, r, *, proxy=None):
    mask = sc.geometry.mask(Region.MAGNET)
    drop = 1.0 - magnet_fundamental_ratio(sc.geometry, r, mask) if proxy is None else proxy
    return SimpleNamespace(torque_constant_drop=drop, retention=r, T_magnet_max=T_HOT)


@pytest.fixture(scope="module")
def uniform(sc):
    r = np.full(int(sc.geometry.mask(Region.MAGNET).sum()), 0.8)
    return r, cfg.ke_drop_cross_check(sc, _res(sc, r))


def test_cross_check_reports_the_rotor_sweep_and_agrees(sc, uniform):
    r, chk = uniform
    assert abs(chk["ke_drop"] - 0.2) < 1e-12                             # прокси на однородном r — ровно 1 − r
    assert abs(chk["ke_drop_honest"] - 0.2) < 0.2 * KE_PROXY_REL_TOL      # прогонка: то же с точностью до насыщения
    assert chk["ke_proxy_ok"] and abs(chk["ke_proxy_rel_err"]) < KE_PROXY_REL_TOL
    # Честное число — это прогонка ротора по полному обороту, а не что-то иное (сетки — из кэша сверки).
    geos = next(iter(cfg._SWEEP_GEOMETRIES.values()))
    assert len(geos) == 48
    got = 1.0 - swept_fundamental_ratio(sc, r, T=T_HOT, geometries=geos)
    assert abs(got - chk["ke_drop_honest"]) < 1e-12


def test_intact_magnet_needs_no_sweep_and_agrees(sc):
    r = np.ones(int(sc.geometry.mask(Region.MAGNET).sum()))
    chk = cfg.ke_drop_cross_check(sc, _res(sc, r))
    assert chk["ke_drop"] == 0.0 and chk["ke_drop_honest"] == 0.0 and chk["ke_proxy_ok"]


# ------------------------------------------------------------------------------------------------ негативные

def test_proxy_off_beyond_tolerance_is_flagged(sc, uniform):
    r, chk = uniform
    off = cfg.ke_drop_cross_check(sc, _res(sc, r, proxy=chk["ke_drop_honest"] * (1.0 - 2.0 * KE_PROXY_REL_TOL)))
    assert not off["ke_proxy_ok"] and off["ke_proxy_rel_err"] < -KE_PROXY_REL_TOL


def test_sweep_failure_is_recorded_not_raised(sc):
    bad = _res(sc, np.full(3, 0.8), proxy=0.2)                          # retention не по ячейкам магнита
    with pytest.raises(ValueError):
        cfg.ke_drop_cross_check(sc, bad)
    chk = cfg.ke_drop_cross_check_recorded(sc, bad)
    assert not chk["ke_proxy_ok"] and np.isnan(chk["ke_drop_honest"]) and chk["ke_check_error"]


def test_swept_ratio_rejects_an_aliasing_or_partial_sampling(sc, uniform):
    r, _ = uniform
    geos = next(iter(cfg._SWEEP_GEOMETRIES.values()))
    with pytest.raises(ValueError, match="наложени"):
        swept_fundamental_ratio(sc, r, T=T_HOT, geometries=geos[::2])       # 24 положения: порядок 17 на первую
    with pytest.raises(ValueError, match="полного оборота"):
        swept_fundamental_ratio(sc, r, T=T_HOT, geometries=geos[:47] + geos[:1])   # не равномерно
