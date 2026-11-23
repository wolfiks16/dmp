import math

import numpy as np
import pytest

pytest.importorskip("gmsh")

from magcore.domain.magnet_model import n42sh_magnet  # noqa: E402
from magcore.domain.steel_curves import m270_35a_bh_curve  # noqa: E402
from magcore.fem2d.machines.pmsm_outrunner import OutrunnerPMSMParams, Region  # noqa: E402
from magcore.fem2d.machines.rotor_sweep import (  # noqa: E402
    RotorDamage,
    build_rotor_geometries,
    full_turn_positions,
    sweep_rotor,
    swept_fundamental_ratio,
)
from magcore.fem2d.machines.scenario import machine_scenario  # noqa: E402
from magcore.fem2d.machines.thermal_scenario import (  # noqa: E402
    KE_PROXY_REL_TOL,
    magnet_fundamental_ratio,
    run_machine_thermal_demag,
)

# ПРОКСИ ПАДЕНИЯ K_e ПРОТИВ ЧЕСТНОГО ПЕРЕСЧЁТА ПОЛЯ (п. 14 плана 2026-11-18; Л-125 закрыта 2026-11-19).
# Прокси `magnet_fundamental_ratio` — первая гармоника ремнантности ротора, вклад ячейки = площадь × радиальный вес W(ρ).
# Честный K_e — первая (электрическая) гармоника потокосцепления фазы при прогонке ротора по ПОЛНОМУ обороту, повреждение
# едет вместе с магнитами (`sweep_rotor` + `RotorDamage`, `RotorSweepResult.flux_linkage_fundamental`). Что ждём и почему:
#
#   * r постоянна в пределах полюса, но разная у разных полюсов. В линейной цепи вклад полюса k в проекцию на e^{−ipθ}
#     по полному обороту равен (−1)^k·e^{ipkα}·P₀ = P₀ (α = π/p), то есть ОДИН И ТОТ ЖЕ у всех полюсов ⇒ честный ответ =
#     средняя r по полюсам. Прокси даёт то же при любом радиальном весе ⇒ точна (остаток — насыщение стали);
#   * r зависит от РАДИУСА. Слой намагниченности между идеальной сталью статора и ярмом ротора R_y (аутраннер: ярмо
#     снаружи) — двойной слой скалярного потенциала; из непрерывности B_r на нём вклад в гармонику порядка p на единицу
#     площади W(ρ) = ρ^{p−1} + R_y^{2p}·ρ^{−p−1} (от радиуса статора не зависит). У 12/14 (p = 7, магнит 23–26 мм) у зазора
#     W в 1,57 раза больше, чем у ярма ⇒ прежняя прокси (вес — одна площадь) повреждение у ЗАЗОРА занижала, у ярма —
#     завышала. С весом W(ρ) обязана совпасть с прогонкой при любом распределении r — в пределах KE_PROXY_REL_TOL;
#   * реальное повреждение теплового сценария (реакция якоря + нагрев) сидит у зазора ⇒ прежняя прокси на нём ЗАНИЖАЕТ
#     падение K_e (не в запас) больше допуска — это негативный тест: исправление действительно нужно.
# Замеры (эта сетка, 48 положений, 150 °C): расхождение прокси с весом W(ρ) и прогонки — не более 0,8 % падения на всех
# видах повреждения ниже (на сетке магнита 0,5 мм — не более 1,3 %); прежней — от −15 % (слой у зазора) до +15 % (слой у
# ярма), на реальном повреждении −8 %.
# Критерии записаны до прогона.

T_HOT = 150.0
TURNS = 20.0


def _magnet_cells(geo):
    idx = np.where(geo.mask(Region.MAGNET))[0]
    cen = np.array([geo.mesh.cell_centroid(int(c)) for c in idx], dtype=float)
    return idx, cen


def _ratio(geo, r, *, radial_weight):
    """
    НЕЗАВИСИМАЯ реализация обеих формул прокси (не через `magnet_fundamental_ratio`): с весом W(ρ) — эталон для
    проверки реализации; `radial_weight=False` — прежняя формула (вес — одна площадь), для негативных тестов.
    """
    p = geo.params
    n = p.n_poles // 2
    idx, cen = _magnet_cells(geo)
    rho = np.hypot(cen[:, 0], cen[:, 1])
    W = (rho ** (n - 1) + p.R_mag_out ** (2 * n) * rho ** (-n - 1)) if radial_weight else 1.0
    area = np.array([geo.mesh.cell_area(int(c)) for c in idx])
    pol = np.sign(np.einsum("ij,ij->i", geo.magnet_easy_axis[idx], cen / rho[:, None]))
    ph = area * W * pol * np.exp(1j * n * np.arctan2(cen[:, 1], cen[:, 0]))
    return float(abs((r * ph).sum()) / abs(ph.sum()))


class _FuncDamage:
    """
    Повреждение как функция РОТОРНЫХ координат (ρ, θ_рот): на каждой повёрнутой сетке берётся ТОЧНО (без переноса
    ближайшим соседом), поэтому в сверке нет ошибки переноса между сетками.
    """

    def __init__(self, f):
        self.f = f

    def sample(self, geo):
        _, cen = _magnet_cells(geo)
        return self.f(np.hypot(cen[:, 0], cen[:, 1]), np.arctan2(cen[:, 1], cen[:, 0]) - geo.params.rotor_angle)


def _patterns(p):
    """Виды повреждения: имя → f(ρ, θ_рот). Слой 1 мм при магните 3 мм; полярность полюса r не меняет."""
    pitch = 2.0 * math.pi / p.n_poles

    def pole(th):
        return np.round(np.mod(th, 2.0 * math.pi) / pitch).astype(int) % p.n_poles

    r_pole = np.random.default_rng(3).uniform(0.5, 1.0, p.n_poles)
    some = np.zeros(p.n_poles, dtype=bool)
    some[[0, 1, 5, 9]] = True                 # несимметрично: картина повторяется только за полный оборот
    gap, yoke, h = p.R_mag_in, p.R_mag_out, p.h_magnet
    return {
        "uniform": lambda rho, th: np.full(rho.shape, 0.8),
        "pole_wise": lambda rho, th: r_pole[pole(th)],
        "gap_layer": lambda rho, th: np.where(rho < gap + 1.0e-3, 0.5, 1.0),
        "yoke_layer": lambda rho, th: np.where(rho > yoke - 1.0e-3, 0.5, 1.0),
        "gap_gradient": lambda rho, th: 0.6 + 0.4 * (rho - gap) / h,
        "gap_layer_some_poles": lambda rho, th: np.where((rho < gap + 1.0e-3) & some[pole(th)], 0.4, 1.0),
    }


GAP_CONCENTRATED = ("gap_layer", "gap_gradient", "gap_layer_some_poles")


class _Machine:
    """Машина, сетки положений ротора за полный оборот (строятся один раз) и честный K_e на них (с запоминанием)."""

    def __init__(self):
        # Магнит 1 мм / зазор 0,5 мм: на сетке 3 мм в магните по радиусу одна-две ячейки, и слой 1 мм не разрешается.
        # 48 положений за оборот (шаг 7,5°): проекция на порядок 7 подмешивает порядки 41 и 55, а не 17 и 31, как при 24
        # положениях, — те у локального повреждения заметны (ответ сдвигается на единицы процентов).
        self.params = OutrunnerPMSMParams(n_slots=12, n_poles=14, mesh_size=0.003,
                                          mesh_size_by_region={"magnet": 1.0e-3, "air_gap": 0.5e-3})
        self.sc = machine_scenario(self.params, n42sh_magnet((1.0, 0.0, 0.0)), m270_35a_bh_curve())
        self.geo = self.sc.geometry
        self.angles = full_turn_positions(self.params)
        assert self.angles.size == 48
        self.geos = build_rotor_geometries(self.params, self.angles)
        self.patterns = _patterns(self.params)
        self._memo = {}
        self.lam0 = self._lam(None)

    def _lam(self, damage):
        sw = sweep_rotor(self.params, self.sc.magnet, self.sc.steel, angles=self.angles, geometries=self.geos,
                         i_peak=0.0, turns_per_slot=TURNS, no_load=True, T=T_HOT, damage=damage)
        assert sw.all_converged
        return sw.flux_linkage_fundamental()

    def retention(self, name):
        """r по ячейкам магнита исходной геометрии (ротор при 0)."""
        _, cen = _magnet_cells(self.geo)
        return self.patterns[name](np.hypot(cen[:, 0], cen[:, 1]), np.arctan2(cen[:, 1], cen[:, 0]))

    def honest_drop(self, name, damage=None):
        if name not in self._memo:
            dmg = damage if damage is not None else _FuncDamage(self.patterns[name])
            self._memo[name] = 1.0 - self._lam(dmg) / self.lam0
        return self._memo[name]

    def drops(self, name):
        """(честное, прокси с весом W(ρ), прежняя прокси) — падения K_e."""
        r = self.retention(name)
        new = 1.0 - magnet_fundamental_ratio(self.geo, r, self.geo.mask(Region.MAGNET))
        old = 1.0 - _ratio(self.geo, r, radial_weight=False)
        return self.honest_drop(name), new, old


@pytest.fixture(scope="module")
def machine():
    return _Machine()


@pytest.fixture(scope="module")
def real_damage(machine):
    """Реальное повреждение связки: реакция якоря при 60 А и нагрев, 3 шага."""
    res = run_machine_thermal_demag(machine.sc, i_peak=60.0, turns_per_slot=TURNS, gamma_elec=0.0, slot_fill=0.45,
                                    h=400.0, T_amb=T_HOT, T0=T_HOT, dt=2.0, n_steps=3)
    assert res.transient.em_converged and res.retention.min() < 1.0
    return res


# ------------------------------------------------------------- реализация = формула (без прогонки, мгновенно)

def test_proxy_implements_the_radial_weight_formula(machine):
    geo = machine.geo
    n = int(geo.mask(Region.MAGNET).sum())
    r = np.random.default_rng(11).uniform(0.3, 1.0, n)
    assert abs(magnet_fundamental_ratio(geo, r, geo.mask(Region.MAGNET)) - _ratio(geo, r, radial_weight=True)) < 1e-12
    # Вес у зазора против ярма — то самое 1,57 у 12/14 (p = 7 берётся из числа полюсов машины, R_y = R_mag_out).
    p = machine.params
    x = p.R_mag_in / p.R_mag_out
    assert abs((x ** 6 + x ** -8) / 2.0 - 1.573) < 1e-3
    # Прежняя и новая формулы различаются именно весом: на неоднородном по радиусу r — заметно.
    rr = machine.retention("gap_layer")
    assert abs(_ratio(geo, rr, radial_weight=True) - _ratio(geo, rr, radial_weight=False)) > 0.02


# ------------------------------------------------- прокси с весом W(ρ) против честной прогонки: все виды повреждения

@pytest.mark.parametrize("name", ["uniform", "pole_wise", "gap_layer", "yoke_layer", "gap_gradient",
                                  "gap_layer_some_poles"])
def test_weighted_proxy_matches_rotor_sweep(machine, name):
    honest, new, _ = machine.drops(name)
    assert honest > 0.05
    assert abs(new / honest - 1.0) < KE_PROXY_REL_TOL, (name, new, honest)


def test_pole_wise_damage_is_the_pole_mean(machine):
    # По полюсам ответ — средняя r по полюсам (с весом площади полюса) при ЛЮБОМ радиальном весе.
    r = machine.retention("pole_wise")
    ratio = magnet_fundamental_ratio(machine.geo, r, machine.geo.mask(Region.MAGNET))
    assert abs(ratio - float(np.mean(np.unique(r)))) < 2e-2


def test_weighted_proxy_matches_rotor_sweep_on_real_thermal_damage(machine, real_damage):
    geo = machine.geo
    r = real_damage.retention
    _, cen = _magnet_cells(geo)
    rho = np.hypot(cen[:, 0], cen[:, 1])
    gap_side = rho < 0.5 * (geo.params.R_mag_in + geo.params.R_mag_out)
    assert r[gap_side].mean() < r[~gap_side].mean()            # предпосылка: повреждение — у зазора
    honest = machine.honest_drop("real", RotorDamage(geo, r))
    new = real_damage.torque_constant_drop
    assert abs(new / honest - 1.0) < KE_PROXY_REL_TOL, (new, honest)


# ------------------------------------------- НЕГАТИВНЫЕ: прежняя формула (вес — одна площадь) этот допуск НЕ держит

@pytest.mark.parametrize("name", GAP_CONCENTRATED)
def test_area_only_proxy_underestimates_gap_damage_beyond_tolerance(machine, name):
    honest, new, old = machine.drops(name)
    assert old < honest * (1.0 - KE_PROXY_REL_TOL), (name, old, honest)   # занижает, и больше допуска: не в запас
    assert abs(new - honest) < abs(old - honest) / 5.0, (name, new, old, honest)


def test_area_only_proxy_overestimates_yoke_damage_beyond_tolerance(machine):
    honest, new, old = machine.drops("yoke_layer")
    assert old > honest * (1.0 + KE_PROXY_REL_TOL), (old, honest)


def test_area_only_proxy_underestimates_real_thermal_damage_beyond_tolerance(machine, real_damage):
    geo = machine.geo
    r = real_damage.retention
    honest = machine.honest_drop("real", RotorDamage(geo, r))
    old = 1.0 - _ratio(geo, r, radial_weight=False)
    assert 0.0 < old < honest * (1.0 - KE_PROXY_REL_TOL), (old, honest)


# ------------------------------------------------------- честный пересчёт для чисел статьи (`swept_fundamental_ratio`)

def test_swept_fundamental_ratio_is_the_rotor_sweep(machine, real_damage):
    r = real_damage.retention
    honest = machine.honest_drop("real", RotorDamage(machine.geo, r))
    got = swept_fundamental_ratio(machine.sc, r, T=T_HOT, geometries=machine.geos)
    assert abs((1.0 - got) - honest) < 1e-12
    # Целый магнит — ровно 1 без прогонки.
    assert swept_fundamental_ratio(machine.sc, np.ones_like(r), T=T_HOT, geometries=machine.geos) == 1.0


def test_full_turn_positions_avoid_aliasing_onto_the_fundamental():
    # Наложение: электрическая гармоника k ложится на первую, если k·p ≡ ±p (mod N) ⇒ наименьшая такая k = N/НОД(N,p) ± 1.
    # 12/14: 48 положений (k = 47). 12/10 при 40 положениях дало бы k = 7 — седьмая гармоника потокосцепления прямо в K_e
    # (на однородном r = 0,8 это −6 %); правило обязано такое число отвергать.
    p14 = OutrunnerPMSMParams(n_slots=12, n_poles=14)
    assert full_turn_positions(p14).size == 48
    p10 = OutrunnerPMSMParams(n_slots=12, n_poles=10)
    n10 = full_turn_positions(p10).size
    assert n10 >= 48 and n10 // math.gcd(n10, 5) - 1 >= 23
    with pytest.raises(ValueError, match="наложени"):
        full_turn_positions(p10, 40)
    p40 = OutrunnerPMSMParams(n_slots=36, n_poles=40)                # IM-8008: 20 пар полюсов
    n40 = full_turn_positions(p40).size
    assert n40 >= 6 * 20 and n40 // math.gcd(n40, 20) - 1 >= 23
