"""
Оси d/q и угол максимума момента (`machines/current_angle.py`, Л-126).

Оракулы — не «совпадает с прошлым прогоном»:
  * поиск максимума — на аналитических функциях с известным максимумом;
  * ЛИНЕЙНАЯ неявнополюсная машина (сталь μ_r = const, магнит μ_rec = μ⊥ = 1, колено недостижимо): по
    суперпозиции момент при фиксированном роторе ТОЧНО a + b·cos γ + c·sin γ (вклад I² — момент тока самого
    на себя — у ротора-тела вращения равен нулю), поэтому угол максимума — atan2(c, b) по шести точкам,
    независимо от алгоритма поиска; вторая гармоника по γ обязана быть на уровне шума;
  * ось +d ПО ОПРЕДЕЛЕНИЮ — направление вектора потокосцепления магнитов (Кларк, холостой ход): ток вдоль
    него намагничивает. Это другая цепочка расчёта (A_z → потокосцепление фаз), чем МДС обмотки в
    `current_angle_axes` и момент Арккио в `max_torque_gamma_sweep`;
  * негативные: на реальной геометрии статьи (12/14, N42SH, сталь 10) прежний «γ = 90° — ось q» даёт момент
    ОБРАТНОГО знака и меньший по модулю, а «γ = 0 — worst-case d» — НАМАГНИЧИВАЮЩИЙ ток (рабочая точка магнита
    выше, чем при токе по настоящей оси −d).
"""
import math

import numpy as np
import pytest

from magcore.constants import MU0
from magcore.fem2d.machines.current_angle import (
    angle_difference,
    maximize_periodic,
)

DEG = math.pi / 180.0


# ============================================================ поиск максимума (без поля)

@pytest.mark.parametrize("g0_deg", [0.0, 7.3, 89.0, 181.0, 240.0, 359.5])
def test_maximize_periodic_sinusoid_exact(g0_deg):
    g0 = g0_deg * DEG
    g, y, xs, ys = maximize_periodic(lambda x: 0.3 + 2.0 * math.cos(x - g0), n_angles=24, xtol=1e-6)
    assert abs(angle_difference(g, g0)) < 1e-4
    assert y == pytest.approx(2.3, abs=1e-8)
    assert y == ys.max() and xs.size == ys.size > 24          # лучшая из вычисленных, уточнение было


def test_maximize_periodic_with_second_harmonic_matches_dense_argmax():
    # «реактивная» вторая гармоника сдвигает максимум от оси первой — искать, а не подставлять
    f = lambda x: math.cos(x - 1.0) + 0.3 * math.sin(2.0 * x)   # noqa: E731
    dense = np.linspace(0.0, 2.0 * math.pi, 200001)
    g_true = dense[np.argmax(np.cos(dense - 1.0) + 0.3 * np.sin(2.0 * dense))]
    g, _, _, _ = maximize_periodic(f, n_angles=24, xtol=1e-7)
    assert abs(angle_difference(g, g_true)) < 1e-4
    assert abs(angle_difference(g, 1.0)) > 5 * DEG             # и сдвиг действительно есть


def test_maximize_periodic_rejects_too_coarse_circle():
    with pytest.raises(ValueError):
        maximize_periodic(math.cos, n_angles=6)


def test_angle_difference_wraps():
    assert angle_difference(350 * DEG, 10 * DEG) == pytest.approx(-20 * DEG)
    assert angle_difference(10 * DEG, 350 * DEG) == pytest.approx(20 * DEG)
    assert angle_difference(math.pi, -math.pi) == pytest.approx(0.0)


# ============================================================ поле: общие построители

def _pm_flux_d_axis(geometry, magnet, steel, layout):
    """Ось +d по определению: угол вектора Кларка потокосцепления магнитов (холостой ход), в конвенции γ."""
    from magcore.fem2d.machines.bridge import pmsm_to_problem
    from magcore.fem2d.machines.loss import phase_flux_linkage
    from magcore.fem2d.model.problem import solve_problem2d

    sol = solve_problem2d(pmsm_to_problem(geometry, magnet, steel, T=20.0), max_iter=200)
    assert sol.converged
    lam = phase_flux_linkage(geometry, layout, sol.field.a, turns_per_slot=1.0)
    a = np.exp(2j * math.pi / 3.0)
    vec = (2.0 / 3.0) * (lam[0] + a * lam[1] + a * a * lam[2])
    return math.atan2(vec.imag, vec.real) % (2.0 * math.pi)


def _linear_spm():
    """Неявнополюсная ЛИНЕЙНАЯ машина 12/14: сталь μ_r = 1000 без насыщения, магнит μ_rec = μ⊥ = 1."""
    from magcore.domain.magnet_model import magnet_from_datasheet
    from magcore.domain.steel_curves import SteelBHCurve
    from magcore.fem2d.machines import OutrunnerPMSMParams, build_outrunner_spm_pmsm, star_of_slots_layout

    br = 1.2
    hcb = br / MU0                                                # μ_rec = 1
    magnet = magnet_from_datasheet("lin", "linear", (1.0, 0.0, 0.0), Br=br, Hcb=hcb,
                                   Hk=20.0 * hcb, Hcj=30.0 * hcb, mu_perp=1.0)
    b_top = 100.0                                                 # 100 Тл: насыщения нет в принципе
    steel = SteelBHCurve("lin", "linear mu_r=1000", np.array([0.0, b_top / (1000.0 * MU0)]),
                         np.array([0.0, b_top]))
    g = build_outrunner_spm_pmsm(OutrunnerPMSMParams(mesh_size=0.003))
    return g, magnet, steel, star_of_slots_layout(12, 14)


@pytest.fixture(scope="module")
def linear_machine():
    pytest.importorskip("gmsh")
    return _linear_spm()


def _torque(geometry, magnet, steel, layout, *, i_peak, gamma, turns=7.0, T=20.0):
    from magcore.fem2d.machines.bridge import pmsm_to_problem
    from magcore.fem2d.machines.excitation import winding_current_density
    from magcore.fem2d.model.postproc import torque_arkkio
    from magcore.fem2d.model.problem import solve_problem2d

    p = geometry.params
    jz = winding_current_density(geometry, layout, i_peak=i_peak, gamma_elec=gamma, turns_per_slot=turns)
    sol = solve_problem2d(pmsm_to_problem(geometry, magnet, steel, T=T, j_cells=jz), max_iter=200)
    assert sol.converged
    return torque_arkkio(sol, p.R_s_out, p.R_mag_in, axial_length=p.axial_length)


# ============================================================ линейный неявнополюсный оракул

def test_linear_spm_torque_is_exact_sinusoid_and_finder_hits_closed_form(linear_machine):
    from magcore.fem2d.machines.current_angle import max_torque_gamma_sweep

    g, magnet, steel, layout = linear_machine
    i_pk = 40.0
    # Линейность: поле = поле магнитов + I·(cos γ·X + sin γ·Y), момент квадратичен по полю ⇒ T(γ) —
    # тригонометрический многочлен степени ≤ 2 (5 коэффициентов). Шесть равноотстоящих точек задают его
    # ТОЧНО; седьмая, вне сетки, обязана совпасть с предсказанием — это и есть проверка структуры.
    gs = 2.0 * math.pi * np.arange(6) / 6
    t = np.array([_torque(g, magnet, steel, layout, i_peak=i_pk, gamma=float(x)) for x in gs])
    coef = {k: (2.0 / 6 if k else 1.0 / 6) * np.sum(t * np.exp(-1j * k * gs)) for k in (0, 1, 2)}

    def model(x):
        x = np.asarray(x, dtype=float)
        return (coef[0].real + (coef[1] * np.exp(1j * x)).real + (coef[2] * np.exp(2j * x)).real)

    g7 = 1.234
    assert _torque(g, magnet, steel, layout, i_peak=i_pk, gamma=g7) == pytest.approx(
        float(model(g7)), abs=1e-6 * abs(coef[1]))
    # ротор — тело вращения: момент тока «самого на себя» (вторая гармоника по γ) — на уровне сетки
    assert abs(coef[2]) < 2e-3 * abs(coef[1])
    dense = np.linspace(0.0, 2.0 * math.pi, 400001)
    g_closed = float(dense[np.argmax(model(dense))])

    res = max_torque_gamma_sweep(g, magnet, steel, layout, i_peak=i_pk, turns_per_slot=7.0,
                                 n_angles=12, xtol=1e-5)
    assert abs(angle_difference(res.gamma, g_closed)) < 0.01 * DEG
    assert res.torque == pytest.approx(float(model(g_closed)), rel=1e-6)
    # максимум момента — в 90° эл. от оси +d по определению (потокосцепление магнитов): ±1° — зубцовые
    # гармоники потокосцепления при ОДНОМ положении ротора
    gd = _pm_flux_d_axis(g, magnet, steel, layout)
    assert abs(angle_difference(res.gamma, gd - res.axes.sense * 0.5 * math.pi)) < 1.0 * DEG
    # и геометрическая ось q (МДС обмотки + намагниченность) — та же
    assert abs(res.shift_from_geometric_q) < 1.0 * DEG


@pytest.mark.parametrize("slots,poles", [(12, 14), (12, 10), (36, 40), (9, 8)])
def test_geometric_d_axis_matches_pm_flux_linkage_definition(slots, poles):
    """Ось +d из геометрии (без поля) против определения через потокосцепление магнитов — разные топологии."""
    pytest.importorskip("gmsh")
    from magcore.domain.magnet_model import n42sh_magnet
    from magcore.domain.steel_curves import m270_35a_bh_curve
    from magcore.fem2d.machines import OutrunnerPMSMParams, build_outrunner_spm_pmsm, star_of_slots_layout
    from magcore.fem2d.machines.current_angle import current_angle_axes

    params = OutrunnerPMSMParams(n_slots=slots, n_poles=poles, mesh_size=0.003)
    g = build_outrunner_spm_pmsm(params)
    layout = star_of_slots_layout(slots, poles)
    ax = current_angle_axes(g, layout)
    gd = _pm_flux_d_axis(g, n42sh_magnet((1.0, 0.0, 0.0)), m270_35a_bh_curve(), layout)
    assert abs(angle_difference(ax.gamma_d, gd)) < 1.5 * DEG
    assert abs(angle_difference(ax.gamma_q, ax.gamma_d - ax.sense * 0.5 * math.pi)) < 1e-12


def test_geometric_axes_follow_rotor_rotation():
    """Поворот ротора на α (мех.) поворачивает ось d на p·α (эл.) — ток «едет» с ротором, как в sweep_rotor."""
    pytest.importorskip("gmsh")
    from magcore.fem2d.machines import OutrunnerPMSMParams, build_outrunner_spm_pmsm, star_of_slots_layout
    from magcore.fem2d.machines.current_angle import current_angle_axes

    layout = star_of_slots_layout(12, 14)
    a0 = current_angle_axes(build_outrunner_spm_pmsm(OutrunnerPMSMParams(mesh_size=0.004)), layout)
    alpha = 7.0 * DEG
    a1 = current_angle_axes(build_outrunner_spm_pmsm(
        OutrunnerPMSMParams(mesh_size=0.004, rotor_angle=alpha)), layout)
    assert abs(angle_difference(a1.gamma_d, a0.gamma_d + a0.sense * 7 * alpha)) < 0.5 * DEG


# ============================================================ реальная геометрия статьи + негативные

@pytest.fixture(scope="module")
def paper_machine():
    """Машина статьи: 12/14 (`scenario_paper1.GEOM`), N42SH, сталь 10, 7 витков, сетка 3 мм (быстрая)."""
    pytest.importorskip("gmsh")
    from magcore.domain.magnet_model import n42sh_magnet
    from magcore.domain.steel_curves import steel10_bh_curve
    from magcore.fem2d.machines import OutrunnerPMSMParams, build_outrunner_spm_pmsm, star_of_slots_layout

    g = build_outrunner_spm_pmsm(OutrunnerPMSMParams(n_slots=12, n_poles=14, mesh_size=0.003))
    return g, n42sh_magnet((1.0, 0.0, 0.0)), steel10_bh_curve(), star_of_slots_layout(12, 14)


I_CONT = 41.0          # длительный режим статьи (12 А/мм² при 7 витках)


@pytest.fixture(scope="module")
def paper_max(paper_machine):
    from magcore.fem2d.machines.current_angle import max_torque_gamma_sweep

    g, magnet, steel, layout = paper_machine
    return max_torque_gamma_sweep(g, magnet, steel, layout, i_peak=I_CONT, turns_per_slot=7.0, T=20.0)


def test_paper_machine_axes_and_max_torque(paper_machine, paper_max):
    from magcore.fem2d.machines.scenario import MachineScenario

    g, magnet, steel, layout = paper_machine
    ax = paper_max.axes
    # геометрия 12/14 при rotor_angle = 0: МДС обмотки сдвинута на 30° эл., момент кода — на статоре
    assert ax.sense == 1
    assert abs(angle_difference(ax.gamma_d, 330 * DEG)) < 0.5 * DEG
    assert abs(angle_difference(ax.gamma_q, 240 * DEG)) < 0.5 * DEG
    # найденный максимум момента — у геометрической оси q (насыщение двигает его на градусы, не на десятки)
    assert abs(paper_max.shift_from_geometric_q) < 5 * DEG
    assert paper_max.torque > 0.0
    assert paper_max.torque >= paper_max.torques.max() - 1e-12
    # тот же момент даёт обычный путь сценария (MachineScenario.torque_vs_current_angle)
    sc = MachineScenario(geometry=g, magnet=magnet, steel=steel, layout=layout)
    t_sc = sc.torque_vs_current_angle([paper_max.gamma], i_peak=I_CONT, turns_per_slot=7.0, max_iter=200)[0]
    assert t_sc == pytest.approx(paper_max.torque, rel=1e-6)


def test_negative_old_q_axis_label_is_wrong_on_paper_geometry(paper_machine, paper_max):
    """γ = 90° («ось q, MTPA» в прежних скриптах) — момент ОБРАТНОГО знака и меньше по модулю."""
    g, magnet, steel, layout = paper_machine
    t90 = _torque(g, magnet, steel, layout, i_peak=I_CONT, gamma=0.5 * math.pi)
    assert t90 < 0.0
    assert abs(t90) < 0.9 * paper_max.torque                     # прежняя «рабочая точка» недодаёт ≥10 %
    d_frac, q_frac = paper_max.axes.dq_fractions(0.5 * math.pi)
    assert d_frac == pytest.approx(-0.5, abs=0.02)                # половина тока — размагничивающая
    assert q_frac == pytest.approx(-math.sqrt(3) / 2, abs=0.02)


def _mean_h_op(g, magnet, steel, layout, gamma, i_peak=I_CONT):
    """Средняя по объёму магнита рабочая точка H_op [А/м]: ток по +d поднимает её, по −d — опускает."""
    from magcore.fem2d.machines.bridge import pmsm_to_problem
    from magcore.fem2d.machines.excitation import winding_current_density
    from magcore.fem2d.model import operating_point
    from magcore.fem2d.model.problem import solve_problem2d

    jz = (None if i_peak == 0.0 else
          winding_current_density(g, layout, i_peak=i_peak, gamma_elec=gamma, turns_per_slot=7.0))
    sol = solve_problem2d(pmsm_to_problem(g, magnet, steel, T=20.0, j_cells=jz), max_iter=200)
    assert sol.converged
    return float(operating_point(sol, axial_length=g.params.axial_length).volume_weighted_mean_H_op())


def test_negative_old_worst_case_d_label_is_magnetizing(paper_machine, paper_max):
    """
    γ = 0 («worst-case d, чисто размагничивающий» в прежнем `scenario_paper1.GAMMA_ELEC`) — ток в основном
    НАМАГНИЧИВАЮЩИЙ: средняя рабочая точка магнита ВЫШЕ, чем на холостом ходу. Настоящая ось −d — ниже.
    (Признак оси d — средняя по объёму H_op, а не худшая ячейка: та сидит на кромке магнита, у краевой
    особенности, и её угол зависит от сетки — см. следующий тест.)
    """
    g, magnet, steel, layout = paper_machine
    d_frac, _ = paper_max.axes.dq_fractions(0.0)
    assert d_frac > 0.8                                          # cos 30° ≈ 0,87: ток по +d, а не по −d

    h_nl = _mean_h_op(g, magnet, steel, layout, 0.0, i_peak=0.0)
    h_0 = _mean_h_op(g, magnet, steel, layout, 0.0)
    h_md = _mean_h_op(g, magnet, steel, layout, paper_max.axes.gamma_minus_d)
    h_pd = _mean_h_op(g, magnet, steel, layout, paper_max.axes.gamma_d)
    assert h_0 > h_nl                                            # γ = 0 НАМАГНИЧИВАЕТ
    assert h_md < h_nl < h_pd                                    # оси ±d — по определению
    # γ = 0 — на 30° эл. от +d: подъём рабочей точки ≈ cos 30° от подъёма при чистом +d (линейно по i_d)
    assert (h_0 - h_nl) / (h_pd - h_nl) == pytest.approx(math.cos(30 * DEG), abs=0.08)
    # ось −d, согласованная с найденным максимумом, совпадает с геометрической
    assert abs(angle_difference(paper_max.gamma_minus_d, paper_max.axes.gamma_minus_d)) < 5 * DEG


def test_max_torque_angle_is_not_worst_field_angle(paper_machine, paper_max):
    """
    Угол максимума момента и угол худшей ячейки (`worst_case_gamma_sweep`) — разные величины. Худшая ячейка —
    кромка магнита у краевой особенности, её угол зависит от сетки (здесь, 3 мм, — около 60°; на сетке по
    политике — около 352°) и не совпадает ни с осью −d, ни с осью максимума момента — подменять одно другим
    нельзя.
    """
    from magcore.fem2d.machines import worst_case_gamma_sweep

    g, magnet, steel, layout = paper_machine
    worst, gammas, margins = worst_case_gamma_sweep(g, magnet, steel, layout, i_peak=I_CONT,
                                                    turns_per_slot=7.0, n_angles=12)
    gw = worst.gamma_elec
    assert abs(angle_difference(gw, paper_max.gamma)) >= 90 * DEG
    # при угле максимума момента худшая ячейка нагружена слабее, чем при угле худшей ячейки (по построению)
    k = int(np.argmin(np.abs([angle_difference(x, paper_max.gamma) for x in gammas])))
    assert margins[k] > margins.min()


def test_retention_on_mesh_accepts_both_layouts(paper_machine):
    """Доля r по ячейкам магнита (как у `machine_characteristics`) разворачивается в раскладку сетки."""
    from magcore.fem2d.machines.current_angle import retention_on_mesh
    from magcore.fem2d.machines.pmsm_outrunner import Region

    g = paper_machine[0]
    mag = np.where(g.mask(Region.MAGNET))[0]
    r_mag = np.linspace(0.5, 1.0, mag.size)
    full = retention_on_mesh(g, r_mag)
    assert full.shape == (g.mesh.n_cells,)
    assert np.array_equal(full[mag], r_mag)
    assert np.all(np.delete(full, mag) == 1.0)                   # вне магнита памяти нет
    assert retention_on_mesh(g, full) is not None and np.array_equal(retention_on_mesh(g, full), full)
    assert retention_on_mesh(g, None) is None
    with pytest.raises(ValueError):
        retention_on_mesh(g, np.ones(mag.size + 1))


def test_finder_with_damaged_magnet_layouts_agree_and_torque_drops(paper_machine, paper_max):
    """
    Состояние магнита в любой из двух раскладок даёт один и тот же поиск (до 2026-11-19 раскладка по магниту —
    как её передаёт `performance_paper1` — падала на индексе); повреждённый магнит даёт меньший максимум момента.
    """
    from magcore.fem2d.machines.current_angle import max_torque_gamma_sweep, retention_on_mesh
    from magcore.fem2d.machines.pmsm_outrunner import Region

    g, magnet, steel, layout = paper_machine
    n_mag = int(np.count_nonzero(g.mask(Region.MAGNET)))
    r_mag = np.full(n_mag, 0.9)
    kw = dict(i_peak=I_CONT, turns_per_slot=7.0, T=20.0, n_angles=8, xtol=0.0)
    a = max_torque_gamma_sweep(g, magnet, steel, layout, retention=r_mag, **kw)
    b = max_torque_gamma_sweep(g, magnet, steel, layout, retention=retention_on_mesh(g, r_mag), **kw)
    assert np.array_equal(a.torques, b.torques)
    assert a.gamma == b.gamma
    assert 0.0 < a.torque < paper_max.torque                     # 10 % ремнантности сняты — момента меньше


def test_finder_rejects_zero_current(paper_machine):
    from magcore.fem2d.machines.current_angle import max_torque_gamma_sweep

    g, magnet, steel, layout = paper_machine
    with pytest.raises(ValueError):
        max_torque_gamma_sweep(g, magnet, steel, layout, i_peak=0.0, turns_per_slot=7.0)
