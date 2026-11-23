import math

import numpy as np
import pytest
from scipy.optimize import brentq

from magcore.constants import MU0
from magcore.domain.magnet_model import (
    NDFEB_SINTERED_RESISTIVITY,
    SM2CO17_RESISTIVITY,
    MagnetResistivity,
    excel_reference_magnet,
    ks25dts240_magnet,
    n35_magnet,
    n42sh_magnet,
    sm2co17_magnet,
)
from magcore.domain.steel_curves import SteelBHCurve
from magcore.fem2d.coupled_transient import solve_coupled_magneto_thermal_transient
from magcore.fem2d.losses import copper_loss_density
from magcore.fem2d.machines.core_loss_feedback import (
    CoreLossFeedback,
    CoreLossTriggers,
    magnet_channel_sensitivity,
    remanence_factor,
    rescale_magnet_channel,
)
from magcore.fem2d.machines.magnet_loss import (
    magnet_eddy_channels,
    magnet_rotor_loss_channels,
    magnet_rotor_loss_density,
    magnet_segment_width,
    minimal_rotor_sweep,
    rotor_side_cells,
)
from magcore.fem2d.machines.pmsm_outrunner import OutrunnerPMSMParams, build_outrunner_spm_pmsm
from magcore.fem2d.machines.rotor_sweep import RotorDamage
from magcore.fem2d.mesh_generators import build_structured_rectangle_tri_mesh
from magcore.fem2d.spaces import LagrangeP1Space2D

# Л-32: потери ядра следят за состоянием магнита («магнит ослаб — он же меньше греется»). ОРАКУЛЫ:
#   (1) σ(T) — ровно опубликованные прямые (Ruoho 2010 для NdFeB; Brooks 2024, табл. 5 — для Sm2Co17);
#   (2) ТОЧНЫЙ ПРЕДЕЛ дешёвого пересчёта: линейная сталь, холостой ход, однородное состояние ⇒ поле в магните
#       пропорционально ремнантности r·B_r(T), и пересчёт канала магнита обязан совпасть с ПОЛНЫМ свипом при новом
#       состоянии до округления; там же — что поячеечная T сворачивается в множитель ремнантности без потерь;
#   (3) САМОСОГЛАСОВАННЫЙ СТАЦИОНАР (уровень 3): с T-зависимым источником магнита связка выходит ровно на корень
#       скалярного баланса ∫q(T*) = h·P·(T* − T_amb) (тело почти изотермично);
#   (4) крючок связки получает ПРИНЯТОЕ состояние шага, источник шага n → n+1 — q(T^n, r^n), баланс энергии точен;
#   (5) производная канала — против конечной разности; триггеры полного пересчёта — на своих порогах.
# НЕГАТИВНЫЕ: замороженная карта (как до 2026-11-19) и план «(r/r₀)²·σ» без обратимого B_r(T) ошибаются измеримо в
# тех же случаях, где новое поведение точно.


def _linear_steel(mu_r=1000.0):
    """Ненасыщающаяся сталь: B = μ₀μ_r·H до 125 Тл — поле линейно по источнику, Ньютон решает за шаг."""
    H1 = 1.0e5
    return SteelBHCurve("linear", "linear steel", np.array([0.0, H1]), np.array([0.0, MU0 * mu_r * H1]))


# ---------------------------------------------------------------- (1) σ(T) по источникам

def test_resistivity_reproduces_the_published_lines():
    nd = NDFEB_SINTERED_RESISTIVITY            # Ruoho: ρ⊥ = 1,25 + 0,92·10⁻³·T мкОм·м
    assert nd.resistivity(20.0) == pytest.approx(1.2684e-6, rel=1e-12)
    assert nd.resistivity(150.0) == pytest.approx(1.388e-6, rel=1e-12)
    sm = SM2CO17_RESISTIVITY                   # Brooks, табл. 5, магнит B, намагн., ⊥: «расчётное при 30 °C» 77,068
    assert sm.resistivity(30.0) == pytest.approx(77.068e-8, rel=1e-12)
    # α_ρ при 20 °C: 0,073 %/K у NdFeB, 0,177 %/K у Sm2Co17 (втрое выше прежней подстановки 0,05 %/K)
    assert -nd.dlog_conductivity_dT(20.0) == pytest.approx(0.92e-3 / 1.2684, rel=1e-12)
    assert -sm.dlog_conductivity_dT(20.0) == pytest.approx(0.134 / 75.728, rel=1e-12)
    assert sm.conductivity_ratio(150.0, 20.0) == pytest.approx(75.728 / 93.148, rel=1e-12)
    assert nd.in_data_range([20.0, 150.0]) and not nd.in_data_range(160.0)
    # пресеты несут модель своего материала; закон B(H,T) от неё не зависит
    for f, r in ((n42sh_magnet, nd), (n35_magnet, nd), (sm2co17_magnet, sm), (ks25dts240_magnet, sm)):
        assert f((1.0, 0.0, 0.0)).resistivity is r
    assert excel_reference_magnet((1.0, 0.0, 0.0)).resistivity is None
    with pytest.raises(ValueError):
        MagnetResistivity(rho_0C=-1e-6, drho_dT=0.0, T_data_min=0.0, T_data_max=100.0, source="x")
    with pytest.raises(ValueError):
        nd.resistivity(-1.0e4)                 # ρ ≤ 0 далеко за данными — вне модели, не «отрицательная σ»


def test_remanence_factor_is_the_magnet_model_br():
    m = n42sh_magnet((1.0, 0.0, 0.0))
    T = np.array([-20.0, 20.0, 87.5, 150.0])
    assert np.allclose(remanence_factor(m, T) * m.Br0, [m.Br(t) for t in T], rtol=1e-14, atol=0.0)


# ---------------------------------------------------------------- (2) точный предел пересчёта

@pytest.fixture(scope="module")
def linear_loaded_sweeps():
    # Линейная сталь, рабочий ток (реакция якоря), однородное состояние: поле — сумма поля магнита ∝ r·B_r(T) и поля
    # тока, и разложение вихревых по источнику обязано быть ТОЧНЫМ.
    p = OutrunnerPMSMParams(n_slots=12, n_poles=14, mesh_size=0.006)
    m, steel = n42sh_magnet((1.0, 0.0, 0.0)), _linear_steel()
    geo = build_outrunner_spm_pmsm(p)
    mag, _ = rotor_side_cells(geo)
    res = m.resistivity
    span, n_rot = minimal_rotor_sweep(p, loaded=True, positions_per_tooth_pitch=3)      # Л-34: период обмотки
    kw = dict(speed_rpm=7000.0, magnet_seg_width=magnet_segment_width(p, 1), i_peak=40.0, gamma_elec=0.0,
              turns_per_slot=20.0, mech_span=span, n_positions=n_rot)
    T1, T2, r2 = 20.0, 120.0, 0.8
    q1, _, ch1 = magnet_rotor_loss_channels(p, m, steel, T=T1, sigma_pm=float(res.conductivity(T1)), **kw)
    q2, _ = magnet_rotor_loss_density(p, m, steel, T=T2, sigma_pm=float(res.conductivity(T2)),
                                      damage=RotorDamage(geo, np.full(mag.size, r2)), **kw)
    # та же ремнантность r·B_r(T2), но свип при T1 и множителем по ячейкам — как в полном пересчёте связки
    fold = r2 * float(remanence_factor(m, T2)) / float(remanence_factor(m, T1))
    q3, _ = magnet_rotor_loss_density(p, m, steel, T=T1, sigma_pm=float(res.conductivity(T2)),
                                      damage=RotorDamage(geo, np.full(mag.size, fold)), **kw)
    return dict(m=m, res=res, mag=mag, T1=T1, T2=T2, r2=r2, q1=q1, ch1=ch1, q2=q2, q3=q3)


def test_cheap_rescale_equals_full_recompute_in_the_linear_limit_under_load(linear_loaded_sweeps):
    d = linear_loaded_sweeps
    mag, q1, q2 = d["mag"], d["q1"], d["q2"]
    q_mm, q_mi, q_ii = d["ch1"]
    assert np.all(q2[mag] > 0.0)
    assert np.max(np.abs(q_mm + q_mi + q_ii - q1[mag])) <= 1e-12 * q1[mag].max()   # каналы складываются в карту
    assert q_ii.sum() > 0.05 * q1[mag].sum()                     # пульсация тока заметна — случай не вырожден
    pred = rescale_magnet_channel(d["ch1"], d["T2"], d["r2"], magnet=d["m"], resistivity=d["res"],
                                  sigma_T=d["T1"], flux_ref=float(remanence_factor(d["m"], d["T1"])))
    assert np.max(np.abs(pred / q2[mag] - 1.0)) < 1e-9
    # поячеечная T в полном пересчёте сворачивается в множитель ремнантности ТОЧНО (вся карта, не только магнит)
    assert np.max(np.abs(d["q3"] - q2)) <= 1e-12 * q2.max()


def test_frozen_map_and_narrower_rescales_are_measurably_wrong(linear_loaded_sweeps):
    # НЕГАТИВНЫЕ — в том же точном пределе, где новый пересчёт точен до 1e-9 (порог «измеримо» — 1 %):
    #  (1) замороженная карта (как до 2026-11-19) завышает вихревые магнита (замер: +59 %);
    #  (2) «(r/r₀)²·σ(T)/σ(T₀)» без обратимого B_r(T) и без разделения по источнику (−5 %: две ошибки частично
    #      гасят друг друга — случайно, на другой машине и режиме иначе);
    #  (3) с B_r(T), но без разделения: масштабирует и пульсацию тока, которая от магнита не зависит (−26 %).
    d = linear_loaded_sweeps
    m, res, mag, q1, q2 = d["m"], d["res"], d["mag"], d["q1"], d["q2"]
    true = q2[mag].sum()
    sig = float(res.conductivity_ratio(d["T2"], d["T1"]))
    phi = d["r2"] * float(remanence_factor(m, d["T2"]) / remanence_factor(m, d["T1"]))
    frozen = q1[mag].sum() / true - 1.0
    plan = sig * d["r2"] ** 2 * q1[mag].sum() / true - 1.0
    whole = sig * phi ** 2 * q1[mag].sum() / true - 1.0
    assert frozen > 0.01
    assert abs(plan) > 0.01
    assert whole < -0.01
    rescaled = rescale_magnet_channel(d["ch1"], d["T2"], d["r2"], magnet=m, resistivity=res, sigma_T=d["T1"],
                                      flux_ref=float(remanence_factor(m, d["T1"]))).sum() / true - 1.0
    assert abs(rescaled) < 1e-9


# ---------------------------------------------------------------- (3), (4) связка с источником магнита

def _segment(nx=16, ny=12):
    mesh = build_structured_rectangle_tri_mesh(nx, ny, x0=0.0, x1=0.06, y0=0.0, y1=0.04)
    space = LagrangeP1Space2D(mesh)
    cent = np.array([mesh.cell_vertices(c).mean(axis=0) for c in range(mesh.n_cells)])
    magnet_mask = ((cent[:, 0] >= 0.020) & (cent[:, 0] <= 0.030)
                   & (cent[:, 1] >= 0.012) & (cent[:, 1] <= 0.028))
    copper_mask = ((cent[:, 0] >= 0.030) & (cent[:, 0] <= 0.040)
                   & (cent[:, 1] >= 0.012) & (cent[:, 1] <= 0.028))
    areas = np.array([mesh.cell_area(c) for c in range(mesh.n_cells)])
    return space, magnet_mask, copper_mask, areas


def test_self_consistent_steady_state_with_magnet_feedback_matches_scalar_balance():
    # (3) Тело почти изотермично (k огромна, Bi ~ 1e-5): стационар связки — корень
    #   Σ_c a_c·q0·σ(T)/σ(T_amb)·[b(T)/b(T_amb)]² = h·P·(T − T_amb),
    # P — периметр (условие Робена на всей границе). Замороженный источник даёт T_amb + q0·A/(h·P) — на 10+ K выше.
    space, magnet_mask, _, areas = _segment()
    magnet = n42sh_magnet((1.0, 0.0, 0.0))
    res = magnet.resistivity
    nc = magnet_mask.size
    nu = np.ones(nc)
    nu[magnet_mask] = 1.0 / magnet.mu_rec
    q0, h, T_amb = 2.0e6, 25.0, 20.0
    idx = np.where(magnet_mask)[0]
    fb = CoreLossFeedback(np.where(magnet_mask, q0, 0.0), magnet=magnet, magnet_cells=idx, cell_areas=areas,
                          resistivity=res, sigma_T=T_amb, T_ref=T_amb)
    run = solve_coupled_magneto_thermal_transient(
        space, k_cells=1.0e5, capacity_cells=1.0e6, h=h, T_amb=T_amb, dt=60.0, n_steps=600, steady_tol=1e-9,
        magnet=magnet, magnet_mask=magnet_mask, nu_init=nu, magnet_state_loss=fb,
    )
    A_mag, P = areas[idx].sum(), 2.0 * (0.06 + 0.04)
    b0 = float(remanence_factor(magnet, T_amb))

    def balance(T):
        return (q0 * A_mag * float(res.conductivity_ratio(T, T_amb)) * (float(remanence_factor(magnet, T)) / b0) ** 2
                - h * P * (T - T_amb))

    T_star = brentq(balance, T_amb, T_amb + 200.0)
    assert run.stop_reason.startswith("установившийся")
    assert np.all(run.retention_min == 1.0)                 # колено не задето: меняется только обратимая часть
    assert run.T_magnet[-1] == pytest.approx(T_star, abs=2e-3)
    assert not fb.sigma_extrapolated                         # 20…~70 °C — внутри данных Ruoho (−40…150 °C)
    # НЕГАТИВНЫЙ — прежний путь, а не формула: карта ядра замороженным `extra_loss` (ровно как замыкание `_extra`
    # в `run_machine_thermal_demag` до 2026-11-19) выводит связку на T_amb + q0·A/(h·P) — на 10+ K выше оракула.
    q_frozen = np.where(magnet_mask, q0, 0.0)
    old = solve_coupled_magneto_thermal_transient(
        space, k_cells=1.0e5, capacity_cells=1.0e6, h=h, T_amb=T_amb, dt=60.0, n_steps=600, steady_tol=1e-9,
        magnet=magnet, magnet_mask=magnet_mask, nu_init=nu, extra_loss=lambda Tc, em: q_frozen,
    )
    T_frozen = T_amb + q0 * A_mag / (h * P)
    assert old.stop_reason.startswith("установившийся")
    assert old.T_magnet[-1] == pytest.approx(T_frozen, abs=2e-3)
    assert old.T_magnet[-1] - T_star > 10.0


class _Recorder:
    """Обёртка источника: запоминает, с каким состоянием связка его вызывала."""

    def __init__(self, inner):
        self.inner, self.T, self.r = inner, [], []

    def __call__(self, T_cells, state):
        self.T.append(np.asarray(T_cells, dtype=float).copy())
        self.r.append(state.retention.copy())
        return self.inner(T_cells, state)


def test_hook_gets_the_accepted_state_and_the_step_source_is_q_of_that_state():
    # (4) Источник шага n → n+1 — q(T^n, r^n) по принятому магниту шага n (уровень 2, §8 постановки), то есть
    # loss_power[n+1] = ∫[ρ_cu(T^n)J² + q_pm(T^n, r^n)]: проверяется ДО ОКРУГЛЕНИЯ, на прогоне с повреждением.
    space, magnet_mask, copper_mask, areas = _segment()
    magnet = n42sh_magnet((1.0, 0.0, 0.0))
    nc = magnet_mask.size
    nu = np.ones(nc)
    nu[magnet_mask] = 1.0 / magnet.mu_rec
    k = np.where(copper_mask, 400.0, np.where(magnet_mask, 9.0, 1.0))
    cap = np.where(copper_mask, 3.45e6, np.where(magnet_mask, 3.0e6, 1.2e6))
    idx = np.where(magnet_mask)[0]
    fb = CoreLossFeedback(np.where(magnet_mask, 3.0e5, 0.0), magnet=magnet, magnet_cells=idx, cell_areas=areas,
                          resistivity=magnet.resistivity, sigma_T=20.0, T_ref=20.0)
    rec = _Recorder(fb)
    j = np.where(copper_mask, 1.6e7, 0.0)
    dt = 10.0
    run = solve_coupled_magneto_thermal_transient(
        space, k_cells=k, capacity_cells=cap, h=25.0, T_amb=20.0, dt=dt, n_steps=30, j_cells=j,
        magnet=magnet, magnet_mask=magnet_mask, nu_init=nu, magnet_state_loss=rec,
    )
    n = run.times.size
    assert len(rec.r) == n - 1 or len(rec.r) == n           # последний источник считается, если шаг не стоп
    assert run.retention_mean[-1] < 0.99                    # повреждение было — r действительно менялась
    for i in range(n - 1):
        assert rec.r[i].min() == run.retention_min[i]        # то же состояние, что в записи i истории
        q = copper_loss_density(j, rec.T[i])
        q[idx] += fb.magnet_channel(rec.T[i][idx], rec.r[i])
        assert run.loss_power[i + 1] == pytest.approx(float((q * areas).sum()), rel=1e-13)
    resid = np.diff(run.stored_energy) / dt - (run.loss_power[1:] - run.outflow[1:])
    assert np.max(np.abs(resid)) < 1e-9 * run.loss_power.max()


def test_magnet_state_loss_requires_a_magnet():
    space, magnet_mask, _, areas = _segment()
    m = n42sh_magnet((1.0, 0.0, 0.0))
    fb = CoreLossFeedback(np.zeros(magnet_mask.size), magnet=m, magnet_cells=np.where(magnet_mask)[0],
                          cell_areas=areas, resistivity=m.resistivity, sigma_T=20.0, T_ref=20.0)
    with pytest.raises(ValueError):
        solve_coupled_magneto_thermal_transient(space, k_cells=1.0, capacity_cells=1.0, h=10.0, T_amb=20.0,
                                                dt=1.0, n_steps=1, magnet_state_loss=fb)


# ---------------------------------------------------------------- (5) производная и триггеры

def test_source_split_of_magnet_eddy_is_an_exact_quadratic_identity():
    # F — формула вихревых по волне; F(φ·B_m + D) = φ²·q_mm + φ·q_mi + q_ii для ЛЮБЫХ волн и φ (квадратичная форма).
    rng = np.random.default_rng(7)
    N, P = 24, 5
    B_m = rng.normal(size=(N, P, 2)) * 0.05
    D = rng.normal(size=(N, P, 2)) * 0.02
    kw = dict(freq=1400.0, sigma=0.8e6, seg_width=4.0e-3)
    idx = np.arange(P)
    q_mm, q_mi, q_ii = magnet_eddy_channels(B_m + D, B_m, idx, P, **kw)
    from magcore.fem2d.machines.magnet_loss import magnet_eddy_loss_density_from_waveform as F
    for phi in (0.0, 0.37, 1.0, 1.6):
        assert np.allclose(F(phi * B_m + D, idx, P, **kw), phi * phi * q_mm + phi * q_mi + q_ii, rtol=1e-12, atol=0.0)
    # синфазные одна гармоника: перекрёстный член = 2·√(q_mm·q_ii); ортогональные гармоники — ноль
    th = 2.0 * math.pi * np.arange(64) / 64
    a = np.zeros((64, 1, 2))
    c = np.zeros((64, 1, 2))
    a[:, 0, 0], c[:, 0, 0] = 0.05 * np.sin(3 * th), 0.02 * np.sin(3 * th)
    mm, mi, ii = magnet_eddy_channels(a + c, a, np.array([0]), 1, **kw)
    assert mi[0] == pytest.approx(2.0 * math.sqrt(mm[0] * ii[0]), rel=1e-12)
    c[:, 0, 0] = 0.02 * np.sin(5 * th)
    mm, mi, ii = magnet_eddy_channels(a + c, a, np.array([0]), 1, **kw)
    assert abs(mi[0]) < 1e-12 * mm[0]


@pytest.mark.parametrize("material", [n42sh_magnet, sm2co17_magnet])
def test_sensitivity_is_the_derivative_of_the_rescaled_channel(material):
    # ∂q/∂T при неизменной r против центральной разности самого пересчёта (обратимые члены σ(T) и B_r(T)); ≤ 0,
    # пока ослабление магнита уменьшает пульсацию (здесь каналы положительны).
    m = material((1.0, 0.0, 0.0))
    res = m.resistivity
    T = np.array([25.0, 60.0, 110.0, 140.0])
    r = np.array([1.0, 0.97, 0.9, 0.8])
    ch = (np.array([1.0e5, 2.0e5, 3.0e5, 4.0e5]), np.array([3.0e4, 1.0e4, 2.0e4, 5.0e3]),
          np.array([2.0e4, 4.0e4, 1.0e4, 3.0e4]))
    kw = dict(magnet=m, resistivity=res, sigma_T=40.0, flux_ref=0.95)
    s = magnet_channel_sensitivity(ch, T, r, **kw)
    dT = 1e-3
    fd = (rescale_magnet_channel(ch, T + dT, r, **kw) - rescale_magnet_channel(ch, T - dT, r, **kw)) / (2 * dT)
    assert np.allclose(s, fd, rtol=1e-7, atol=0.0)
    assert np.all(s < 0.0)                                      # магнит греется меньше с нагревом


def test_retention_term_only_where_the_magnet_is_on_its_major_curve():
    # Необратимый член (по запросу) — только в ячейках на главной кривой (r = r_now < 1) и только ≤ 0; над коленом
    # и на линии возврата (r < r_now: повреждение из прошлого) он ноль.
    m = n42sh_magnet((1.0, 0.0, 0.0))
    T = np.full(3, 120.0)
    H_knee = m.knee_field(120.0)
    H = np.array([0.5 * H_knee, 1.05 * H_knee, 1.05 * H_knee])
    r_now = float(m.retention_now(H[1], 120.0))
    assert r_now < 1.0
    r = np.array([1.0, r_now, 0.5 * r_now])                    # над коленом | на главной кривой | на линии возврата
    q = np.full(3, 1.0e5)
    kw = dict(magnet=m, resistivity=m.resistivity, sigma_T=120.0, flux_ref=r * remanence_factor(m, T))
    base = magnet_channel_sensitivity(q, T, r, **kw)
    full = magnet_channel_sensitivity(q, T, r, H_par=H, include_retention_term=True, **kw)
    extra = full - base
    assert extra[0] == 0.0 and extra[2] == 0.0
    assert extra[1] < 0.0


class _FakeState:
    def __init__(self, idx, r, margins):
        self.idx, self.retention, self._m = idx, np.asarray(r, dtype=float), np.asarray(margins, dtype=float)
        self.H_par = np.zeros(idx.size)

    def margins(self):
        return self._m


def test_triggers_fire_at_their_thresholds_and_reset_the_reference():
    m = n42sh_magnet((1.0, 0.0, 0.0))
    nc, idx = 6, np.array([0, 1, 2, 3])
    areas = np.ones(nc)
    calls = []

    def recompute(T_mag, r):
        calls.append((T_mag.copy(), r.copy()))
        q = np.full(nc, 7.0)
        q[idx] = 1.0e5 * r ** 2
        return q

    q_core = np.array([1.0e5, 1.0e5, 1.0e5, 1.0e5, 5.0, 5.0])
    fb = CoreLossFeedback(q_core, magnet=m, magnet_cells=idx, cell_areas=areas, resistivity=m.resistivity,
                          sigma_T=60.0, T_ref=60.0, recompute=recompute)
    T = np.full(nc, 60.0)
    ok = np.ones(idx.size)                                       # маржа > 0 — над коленом
    q = fb(T, _FakeState(idx, np.ones(4), ok))
    assert fb.n_refreshes == 0 and np.array_equal(q, q_core)     # опорное состояние — карта как есть
    fb(T, _FakeState(idx, [1.0, 1.0, 1.0, 0.925], ok))           # Δr̄ = 0,01875 < 2 %
    assert fb.n_refreshes == 0
    T2 = T.copy()
    T2[idx] = 74.9
    fb(T2, _FakeState(idx, np.ones(4), ok))                      # ΔT = 14,9 K
    assert fb.n_refreshes == 0
    fb(T, _FakeState(idx, np.ones(4), [-1.0, 1.0, 1.0, 1.0]))    # +25 % площади за коленом
    assert fb.n_refreshes == 1 and fb.refresh_log[-1]["reason"].startswith("Δколено")
    T3 = T.copy()
    T3[idx] = 75.1
    q = fb(T3, _FakeState(idx, np.ones(4), [-1.0, 1.0, 1.0, 1.0]))  # ΔT = 15,1 K от НОВОЙ опоры
    assert fb.n_refreshes == 2 and fb.refresh_log[-1]["reason"].startswith("ΔT")
    # после пересчёта: прочие каналы — из новой карты, канал магнита — она же ×σ(T)/σ(sigma_T) (поток — опорный)
    assert np.array_equal(q[4:], [7.0, 7.0])
    assert np.allclose(q[idx], 1.0e5 * float(m.resistivity.conductivity_ratio(75.1, 60.0)), rtol=1e-14)
    q = fb(T3, _FakeState(idx, [0.97, 0.97, 0.97, 0.97], [-1.0, 1.0, 1.0, 1.0]))   # Δr̄ = 3 %
    assert fb.n_refreshes == 3 and fb.refresh_log[-1]["reason"].startswith("Δr̄")
    assert np.allclose(calls[-1][1], 0.97) and np.allclose(calls[-1][0], 75.1)
    with pytest.raises(ValueError):
        CoreLossTriggers(d_temperature=-1.0)


def test_sigma_status_flags_temperatures_outside_the_source_data():
    # σ(T) Sm₂Co₁₇ измерена от 25 до 200 °C (Brooks 2024): 60 °C — данные, 20 °C — продолжение прямой. Флаг — по всем
    # вызовам, как статус «экстраполяция» у B(H,T): выход хоть раз остаётся в итоге.
    m = sm2co17_magnet((1.0, 0.0, 0.0))
    idx = np.array([0, 1])
    fb = CoreLossFeedback(np.array([1.0e5, 1.0e5, 0.0]), magnet=m, magnet_cells=idx, cell_areas=np.ones(3),
                          resistivity=m.resistivity, sigma_T=60.0, T_ref=60.0)
    ok = np.ones(2)
    assert not fb.sigma_extrapolated                             # ещё не вызывался
    fb(np.full(3, 60.0), _FakeState(idx, np.ones(2), ok))
    assert not fb.sigma_extrapolated
    fb(np.full(3, 20.0), _FakeState(idx, np.ones(2), ok))
    assert fb.sigma_extrapolated
    fb(np.full(3, 60.0), _FakeState(idx, np.ones(2), ok))
    assert fb.sigma_extrapolated and fb.T_seen == (20.0, 60.0)


def _machine(mesh=0.006, magnet=None):
    from magcore.domain.steel_curves import m270_35a_bh_curve
    from magcore.fem2d.machines.scenario import machine_scenario
    p = OutrunnerPMSMParams(n_slots=12, n_poles=14, mesh_size=mesh)
    return p, machine_scenario(p, magnet or n42sh_magnet((1.0, 0.0, 0.0)), m270_35a_bh_curve())


def test_machine_run_refreshes_the_core_map_at_the_actual_magnet_state():
    # Сквозной путь `run_machine_thermal_demag(core_losses=True)`: карта ядра с каналами, полный пересчёт по
    # триггеру при фактическом состоянии (повреждение в роторной системе, поячеечная T — множителем), источник шага
    # из обновлённой опоры, баланс энергии точен. Нулевые пороги — пересчёт при любом изменении состояния.
    from magcore.fem2d.machines.thermal_scenario import run_machine_thermal_demag

    p, sc = _machine()
    m = sc.magnet
    span, n_rot = minimal_rotor_sweep(p, loaded=True, positions_per_tooth_pitch=3)
    dt = 2.0
    res = run_machine_thermal_demag(
        sc, i_peak=40.0, turns_per_slot=20.0, gamma_elec=0.0, slot_fill=0.45, h=20.0, h_in=800.0, T_frame=60.0,
        T_amb=60.0, T0=60.0, dt=dt, n_steps=1, max_substeps=8, core_losses=True, speed_rpm=7000.0,
        sigma_pm=float(m.resistivity.conductivity(60.0)), magnet_seg_width=magnet_segment_width(p, 1),
        loss_mech_span=span, loss_n_positions=4, loss_rotor_n_positions=n_rot,
        core_loss_triggers=CoreLossTriggers(d_retention=0.0, d_temperature=0.0, d_knee_fraction=0.0),
    )
    fb = res.core_loss
    assert fb is not None and fb.n_calls == 2                    # источник шага 0 и шага 1
    assert fb.n_refreshes == 1 and fb.refresh_log[0]["call"] == 2  # опора t₀ точна; после шага — пересчёт
    assert np.array_equal(fb.T_ref, fb.last_T)
    assert np.allclose(fb.flux_ref, fb.last_retention * remanence_factor(m, fb.last_T), rtol=1e-15)
    assert np.all(fb.channels[0] > 0.0) and fb.channels[2].sum() > 0.0     # под током есть и канал тока
    log = fb.refresh_log[0]
    assert log["pm_rescaled"] == pytest.approx(log["pm_full"], rel=1e-3)  # за шаг 2 с дешёвый ≈ полный
    tr = res.transient
    resid = np.diff(tr.stored_energy) / dt - (tr.loss_power[1:] - tr.outflow[1:])
    assert np.max(np.abs(resid)) < 1e-9 * tr.loss_power.max()


@pytest.mark.slow
def test_library_auto_core_losses_follow_the_magnet_state():
    # Тот же источник на пути библиотеки (`library.run_thermal_demag(auto_core_losses=True)`), где σ материалов задана
    # при 20 °C (`magnet_sigma_20`). Точная проверка t₀ (T = T_amb = 60 °C, r = 1, φ = 1): от прежней замороженной карты
    # (`core_loss_feedback=False`) источник отличается РОВНО на (σ(60)/σ(20) − 1)·∫q_магнита — канал магнита пересчитан
    # на свою температуру, прочее то же. Нулевые пороги — полный пересчёт библиотеки (`compute_core_losses` с `damage`)
    # по фактическому состоянию после шага: он сходится с дешёвым пересчётом, баланс энергии точен.
    from magcore.fem2d.machines.catalog import outrunner_pmsm_uav
    from magcore.fem2d.machines.library import run_thermal_demag

    d = outrunner_pmsm_uav(mesh_size=6.0e-3, critical_mesh=False)
    m = d.materials.magnet
    dt = 0.5
    common = dict(i_peak=40.0, h_out=50.0, T_amb=60.0, T0=60.0, dt=dt, n_steps=1, T_cap=200.0,
                  auto_core_losses=True, speed_rpm=7000.0)
    frozen = run_thermal_demag(d, core_loss_feedback=False, **common)
    live = run_thermal_demag(d, core_loss_triggers=CoreLossTriggers(0.0, 0.0, 0.0), **common)
    assert frozen.core_loss is None and live.core_loss is not None
    fb = live.core_loss
    assert fb.n_refreshes == 1 and fb.refresh_log[0]["call"] == 2   # t₀ — в опоре (пороги строгие), после шага — пересчёт
    log = fb.refresh_log[0]
    ratio = float(m.resistivity.conductivity_ratio(60.0, 20.0))
    assert ratio < 1.0
    expect = (ratio - 1.0) * log["pm_ref_before"]                # ∫ вихревых магнита исходной карты при σ(20 °C)
    got = float(live.transient.loss_power[0] - frozen.transient.loss_power[0])
    assert got == pytest.approx(expect, rel=1e-9)
    assert expect < -1e-3 * float(frozen.transient.loss_power[0])   # разница не теряется в округлении
    # полный пересчёт по фактическому состоянию против дешёвого: за 0,5 с состояние почти не сдвинулось
    assert log["pm_rescaled"] == pytest.approx(log["pm_full"], rel=1e-3)
    assert np.array_equal(fb.T_ref, fb.last_T)
    tr = live.transient
    resid = np.diff(tr.stored_energy) / dt - (tr.loss_power[1:] - tr.outflow[1:])
    assert np.max(np.abs(resid)) < 1e-9 * tr.loss_power.max()


def test_core_losses_without_a_conductivity_model_are_refused_before_any_sweep():
    # Магнит без σ(T): молча заморозить σ нельзя (Л-32) — отказ сразу, до дорогих свипов.
    from magcore.fem2d.machines.thermal_scenario import run_machine_thermal_demag

    p, sc = _machine(magnet=excel_reference_magnet((1.0, 0.0, 0.0)))
    with pytest.raises(ValueError, match="σ\\(T\\)"):
        run_machine_thermal_demag(sc, i_peak=10.0, turns_per_slot=20.0, h=20.0, dt=1.0, n_steps=1,
                                  core_losses=True, speed_rpm=7000.0, sigma_pm=0.8e6,
                                  magnet_seg_width=magnet_segment_width(p, 1))


def test_machine_runaway_margin_grows_with_the_negative_magnet_channel():
    # Канал магнита — отрицательная обратная связь: добавленный к меди, он запас только увеличивает; нулевой —
    # не меняет (прежний порог по одной меди; ARPACK стартует со случайного вектора — до 1e-10, не бит в бит).
    from magcore.domain.steel_curves import m270_35a_bh_curve
    from magcore.fem2d.machines.pmsm_outrunner import Region
    from magcore.fem2d.machines.scenario import machine_scenario
    from magcore.fem2d.machines.thermal_scenario import machine_runaway_margin

    sc = machine_scenario(OutrunnerPMSMParams(n_slots=12, n_poles=14, mesh_size=0.005),
                          n42sh_magnet((1.0, 0.0, 0.0)), m270_35a_bh_curve())
    kw = dict(i_peak=60.0, turns_per_slot=20.0, h=20.0, h_in=800.0)
    lam_cu = machine_runaway_margin(sc, **kw)
    nc = sc.geometry.mesh.n_cells
    assert machine_runaway_margin(sc, magnet_loss_sensitivity=np.zeros(nc), **kw) == pytest.approx(lam_cu, rel=1e-10)
    s_pm = np.where(sc.geometry.region == int(Region.MAGNET), -2.0e4, 0.0)
    assert machine_runaway_margin(sc, magnet_loss_sensitivity=s_pm, **kw) > lam_cu
