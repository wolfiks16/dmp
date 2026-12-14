from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

import numpy as np

from magcore.constants import MU0
from magcore.fem2d.coupled_transient import (
    CoupledTransientResult,
    solve_coupled_magneto_thermal_transient,
)
from magcore.fem2d.losses import copper_loss_density, copper_loss_sensitivity
from magcore.fem2d.machines.core_loss_feedback import CoreLossFeedback, CoreLossTriggers, remanence_factor
from magcore.fem2d.machines.excitation import slot_areas, winding_current_density
from magcore.fem2d.machines.iron_loss import stator_iron_loss_density
from magcore.fem2d.machines.magnet_loss import magnet_rotor_loss_channels, magnet_rotor_loss_density
from magcore.fem2d.machines.pmsm_outrunner import REGION_NAMES, MachineGeometry, OutrunnerPMSMParams, Region
from magcore.fem2d.machines.rotor_sweep import RotorDamage
from magcore.fem2d.machines.scenario import MachineScenario
from magcore.fem2d.machines.bridge import pmsm_to_problem
from magcore.fem2d.machines.static_solver import machine_reluctivity
from magcore.fem2d.model.problem import _reluctivity_newton
from magcore.fem2d.runaway import runaway_margin
from magcore.fem2d.spaces import LagrangeP1Space2D
from magcore.fem2d.thermal import assemble_robin_multi, classify_boundary_edges

# S3, инкремент 4: сценарий «ТЕПЛОВАЯ СТОЙКОСТЬ МАГНИТА» на РЕАЛЬНОЙ машине.
# Переносит верифицированную на сегменте связку (coupled_transient) на сечение outrunner PMSM
# и доводит результат до ИНЖЕНЕРНОГО итога: на сколько просела способность машины создавать
# момент из-за НЕОБРАТИМОЙ потери ремнантности, накопленной вдоль траектории нагрева.
#
# ДВА РАЗНЫХ ТОКА (принципиально, легко ошибиться):
#   * магнитостатика — МГНОВЕННЫЙ ток при заданном угле γ (худший случай реакции якоря;
#     именно он определяет, куда уедет рабочая точка магнита);
#   * нагрев — СРЕДНЕКВАДРАТИЧНЫЙ за электрический период (тепловая постоянная времени
#     машины — десятки секунд, период — миллисекунды ⇒ греет среднее, не мгновенное),
#     и дополнительно поправленный на коэффициент заполнения паза: ток размазан по всей
#     площади паза, а джоулево тепло выделяет только медь ⇒ q = ρ(T)·J_паз²/k_зап.
#     Забыть k_зап — занизить потери примерно вдвое.
#
# ИНЖЕНЕРНЫЙ ИТОГ считается по ПЕРВОЙ ГАРМОНИКЕ распределения ремнантности вокруг ротора,
# а не по фазному потокосцеплению при одном положении ротора. Причина: реакция якоря бьёт
# по КОНКРЕТНЫМ полюсам, повреждение выходит НЕСИММЕТРИЧНЫМ, и Кларк-амплитуда несимметричного
# набора λ перестаёт измерять K_e — на практике давала даже ОТРИЦАТЕЛЬНОЕ падение
# («повреждённый магнит сильнее»), что физически невозможно. Корректная амплитуда потребовала
# бы прогонки по положениям ротора (вращение не реализовано).
# Первая гармоника же берётся в системе координат РОТОРА и от его положения не зависит:
#     ratio = |Σ A_c·W(ρ_c)·B_r_eff,c·e^{i·p·θ_c}| / |Σ A_c·W(ρ_c)·B_r,c·e^{i·p·θ_c}|,
#     W(ρ) = ρ^{p−1} + R_y^{2p}·ρ^{−p−1}   (R_y — внутренний радиус ярма ротора = R_mag_out),
# где полярность полюса входит через знак ремнантности. Это ОЦЕНКА сохранившейся моментной/ЭДС-постоянной, а не
# пересчёт поля. Радиальный вес W(ρ) — вклад единицы площади намагниченности на радиусе ρ в гармонику порядка p,
# дошедшую до статора (вывод — в `magnet_fundamental_ratio`); до 2026-11-19 вес был одной площадью, и повреждение у
# зазора (типичное для реакции якоря) прокси ЗАНИЖАЛА — не в запас (Л-125). С весом W(ρ) прокси совпадает с честной
# прогонкой ротора (`rotor_sweep.swept_fundamental_ratio`) в пределах `KE_PROXY_REL_TOL`; остаток — насыщение стали,
# μ_rec ≠ 1 и не строго радиальная намагниченность. Число для статьи — с прогонкой рядом (Л-125).

# Допуск согласия прокси `magnet_fundamental_ratio` с честной прогонкой ротора — ОТНОСИТЕЛЬНЫЙ, к падению K_e
# (|прокси/прогонка − 1|). Замеры 2026-11-19 (12/14, NdFeB, M270, 150 °C, 48 положений на оборот): на однородном, «по
# полюсам», слоях 1 мм у зазора и у ярма, градиенте, слое у зазора части полюсов и реальном повреждении связки — не более
# 0,8 % на сетке магнита 1 мм и не более 1,3 % на сетке магнита 0,5 мм (прежняя формула: от −15 % до +16 %). Допуск —
# с запасом в полтора раза к худшему замеру: на сетку, насыщение и выборку по углу.
KE_PROXY_REL_TOL = 0.02


@dataclass(frozen=True)
class MachineThermalProperties:
    """Теплопроводность k [Вт/(м·К)] и объёмная теплоёмкость c=ρ·c_p [Дж/(м³·К)] по регионам."""

    k_by_region: Mapping[str, float]
    c_by_region: Mapping[str, float]

    @staticmethod
    def representative() -> "MachineThermalProperties":
        """
        Представительный набор для электрической машины. ⚠ ориентировочные значения —
        под конкретное изделие уточнять (особенно паз: это ГОМОГЕНИЗИРОВАННАЯ смесь
        медь+изоляция+пропитка, чья эффективная поперечная теплопроводность на порядок ниже
        чистой меди, и зазор: там реально работает конвекция, а не теплопроводность воздуха).
        """
        return MachineThermalProperties(
            k_by_region={
                "air_gap": 0.5, "stator_yoke": 25.0, "tooth": 25.0,
                "slot": 1.0, "magnet": 9.0, "rotor_yoke": 25.0,
            },
            c_by_region={
                "air_gap": 1.0e4, "stator_yoke": 3.5e6, "tooth": 3.5e6,
                "slot": 2.5e6, "magnet": 3.0e6, "rotor_yoke": 3.5e6,
            },
        )

    def cell_fields(self, geometry: MachineGeometry) -> tuple[np.ndarray, np.ndarray]:
        """Разложить свойства по ячейкам сетки: (k_cells, c_cells)."""
        nc = geometry.mesh.n_cells
        k = np.zeros(nc, dtype=float)
        c = np.zeros(nc, dtype=float)
        for code, name in REGION_NAMES.items():
            sel = geometry.region == code
            if not sel.any():
                continue
            if name not in self.k_by_region or name not in self.c_by_region:
                raise ValueError(f"нет тепловых свойств для региона {name!r}.")
            k[sel] = float(self.k_by_region[name])
            c[sel] = float(self.c_by_region[name])
        if not np.all(k > 0.0) or not np.all(c > 0.0):
            raise ValueError("k и c должны быть положительны во всех ячейках.")
        return k, c


@dataclass(frozen=True, slots=True)
class MachineThermalDemagResult:
    """Итог сценария: траектория связки + инженерные последствия для машины."""

    transient: CoupledTransientResult
    retention: np.ndarray         # (n_magnet_cells,) итоговая доля сохранённой ремнантности
    fundamental_ratio: float      # доля сохранившейся 1-й гармоники ремнантности ротора
    loss_power_initial: float     # полные потери в начале [Вт/м] (на единицу осевой длины): медь + `extra_loss`
                                  # (ядро, если включено) — до 2026-11-18 здесь стояла одна медь, а в конце — всё
    loss_power_final: float       # потери последнего шага (медь выросла из-за ρ(T))
    core_loss: CoreLossFeedback | None = None   # источник ядра с обратной связью (Л-32): журнал пересчётов, ∂q/∂T

    @property
    def torque_constant_drop(self) -> float:
        """
        ОЦЕНКА относительного падения моментной/ЭДС-постоянной (0 — магнит цел) по первой гармонике
        ремнантности с радиальным весом W(ρ) (см. шапку модуля и `magnet_fundamental_ratio`): с честной прогонкой
        ротора совпадает в пределах `KE_PROXY_REL_TOL`. Число для выводов — вместе с прогонкой
        (`rotor_sweep.swept_fundamental_ratio`, Л-125).
        """
        return float(1.0 - self.fundamental_ratio)

    @property
    def T_magnet_max(self) -> float:
        return float(np.nanmax(self.transient.T_magnet))

    @property
    def survived(self) -> bool:
        """
        Расчёт дошёл до конца горизонта: не сорвался в разгон/каскад и не остановился из-за
        несходимости магнитной задачи (`em_failed` — тогда о магните ничего не утверждается).
        """
        return not (self.transient.runaway or self.transient.magnet_cascade
                    or self.transient.em_failed)


def _slot_rms_loss_current(
    geometry: MachineGeometry, *, i_peak: float, turns_per_slot: float, slot_fill: float
) -> np.ndarray:
    """
    Плотность тока для ПОТЕРЬ по ячейкам: J = N·I_rms/A_паз / √k_зап (см. шапку модуля).

    Для симметричной синусоидальной трёхфазной системы среднеквадратичный ток КАЖДОЙ фазы
    равен I_peak/√2 независимо от угла γ, поэтому величина от γ не зависит (в отличие от
    мгновенной) — что и требуется тепловой задаче.
    """
    if not (0.0 < slot_fill <= 1.0):
        raise ValueError("slot_fill in (0, 1].")
    sid = geometry.slot_id
    A = slot_areas(geometry)
    j = np.zeros(geometry.mesh.n_cells, dtype=float)
    in_slot = sid >= 0
    i_rms = float(i_peak) / math.sqrt(2.0)
    j[in_slot] = float(turns_per_slot) * i_rms / A[sid[in_slot]] / math.sqrt(float(slot_fill))
    return j


def copper_loss_watts(
    geometry: MachineGeometry, *, i_peak: float, turns_per_slot: float,
    slot_fill: float, T: float,
) -> float:
    """
    Полные джоулевы потери меди [Вт] в рабочей точке = ∫ρ(T)·J² dV по обмотке.

    Использует тот же СКЗ-ток с поправкой на заполнение паза, что и тепловая часть, поэтому
    цифра согласована со сценарием нагрева. Нужна для КПД (медь + железо + выход).
    """
    j = _slot_rms_loss_current(geometry, i_peak=i_peak, turns_per_slot=turns_per_slot,
                               slot_fill=slot_fill)
    nc = geometry.mesh.n_cells
    areas = np.array([geometry.mesh.cell_area(c) for c in range(nc)], dtype=float)
    q = copper_loss_density(j, np.full(nc, float(T)))
    return float((q * areas).sum() * geometry.params.axial_length)


def magnet_fundamental_ratio(
    geometry: MachineGeometry, retention: np.ndarray, magnet_mask: np.ndarray
) -> float:
    """
    Доля сохранившейся ПЕРВОЙ ГАРМОНИКИ ремнантности ротора (см. шапку модуля).
    1.0 — магнит цел; 0.9 — первая гармоника просела на 10 %.

    Величина инвариантна к положению ротора и к обратимому температурному падению B_r
    (оно входит множителем в числитель и знаменатель и сокращается) — остаётся ровно
    накопленная НЕОБРАТИМАЯ потеря, распределённая по полюсам.

    РАДИАЛЬНЫЙ ВЕС (Л-125, исправлено 2026-11-19). Вклад ячейки — площадь × W(ρ), а не одна площадь. Вывод: тонкий слой
    радиальной намагниченности M·cos(pθ) на радиусе ρ₀ между идеальной сталью статора (R_s) и ярмом ротора R_y
    (аутраннер: ярмо снаружи магнита, R_y = R_mag_out) — двойной слой скалярного потенциала ψ: скачок ψ равен M·dρ₀,
    радиальная производная непрерывна, на обеих сталях ψ = 0. Решение ψ = a·(ρ^p − R_s^{2p}ρ^{−p}) между статором и
    слоем и b·(ρ^p − R_y^{2p}ρ^{−p}) между слоем и ярмом даёт поток в статор ∝ a ∝ (ρ₀^p + R_y^{2p}·ρ₀^{−p})·M·dρ₀ — от R_s не зависит. На
    единицу ПЛОЩАДИ (dA = ρ dρ dθ) вес W(ρ) = ρ^{p−1} + R_y^{2p}·ρ^{−p−1}; у 12/14 (p = 7, магнит 23–26 мм) у зазора в
    1,57 раза больше, чем у ярма. Считается в безразмерном виде x = ρ/R_y (общий множитель сокращается) — при p = 20
    размерные степени ушли бы к 1e−56.

    Прежний вес одной площадью (до 2026-11-19) повреждение у ЗАЗОРА — то, что даёт реакция якоря, — ЗАНИЖАЛ, у ярма —
    завышал; однородное r и r, постоянную в пределах каждого полюса, обе формулы передают одинаково (каждый полюс даёт
    в проекцию по обороту одну и ту же комплексную амплитуду ⇒ ответ — средняя r по полюсам).

    Сверка с честным K_e — первой гармоникой потокосцепления фазы при прогонке ротора по полному обороту, повреждение
    едет вместе с магнитами (`rotor_sweep.swept_fundamental_ratio`): совпадение в пределах `KE_PROXY_REL_TOL` на всех
    видах повреждения (`tests/unit/test_fundamental_ratio_vs_sweep.py`). Прежняя формула на реальном повреждении
    связки давала падение на 6,5–8 % ниже честного, на слое у зазора — на 14–15 % ниже. Число, которое идёт в статью,
    печатается вместе с прогонкой (`docs/papers/experiments/scenario_paper1.ke_drop_cross_check`).

    W(ρ) выведен и сверен только для поверхностных магнитов-дуг аутраннера (`OutrunnerPMSMParams`). У другой топологии
    (спицевый двигатель веб-приложения, `SpokeMotorParams`: магниты-призмы, обечайка) вес остаётся прежним — одна
    площадь — и прогонкой НЕ сверен: там это по-прежнему оценка, при повреждении у зазора — снизу.
    """
    idx = np.where(np.asarray(magnet_mask, dtype=bool))[0]
    r = np.asarray(retention, dtype=float).reshape(-1)
    if r.shape != idx.shape:
        raise ValueError("retention должен быть по ячейкам магнита.")
    params = geometry.params
    mesh = geometry.mesh
    p = params.n_poles // 2

    cent = np.array([mesh.cell_vertices(int(c)).mean(axis=0) for c in idx], dtype=float)
    theta = np.arctan2(cent[:, 1], cent[:, 0])
    area = np.array([mesh.cell_area(int(c)) for c in idx], dtype=float)
    rho = np.linalg.norm(cent, axis=1)
    if isinstance(params, OutrunnerPMSMParams):
        x = rho / float(params.R_mag_out)           # R_y — внутренний радиус ярма ротора
        weight = x ** (p - 1) + x ** (-p - 1)
    else:                                           # W(ρ) для этой топологии не выведен (см. выше)
        weight = np.ones_like(rho)

    # Полярность полюса: знак проекции лёгкой оси на радиальное направление.
    radial = cent / rho[:, None]
    pol = np.sign(np.einsum("ij,ij->i", geometry.magnet_easy_axis[idx], radial))

    phasor = area * weight * pol * np.exp(1j * p * theta)
    nominal = np.abs(phasor.sum())
    if nominal <= 0.0:
        return 1.0
    return float(np.abs((r * phasor).sum()) / nominal)


def precompute_core_loss_density(
    params, magnet: AnisotropicBHTMagnet, steel, *,
    speed_rpm: float, i_peak: float, gamma_elec: float, turns_per_slot: float, T: float,
    sigma_pm: float, magnet_seg_width: float, steinmetz=None,
    mech_span: float | None = None, n_positions: int = 48, rotor_n_positions: int | None = None,
    method: str = "newton", relaxation: float = 0.1, max_iter: int = 300,
    rotor_solid: bool = False, sigma_rotor: float | None = None,
    rotor_thickness: float | None = None, rotor_mu_r: float = 500.0,
    damage: RotorDamage | None = None, with_channels: bool = False,
):
    """
    P-B5: полная карта потерь ядра q_core [Вт/м³] (n_cells,) при рабочей точке =
    сталь СТАТОРА (P-B3) + ротор-сторона (вихревые магнита + сталь ротора, P-B4).
    Медь считается ВНУТРИ связки (ρ(T)·J²) отдельно. В связке карта — опорная для источника с обратной связью
    (`core_loss_feedback.CoreLossFeedback`, Л-32): вихревые магнита пересчитываются по состоянию на каждом шаге, а вся
    карта — заново по триггерам, при фактическом состоянии магнита `damage` (`RotorDamage`, множитель ремнантности
    по ячейкам в роторной системе; None — магнит цел) и температуре свипа `T`. `sigma_pm` — проводимость магнита при `T`.
    `with_channels=True` — вернуть (q_core, (q_mm, q_mi, q_ii)): вихревые магнита, разделённые по источнику пульсации
    (`magnet_loss.magnet_rotor_loss_channels`; под током — ещё один свип ротора без тока). Карта q_core та же.

    `n_positions` — положений статорного свипа (на электрический период); `mech_span` и
    `rotor_n_positions` — пролёт и положения свипа ротора (по умолчанию полный оборот и `n_positions`).
    Под нагрузкой пролёт ротора — кратный периоду обмотки (Л-34; `magnet_loss.minimal_rotor_sweep`).
    Свипы решаются `method` (Ньютон по умолчанию; 'picard' с `relaxation` — эталон); несходимость на любом
    положении — `ConvergenceError`.
    """
    q_stator, _ = stator_iron_loss_density(
        params, magnet, steel, speed_rpm=speed_rpm, i_peak=i_peak, gamma_elec=gamma_elec,
        turns_per_slot=turns_per_slot, T=T, damage=damage, coeffs=steinmetz, n_positions=n_positions,
        method=method, relaxation=relaxation, max_iter=max_iter,
    )
    rotor_kw = dict(
        speed_rpm=speed_rpm, sigma_pm=sigma_pm,
        magnet_seg_width=magnet_seg_width, i_peak=i_peak, gamma_elec=gamma_elec,
        turns_per_slot=turns_per_slot, T=T, steinmetz=steinmetz, mech_span=mech_span,
        n_positions=n_positions if rotor_n_positions is None else rotor_n_positions,
        method=method, relaxation=relaxation, max_iter=max_iter, rotor_solid=rotor_solid, sigma_rotor=sigma_rotor,
        rotor_thickness=rotor_thickness, rotor_mu_r=rotor_mu_r, damage=damage,
    )
    if with_channels:
        q_rotor, _, channels = magnet_rotor_loss_channels(params, magnet, steel, **rotor_kw)
        return q_stator + q_rotor, channels
    q_rotor, _ = magnet_rotor_loss_density(params, magnet, steel, **rotor_kw)
    return q_stator + q_rotor


def _machine_robin(space, geometry: MachineGeometry, *, h: float, h_in: float | None, T_amb: float,
                   T_frame: float | None):
    """
    P-B1: дифференцированные ГУ. Если задан h_in — внутренняя расточка (статор→рама, T_frame, сильный h_in)
    отделяется от наружной поверхности (ротор→среда, T_amb, h). Иначе None — однородное h на всей границе.
    """
    if h_in is None:
        return None
    p = geometry.params
    inner, outer = classify_boundary_edges(space, p.R_bore, p.R_out)
    t_frame = T_amb if T_frame is None else T_frame
    return assemble_robin_multi(space, [(inner, h_in, t_frame), (outer, h, T_amb)])


def machine_runaway_margin(
    scenario: MachineScenario,
    *,
    i_peak: float,
    turns_per_slot: float,
    slot_fill: float = 0.45,
    h: float,
    h_in: float | None = None,
    thermal: MachineThermalProperties | None = None,
    magnet_loss_sensitivity=None,
) -> float:
    """
    Запас до теплового разгона машины λ_min (`runaway.runaway_margin`): обратная связь меди s = ρ₀·α·J²
    ЛОКАЛИЗОВАНА в пазах (тот же СКЗ-ток с поправкой на заполнение, что греет связку), граничные условия —
    те же, что у `run_machine_thermal_demag` (h_in к раме, h к среде, либо однородное h). λ_min > 1 —
    стационар существует. Температуры отсчёта ГУ на порог не влияют.

    `magnet_loss_sensitivity` (n_cells,) — ∂q/∂T канала магнита (Л-32): `MachineThermalDemagResult.core_loss
    .sensitivity()` по состоянию расчёта с потерями ядра. Обычно она ≤ 0 (σ(T) и B_r(T) падают с нагревом — магнит
    греется меньше) и складывается с медью в одно поле s(x); λ_min — тогда множитель ВСЕЙ обратной связи. None — только медь
    (как до 2026-11-19); стали в модели от T не зависят и в порог не входят.
    Ток порога I_crit = i_peak·√λ_min — ТОЛЬКО для одной меди (s ∝ I²). С каналом магнита так нельзя: его s как I² не
    растёт, и равномерное умножение на λ усилило бы и стабилизирующий канал — I_crit вышел бы завышенным. Порог по
    одной меди при этом консервативен: отрицательный канал магнита запас только увеличивает.
    """
    geometry = scenario.geometry
    props = thermal or MachineThermalProperties.representative()
    k_cells, _ = props.cell_fields(geometry)
    space = LagrangeP1Space2D(geometry.mesh)
    j_loss = _slot_rms_loss_current(geometry, i_peak=i_peak, turns_per_slot=turns_per_slot, slot_fill=slot_fill)
    robin = _machine_robin(space, geometry, h=h, h_in=h_in, T_amb=0.0, T_frame=None)
    s = copper_loss_sensitivity(j_loss)
    if magnet_loss_sensitivity is not None:
        s_pm = np.asarray(magnet_loss_sensitivity, dtype=float).reshape(-1)
        if s_pm.shape != s.shape:
            raise ValueError("magnet_loss_sensitivity — по ячейкам сетки машины (n_cells,).")
        s = s + s_pm
    return runaway_margin(space, k_cells, s, h=(h if robin is None else None), robin=robin)


def run_machine_thermal_demag(
    scenario: MachineScenario,
    *,
    i_peak: float,
    turns_per_slot: float,
    gamma_elec: float = 0.0,
    slot_fill: float = 0.45,
    h: float,
    T_amb: float = 20.0,
    h_in: float | None = None,
    T_frame: float | None = None,
    dt: float,
    n_steps: int,
    thermal: MachineThermalProperties | None = None,
    T0: "float | np.ndarray | None" = None,
    method: str = "newton",
    em_relaxation: float = 0.1,
    em_max_iter: int | None = None,
    em_tol: float | None = None,
    core_losses: bool = False,
    speed_rpm: float | None = None,
    sigma_pm: float | None = None,
    magnet_seg_width: float | None = None,
    steinmetz=None,
    loss_mech_span: float | None = None,
    loss_n_positions: int = 48,
    loss_rotor_n_positions: int | None = None,
    rotor_solid: bool = False,
    sigma_rotor: float | None = None,
    rotor_thickness: float | None = None,
    rotor_mu_r: float = 500.0,
    magnet_resistivity=None,
    core_loss_triggers: CoreLossTriggers | None = None,
    core_loss_feedback: bool = True,
    **transient_kwargs,
) -> MachineThermalDemagResult:
    """
    Прогнать сценарий тепловой стойкости магнита на сечении машины.

    Что происходит: обмотка греет машину (медь с ρ(T) — положительная обратная связь),
    температура магнита растёт, колено H_k(T) поднимается, рабочая точка (собственное поле
    + реакция якоря при угле γ) уходит за него — и часть ремнантности теряется НЕОБРАТИМО,
    накапливаясь вдоль траектории. В конце считается, во что это обошлось машине: падение K_e.

    i_peak, gamma_elec, turns_per_slot — режим обмотки; `slot_fill` — коэффициент заполнения
    паза медью (входит в потери, см. шапку модуля). `h`, `T_amb` — конвекция на границах сетки
    (внутренняя расточка + наружная поверхность ротора). `dt`, `n_steps` — горизонт.
    `method` — магнитная задача шага: 'newton' (по умолчанию; сталь касательной `_reluctivity_newton` —
    та же ν, что `machine_reluctivity`, бит в бит; магнит законом в касательной) или эталон 'picard'
    (хордовый Пикар с релаксацией `em_relaxation`, по умолчанию 300 итераций и допуск 1e-6 по изменению B).
    `em_max_iter`, `em_tol` — None: по методу (у Ньютона — умолчания ядра, 40 итераций и 1e-9 по невязке).
    Прочие именованные аргументы уходят в `solve_coupled_magneto_thermal_transient`
    (max_substeps, T_cap, T_bin, demag_relaxation, …). Свипы потерь ядра (`core_losses`) решаются тем же
    `method` (до 2026-11-18 — всегда Пикаром без проверки сходимости); `em_relaxation` (только эталону-Пикару)
    и `em_max_iter` (по умолчанию 300) относятся и к ним; несходимость свипа — `ConvergenceError`. `loss_n_positions` — положений
    статорного свипа; `loss_mech_span` и `loss_rotor_n_positions` — пролёт и положения свипа ротора (под
    нагрузкой пролёт кратен периоду обмотки, Л-34; верная пара — `magnet_loss.minimal_rotor_sweep`).

    ПОТЕРИ ЯДРА СЛЕДЯТ ЗА МАГНИТОМ (Л-32, 2026-11-19; `core_loss_feedback`). Карта ядра считается при температуре
    T0 (или T_amb) и целом магните, `sigma_pm` — проводимость магнита ПРИ ЭТОЙ температуре. Дальше на каждом шаге канал
    магнита (его вихревые) пересчитывается по принятому состоянию: ×σ(T)/σ(T0) по `magnet_resistivity` (по умолчанию —
    `scenario.magnet.resistivity`; нет ни того, ни другого — отказ: молча замораживать σ нельзя) и по ремнантности
    φ = r·b(T)/опорная: φ²·q_mm + φ·q_mi + q_ii — пульсация от магнита, перекрёстная и от тока (последняя от магнита
    не зависит); вся карта (сталь статора, ярмо, картина пульсации) — заново по триггерам `core_loss_triggers` при
    фактическом состоянии магнита. Журнал пересчётов и ∂q/∂T канала — `result.core_loss`. `core_loss_feedback=False` —
    прежняя замороженная карта, только для абляции и сравнения (физически неверна, Л-32).

    ⚠ Границы модели: тепло 2D в сечении (осевой отвод не учитывается — оценка КОНСЕРВАТИВНА
    для короткой машины и оптимистична для длинной), потери в железе пока не входят (нужна
    частота — отдельный инкремент), конвекция одинакова на обеих границах.
    """
    geometry = scenario.geometry
    props = thermal or MachineThermalProperties.representative()
    k_cells, c_cells = props.cell_fields(geometry)

    if method not in ("newton", "picard"):
        raise ValueError("method должен быть 'newton' | 'picard'.")
    nu_of_B, nu_init, magnet_mask, _ = machine_reluctivity(geometry, scenario.magnet, scenario.steel)
    if method == "newton":
        # Касательная стали — та же поячеечная ν, что у `machine_reluctivity`, бит в бит (общая постановка
        # машины, как у характеристик); хорда Пикару при этом не нужна.
        nu_and_dnu, _ = _reluctivity_newton(pmsm_to_problem(geometry, scenario.magnet, scenario.steel))
        em_kw = dict(nu_and_dnu=nu_and_dnu, em_max_iter=em_max_iter, em_tol=em_tol)
    else:
        em_kw = dict(nu_of_B=nu_of_B, em_relaxation=em_relaxation,
                     em_max_iter=300 if em_max_iter is None else em_max_iter,
                     em_tol=1.0e-6 if em_tol is None else em_tol)

    # Магнитная задача — МГНОВЕННЫЙ ток при γ; тепловая — СКЗ с поправкой на заполнение паза.
    j_mag = winding_current_density(
        geometry, scenario.layout, i_peak=i_peak, gamma_elec=gamma_elec,
        turns_per_slot=turns_per_slot,
    )
    j_loss = _slot_rms_loss_current(
        geometry, i_peak=i_peak, turns_per_slot=turns_per_slot, slot_fill=slot_fill
    )

    space = LagrangeP1Space2D(geometry.mesh)
    # T0 — число (равномерный старт) или узловое поле (ndofs,) — тёплый старт из конца прошлого расчёта
    # (`result.transient.T_hist[-1]`, вместе с `retention0=result.retention`).
    T0_field = T0 is not None and np.ndim(T0) > 0
    if T0 is None:
        T_start = None
    elif T0_field:
        T_start = np.asarray(T0, dtype=float).reshape(-1).copy()
        if T_start.size != space.ndofs:
            raise ValueError("T0-поле: %d значений, узлов сетки %d." % (T_start.size, space.ndofs))
    else:
        T_start = np.full(space.ndofs, float(T0), dtype=float)
    robin = _machine_robin(space, geometry, h=h, h_in=h_in, T_amb=T_amb, T_frame=T_frame)

    # P-B5 + Л-32: потери ядра (сталь статора + ротор-сторона) — источник, следящий за состоянием магнита.
    core_loss = None
    if core_losses:
        if speed_rpm is None or sigma_pm is None or magnet_seg_width is None:
            raise ValueError("core_losses=True требует speed_rpm, sigma_pm, magnet_seg_width.")
        resist = magnet_resistivity if magnet_resistivity is not None else scenario.magnet.resistivity
        if core_loss_feedback:
            if "magnet_state_loss" in transient_kwargs:
                raise ValueError("magnet_state_loss занят источником ядра (core_losses=True).")
            if resist is None:
                raise ValueError(
                    "core_losses=True: у магнита нет модели σ(T) (`resistivity`), а вихревые магнита от неё зависят "
                    "(Л-32). Задайте magnet_resistivity= (magnet_model.MagnetResistivity) или core_loss_feedback=False "
                    "(замороженная карта — только для абляции).")
        # T_pre — температура, при которой задана `sigma_pm` и строится начальная карта ядра. При тёплом старте (T0-поле)
        # это T_amb: σ передаётся при T_amb, а карта при первом же шаге пересчитывается по фактическому состоянию магнита
        # (триггер отклонения T/r от опорных, `core_loss_triggers`).
        T_pre = float(T_amb if (T0 is None or T0_field) else T0)
        sweep_kw = dict(
            speed_rpm=speed_rpm, i_peak=i_peak, gamma_elec=gamma_elec, turns_per_slot=turns_per_slot,
            sigma_pm=sigma_pm, magnet_seg_width=magnet_seg_width, steinmetz=steinmetz,
            mech_span=loss_mech_span, n_positions=loss_n_positions,
            rotor_n_positions=loss_rotor_n_positions, method=method,
            relaxation=em_relaxation, max_iter=300 if em_max_iter is None else em_max_iter,
            rotor_solid=rotor_solid, sigma_rotor=sigma_rotor,
            rotor_thickness=rotor_thickness, rotor_mu_r=rotor_mu_r,
        )
        if core_loss_feedback:
            q_core, channels = precompute_core_loss_density(
                geometry.params, scenario.magnet, scenario.steel, T=T_pre, with_channels=True, **sweep_kw)

            def _recompute(T_mag, retention, _g=geometry, _m=scenario.magnet, _s=scenario.steel, _kw=sweep_kw):
                # Свип принимает одну T, а ремнантность — множителем по ячейкам: при T_sw = min T ячеек множитель
                # r·b(T_c)/b(T_sw) ≤ 1 даёт в каждой ячейке ровно r·B_r(T_c) (поячеечная T — без потерь точности).
                T_sw = float(np.min(T_mag))
                r_eff = retention * remanence_factor(_m, T_mag) / float(remanence_factor(_m, T_sw))
                return precompute_core_loss_density(_g.params, _m, _s, T=T_sw, damage=RotorDamage(_g, r_eff),
                                                    with_channels=True, **_kw)

            if not np.array_equal(np.where(magnet_mask)[0], np.where(geometry.mask(Region.MAGNET))[0]):
                # r состояния связки идёт по ячейкам magnet_mask, RotorDamage ждёт порядок региона MAGNET
                raise ValueError("ячейки магнита связки и геометрии не совпадают — повреждение легло бы не туда.")
            areas = np.array([geometry.mesh.cell_area(c) for c in range(geometry.mesh.n_cells)], dtype=float)
            core_loss = CoreLossFeedback(
                q_core, magnet=scenario.magnet, magnet_cells=np.where(magnet_mask)[0], cell_areas=areas,
                resistivity=resist, sigma_T=T_pre, T_ref=T_pre, retention_ref=1.0, magnet_channels=channels,
                recompute=_recompute, triggers=core_loss_triggers,
            )
            transient_kwargs["magnet_state_loss"] = core_loss
        else:
            q_core = precompute_core_loss_density(geometry.params, scenario.magnet, scenario.steel, T=T_pre,
                                                  **sweep_kw)
            _user = transient_kwargs.pop("extra_loss", None)

            def _extra(Tc, em, _q=q_core, _u=_user):
                return _q if _u is None else _q + np.asarray(_u(Tc, em), dtype=float)

            transient_kwargs["extra_loss"] = _extra

    transient = solve_coupled_magneto_thermal_transient(
        space, k_cells=k_cells, capacity_cells=c_cells, h=h, T_amb=T_amb, robin=robin,
        dt=dt, n_steps=n_steps, j_cells=j_mag, j_loss_cells=j_loss,
        magnet=scenario.magnet, magnet_mask=magnet_mask,
        magnet_axis=geometry.magnet_easy_axis, nu_init=nu_init,
        T0=T_start, method=method, **em_kw, **transient_kwargs,
    )

    retention = (transient.state.retention.copy() if transient.state is not None
                 else np.ones(int(np.count_nonzero(magnet_mask)), dtype=float))

    return MachineThermalDemagResult(
        transient=transient, retention=retention,
        fundamental_ratio=magnet_fundamental_ratio(geometry, retention, magnet_mask),
        loss_power_initial=float(transient.loss_power[0]),
        loss_power_final=float(transient.loss_power[-1]),
        core_loss=core_loss,
    )
