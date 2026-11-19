"""
УГОЛ ТОКА ОТНОСИТЕЛЬНО ОСЕЙ РОТОРА: где у машины ось d и где максимум момента (Л-126).

Зачем отдельный модуль. Электрический угол тока γ в коде задан ОТ ОСИ ФАЗЫ A, а не от оси d ротора:
    I_A = I·cos γ,  I_B = I·cos(γ − 2π/3),  I_C = I·cos(γ − 4π/3)        (`excitation.phase_currents`).
Где при этом лежат оси d и q, решают две вещи, которых `phase_currents` не видит:
  1) раскладка обмотки по пазам (`star_of_slots_layout` относит паз i к фазе по фазору i·p·2π/Z, а сам паз
     лежит на (i + ½) зубцовых деления) и положение ротора (`rotor_angle`): отсюда постоянный сдвиг оси МДС
     статора относительно оси магнита — у 12/14 это 30° эл., у 36/40 — 10° эл., у 12/10 — −30° эл.;
  2) знак момента: `MachineScenario.torque` — общий Арккио по кольцу зазора, то есть момент на тело ВНУТРИ
     зазора. У аутраннера внутри — СТАТОР, поэтому положительный «момент» кода — это момент ротора по часовой
     стрелке, а ось q для него лежит на −90° эл. от оси d, а не на +90°.
Поэтому у 12/14 при `rotor_angle = 0` ось +d (ток намагничивает) — γ = 330°, ось −d (чисто размагничивающий
ток) — γ = 150°, максимум момента кода — γ = 240°; γ = 90° — это 0,87 тока по оси q обратного знака и 0,5 тока
РАЗМАГНИЧИВАЮЩЕГО по оси d, а γ = 0 — на 30° от оси +d, то есть ток в основном НАМАГНИЧИВАЮЩИЙ.

Два инструмента — и они нарочно разные:
  * `current_angle_axes` — оси d/q ИЗ ГЕОМЕТРИИ (фаза первой гармоники МДС обмотки и намагниченности
    ротора), без решения поля. Точны там, где точна линейная неявнополюсная модель (малый ток, ненасыщенная
    сталь); годятся для подписей, начального приближения и проверки;
  * `max_torque_gamma_sweep` — угол МАКСИМУМА МОМЕНТА для ДАННОГО режима (ток, температура, состояние
    магнита) перебором γ с решением поля: насыщение стали и зубцовые гармоники сдвигают его от
    геометрической оси q на градусы, и сдвиг зависит от режима.
Не путать с `static_solver.worst_case_gamma_sweep` — это угол ХУДШЕЙ ЯЧЕЙКИ магнита (минимум маржи к колену),
то есть другая величина. Он не совпадает ни с осью q, ни с осью −d: худшая ячейка — кромка магнита у краевой
особенности, и её угол зависит от сетки (12/14, 41 А, 20 °C: ≈352° на сетке по политике, ≈60° на 3 мм).
Признак оси d — средняя по объёму рабочая точка магнита, а не худшая ячейка.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from magcore.domain.magnet_model import AnisotropicBHTMagnet
from magcore.domain.steel_curves import SteelBHCurve
from magcore.exceptions import ConvergenceError
from magcore.fem2d.machines.bridge import pmsm_to_problem
from magcore.fem2d.machines.excitation import winding_current_density
from magcore.fem2d.machines.pmsm_outrunner import MachineGeometry, Region
from magcore.fem2d.machines.winding import WindingLayout
from magcore.fem2d.model.postproc import torque_arkkio
from magcore.fem2d.model.problem import solve_problem2d

_TWO_PI = 2.0 * math.pi


def _wrap(angle: float) -> float:
    """Угол в [0, 2π)."""
    return float(angle) % _TWO_PI


def angle_difference(a: float, b: float) -> float:
    """Разность углов a − b, приведённая к (−π, π] [рад]."""
    d = (float(a) - float(b) + math.pi) % _TWO_PI - math.pi
    return math.pi if d == -math.pi else d


# ============================================================ оси из геометрии (без решения поля)

@dataclass(frozen=True, slots=True)
class CurrentAngleAxes:
    """
    Оси ротора в КОНВЕНЦИИ γ КОДА (угол от оси фазы A, см. `phase_currents`) для данной геометрии и обмотки.

    `gamma_d` — ток по оси +d (МДС статора по потоку магнита: намагничивает);
    `gamma_q` — ток по оси q того знака, при котором момент кода `MachineScenario.torque` ПОЛОЖИТЕЛЕН.
    Остальные поля — из чего они получены: электрический угол оси МДС статора равен
    `sense`·γ + `winding_offset`, ось +d ротора — `rotor_d_axis`; `sense` = +1, если с ростом γ МДС
    вращается в сторону +θ (прямая последовательность для этой раскладки).
    """

    gamma_d: float
    gamma_q: float
    winding_offset: float
    rotor_d_axis: float
    sense: int
    n_pole_pairs: int

    @property
    def gamma_minus_d(self) -> float:
        """Чисто размагничивающий ток (ось −d)."""
        return _wrap(self.gamma_d + math.pi)

    @property
    def gamma_minus_q(self) -> float:
        """Ток по оси q обратного знака (момент кода отрицателен)."""
        return _wrap(self.gamma_q + math.pi)

    def dq_fractions(self, gamma: float) -> tuple[float, float]:
        """
        Доли (i_d/I, i_q/I) тока при угле γ кода по ГЕОМЕТРИЧЕСКИМ осям: i_d > 0 — намагничивающий,
        i_q > 0 — момент кода положителен. Например, у 12/14 при γ = 90°: (−0,5; −0,87).
        """
        d = angle_difference(gamma, self.gamma_d)
        q = angle_difference(gamma, self.gamma_q)
        return math.cos(d), math.cos(q)


def _fundamental(weights: np.ndarray, theta: np.ndarray, p: int) -> complex:
    """Комплексная амплитуда p-й пространственной гармоники распределения Σ w·e^{−j p θ}."""
    return complex(np.sum(weights * np.exp(-1j * p * theta)))


def current_angle_axes(geometry: MachineGeometry, layout: WindingLayout) -> CurrentAngleAxes:
    """
    Оси d и q в конвенции γ кода — из ГЕОМЕТРИИ, без решения поля (первая гармоника, линейная модель).

    Статор. Ток паза s при угле γ: sign_s·I_{фаза s}(γ). Его p-я гармоника C(γ) = Σ_s i_s·e^{−j p θ_s}
    (θ_s — центр паза по ячейкам сетки). Ампер: при ярмах с μ → ∞ радиальная индукция в зазоре
    B_r(θ) ∝ −∫ K dθ, отсюда ось МДС (максимум B_r, направленной наружу) — p·θ = −arg C − π/2.
    Ротор. Радиальная намагниченность m_r = ось·r̂ по ячейкам магнита, её p-я гармоника D; ось +d (поток
    магнита в зазоре наружу) — p·θ = −arg D.
    Момент кода — на тело внутри зазора (у аутраннера — статор, `torque_arkkio`): ротор тянется к полю
    статора, момент ротора против часовой ∝ sin(φ_s − θ_d), момент кода ∝ −sin(φ_s − θ_d) ⇒ его максимум
    при φ_s = θ_d − π/2.

    Точно для неявнополюсного ротора и линейной стали; насыщение и зубцовые гармоники сдвигают угол
    максимума момента на градусы — его ищет `max_torque_gamma_sweep`.
    """
    params = geometry.params
    if layout.n_slots != params.n_slots:
        raise ValueError("layout.n_slots не совпадает с геометрией.")
    p = int(params.n_poles) // 2
    mesh = geometry.mesh
    area = np.array([mesh.cell_area(c) for c in range(mesh.n_cells)], dtype=float)
    cen = np.array([mesh.cell_centroid(c) for c in range(mesh.n_cells)], dtype=float)
    theta = np.arctan2(cen[:, 1], cen[:, 0])

    # центры пазов — круговое среднее по ячейкам паза (взвешено площадью)
    sid = geometry.slot_id
    theta_slot = np.empty(params.n_slots, dtype=float)
    for s in range(params.n_slots):
        m = sid == s
        if not np.any(m):
            raise ValueError("паз %d не содержит ячеек сетки." % s)
        theta_slot[s] = float(np.angle(np.sum(area[m] * np.exp(1j * theta[m]))))

    # Гармоника МДС при угле γ: C(γ) = Σ_m cos(γ − 2πm/3)·C_m = ½·(e^{jγ}·P + e^{−jγ}·N), C_m — гармоника
    # пазов фазы m. У симметричной трёхфазной обмотки одна из P, N равна нулю: при N ≠ 0 ось МДС
    # (−arg C − π/2) идёт с ростом γ в сторону +θ (sense = +1), при P ≠ 0 — в сторону −θ.
    sign = layout.sign_of_slot.astype(float)
    c_m = [_fundamental(np.where(layout.phase_of_slot == m, sign, 0.0), theta_slot, p) for m in range(3)]
    a = np.exp(2j * math.pi / 3.0)
    P = sum(c_m[m] * a ** (-m) for m in range(3))
    N = sum(c_m[m] * a ** m for m in range(3))
    major, minor = (N, P) if abs(N) >= abs(P) else (P, N)
    if abs(major) < 1e-12 * float(np.sum(np.abs(sign))):
        raise ValueError("обмотка не создаёт %d-й гармоники МДС — у неё нет оси для этих полюсов." % p)
    if abs(minor) > 1e-2 * abs(major):
        raise ValueError("обмотка несимметрична по %d-й гармонике (обратная последовательность %.1f %% прямой) — "
                         "оси d/q по первой гармонике не определены." % (p, 100.0 * abs(minor) / abs(major)))
    sense = 1 if major is N else -1
    # γ = 0: C = ½·major ⇒ ось МДС φ0 = −arg(major) − π/2; дальше φ_s(γ) = sense·γ + φ0
    phi0 = _wrap(-math.atan2(major.imag, major.real) - 0.5 * math.pi)

    mag = geometry.region == int(Region.MAGNET)
    if not np.any(mag):
        raise ValueError("в геометрии нет магнита.")
    rhat = np.stack([np.cos(theta[mag]), np.sin(theta[mag])], axis=1)
    m_r = np.sum(geometry.magnet_easy_axis[mag] * rhat, axis=1)
    dvec = _fundamental(area[mag] * m_r, theta[mag], p)
    if abs(dvec) < 1e-12 * float(np.sum(area[mag])):
        raise ValueError("намагниченность ротора не содержит %d-й гармоники." % p)
    theta_d = _wrap(-math.atan2(dvec.imag, dvec.real))

    gamma_d = _wrap(sense * (theta_d - phi0))
    gamma_q = _wrap(gamma_d - sense * 0.5 * math.pi)
    return CurrentAngleAxes(gamma_d=gamma_d, gamma_q=gamma_q, winding_offset=phi0,
                            rotor_d_axis=theta_d, sense=sense, n_pole_pairs=p)


# ============================================================ угол максимума момента (решение поля)

@dataclass(frozen=True, slots=True)
class MaxTorqueAngle:
    """
    Итог поиска угла максимума момента.

    `gamma` [рад] — угол тока кода, при котором момент `torque` [Н·м] наибольший (знак — как у
    `MachineScenario.torque`); `gammas`/`torques` — все вычисленные точки (сначала грубый круг, затем
    уточнение), `axes` — геометрические оси той же машины (для подписи и сверки).
    """

    gamma: float
    torque: float
    gammas: np.ndarray
    torques: np.ndarray
    axes: CurrentAngleAxes

    @property
    def shift_from_geometric_q(self) -> float:
        """Отклонение найденного угла от геометрической оси q [рад] (насыщение, зубцовые гармоники)."""
        return angle_difference(self.gamma, self.axes.gamma_q)

    @property
    def gamma_minus_d(self) -> float:
        """
        Ось чисто размагничивающего тока (−d), согласованная с найденным максимумом: γ_max + sense·π/2 + π
        (в 90° эл. от оси q; у неявнополюсной машины — точно, при насыщении — в пределах сдвига оси q).
        """
        return _wrap(self.gamma + self.axes.sense * 0.5 * math.pi + math.pi)

    @property
    def n_solves(self) -> int:
        return int(self.gammas.size)


def maximize_periodic(f, *, n_angles: int = 24, xtol: float = 1.0e-3):
    """
    Максимум 2π-периодической функции одного угла: грубый круг из `n_angles` точек и уточнение методом
    Брента на отрезке ±шаг вокруг лучшей. Возвращает (угол, значение, все углы, все значения) —
    берётся лучшая из ВЫЧИСЛЕННЫХ точек, поэтому уточнение не может ухудшить грубый результат.
    Предполагает один максимум на отрезке ±шаг (для момента по углу тока — при `n_angles` ≥ 8).
    """
    from scipy.optimize import minimize_scalar

    n = int(n_angles)
    if n < 8:
        raise ValueError("n_angles ≥ 8: иначе грубый круг может не отделить максимум.")
    xs: list[float] = []
    ys: list[float] = []

    def ev(g: float) -> float:
        g = _wrap(g)
        y = float(f(g))
        xs.append(g)
        ys.append(y)
        return y

    step = _TWO_PI / n
    coarse = [ev(step * k) for k in range(n)]
    k0 = int(np.argmax(coarse))
    g0 = step * k0
    if xtol > 0.0:
        minimize_scalar(lambda x: -ev(x), bounds=(g0 - step, g0 + step), method="bounded",
                        options={"xatol": float(xtol)})
    i = int(np.argmax(ys))
    return xs[i], ys[i], np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)


def retention_on_mesh(geometry: MachineGeometry, retention) -> np.ndarray | None:
    """
    Доля сохранённой ремнантности в раскладке общего решателя (по всем ячейкам сетки, вне магнита — 1).

    Принимает None, массив по всем ячейкам сетки или массив по ячейкам магнита (порядок
    `geometry.mask(Region.MAGNET)`). Размеры различимы всегда: у машины есть ячейки вне магнита.
    Две раскладки живут в коде рядом (`solve_problem2d` — по сетке, `machine_characteristics` и итог
    теплового сценария — по магниту), и перепутать их значит молча взять чужие ячейки или упасть на индексе.
    """
    if retention is None:
        return None
    r = np.asarray(retention, dtype=float).reshape(-1)
    n_cells = int(geometry.mesh.n_cells)
    mag = np.where(geometry.mask(Region.MAGNET))[0]
    if r.size == n_cells:
        return r
    if r.size == mag.size:
        full = np.ones(n_cells, dtype=float)
        full[mag] = r
        return full
    raise ValueError("retention: %d значений — ни по ячейкам сетки (%d), ни по ячейкам магнита (%d)."
                     % (r.size, n_cells, mag.size))


def max_torque_gamma_sweep(
    geometry: MachineGeometry,
    magnet: AnisotropicBHTMagnet,
    steel: SteelBHCurve,
    layout: WindingLayout,
    *,
    i_peak: float,
    turns_per_slot: float,
    T: float = 20.0,
    retention=None,
    n_angles: int = 24,
    xtol: float = 1.0e-3,
    method: str = "newton",
    relaxation: float = 0.1,
    max_iter: int = 150,
    tol: float = 1.0e-6,
) -> MaxTorqueAngle:
    """
    Угол тока γ максимального момента ДЛЯ ДАННОГО РЕЖИМА: перебор γ ∈ [0, 2π) по `n_angles` точкам с решением
    поля и уточнение Брентом до `xtol` [рад]. Момент — `torque_arkkio` по кольцу зазора (как
    `MachineScenario.torque`: на тело внутри зазора, у аутраннера — статор; максимум этого момента и
    есть рабочая ось q кода). Параметры режима — как у `static_solver.worst_case_gamma_sweep`; `retention` —
    состояние магнита после прежних нагружений (None — новый): доля ремнантности либо по ВСЕМ ячейкам сетки
    (как у `solve_problem2d`), либо только по ячейкам магнита в порядке `geometry.mask(Region.MAGNET)` (как у
    `machine_characteristics` и `MachineThermalDemagResult.retention`) — вторая раскладка разворачивается в первую.
    Магнит при этом живёт по закону ветви с памятью r (общий решатель), а не замороженным источником.

    Это НЕ угол худшей ячейки: для размагничивания — `worst_case_gamma_sweep` (другая величина, см. шапку).
    Несошедшееся решение в любой точке перебора — `ConvergenceError` (момент из него не число).
    """
    if i_peak == 0.0 or turns_per_slot == 0.0:
        raise ValueError("без тока у момента нет зависимости от γ — нужен i_peak ≠ 0 и turns_per_slot ≠ 0.")
    p = geometry.params
    axes = current_angle_axes(geometry, layout)
    retention = retention_on_mesh(geometry, retention)

    def torque_at(g: float) -> float:
        jz = winding_current_density(geometry, layout, i_peak=i_peak, gamma_elec=g,
                                     turns_per_slot=turns_per_slot)
        sol = solve_problem2d(pmsm_to_problem(geometry, magnet, steel, T=T, j_cells=jz),
                              method=method, relaxation=relaxation, max_iter=max_iter, tol=tol,
                              retention=retention)
        if not sol.converged:
            raise ConvergenceError(
                "поиск угла максимума момента: магнитная задача не сошлась при γ = %.2f° (ток %.3g А, T = %.0f °C)"
                " — момент из несошедшегося поля не число." % (math.degrees(g), i_peak, T))
        return torque_arkkio(sol, p.R_s_out, p.R_mag_in, axial_length=p.axial_length)

    g, t, gs, ts = maximize_periodic(torque_at, n_angles=n_angles, xtol=xtol)
    return MaxTorqueAngle(gamma=g, torque=t, gammas=gs, torques=ts, axes=axes)
