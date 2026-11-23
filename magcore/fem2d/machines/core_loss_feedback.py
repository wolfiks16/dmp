from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from magcore.domain.magnet_model import AnisotropicBHTMagnet, MagnetResistivity

# Л-32 (закрыто 2026-11-19): ПОТЕРИ ЯДРА СЛЕДЯТ ЗА СОСТОЯНИЕМ МАГНИТА.
#
# Было: карта потерь ядра q_core (сталь статора + ротор-сторона: вихревые магнита и сталь ярма) считалась ОДИН раз при
# начальной температуре и целом магните (r = 1) и подавалась в связку замороженной. Обратной связи «магнит ослаб — он же
# меньше греется» не было, а σ магнита стояла при начальной температуре (завышение вихревых на 4–25 %).
#
# Стало — два механизма с разной ценой:
#
# 1. ДЕШЁВЫЙ ПЕРЕСЧЁТ ВИХРЕВЫХ МАГНИТА на каждом шаге (по принятому состоянию: T ячеек, защёлкнутая доля r). Вихревые
#    магнита в модели P-B4 — q_pm = (σ·w²/12)·⟨(∂B/∂t)²⟩ — ЛИНЕЙНЫ по σ и КВАДРАТИЧНЫ по волне B. Пульсация в системе
#    ротора складывается из двух источников (план Л-32: «канал магнита и канал тока»): собственного потока магнита,
#    модулированного зубцами, — он пропорционален ремнантности r·B_r(T) (так её и задаёт свип: ν·r·B_r(T),
#    `rotor_sweep._solve_at_angle`), — и МДС обмотки, от магнита не зависящей. Свип без тока даёт волну магнита B_m,
#    остаток D = B − B_m — ток; тогда по ячейке ТОЧНО (квадратичная форма, `magnet_loss.magnet_eddy_channels`)
#        q_pm(T, r) = σ(T)/σ(T_σ) · [ φ²·q_mm + φ·q_mi + q_ii ],   φ = r·b(T) / (r_ref·b(T_ref)),   b(T) = B_r(T)/B_r0,
#    где q_mm, q_mi, q_ii — каналы последнего полного пересчёта при состоянии (T_ref, r_ref) и проводимости σ(T_σ).
#    Множитель σ точен (формула линейна по σ); разложение по φ точно в линейной цепи при однородном r (оракул
#    `tests/unit/test_core_loss_feedback.py`: совпадение с полным пересчётом под нагрузкой до 1e-9) и приближено при
#    насыщении стали и неоднородном r (поле ячейки зависит от r соседей) — это и закрывают триггеры полного пересчёта.
#    ⚠ Два уточнения плана Л-32 «(r/r₀)²», оба — по тому же точному пределу:
#      * множитель b(T): без него пересчёт расходится с полным свипом на [b(T)/b(T_ref)]² (−28 % для NdFeB между 20 и
#        150 °C) — обратимое падение B_r свип учитывает, «(r/r₀)²» — нет;
#      * разделение по источнику: без него под нагрузкой масштабируется и пульсация тока, которая от магнита не зависит.
#    Замер на насыщенной машине под нагрузкой (12/14, M270, N42SH, 40 А, 20 вит., 7000 об/мин, сетка 5 мм; опора
#    60 °C, r = 1; полный пересчёт — эталон): вихревые магнита на границе триггеров (75 °C, r = 0,98) — с разделением
#    −1,7 %, без разделения −4,1 %, замороженная карта +4,7 %; при 110 °C и r = 0,85 — −8,7 %, −22 % и +27 %. Вся карта
#    ядра (сталь держится до пересчёта): −0,5 % против прежних +4,2 % и −1,6 % против +23,9 %
#    (`docs/papers/experiments/diag_core_loss_feedback_l32.py rescale` → `output_bfull/l32_rescale.json`).
#
# 2. ПОЛНЫЙ ПЕРЕСЧЁТ ПО ТРИГГЕРАМ (дорогой: оба свипа заново, при фактическом состоянии магнита — повреждение едет вместе
#    с ротором, `RotorDamage`). Обновляет то, что дешёвый пересчёт не трогает: сталь статора и ярма (Штейнмец не
#    квадратичен по B, и их поток зависит от магнита нелокально) и пространственную картину пульсации в магните.
#    Триггеры (`CoreLossTriggers`) — с последнего полного пересчёта:
#      * Δr̄ > 2 % — средняя ПО ПЛОЩАДИ доля r (интегральная мера, как вердикт Л-104; число ячеек зависит от сетки);
#      * ΔT > 15 K — наибольшее по ячейкам магнита изменение температуры. 15 K выбрано по равной точности с Δr̄:
#        у NdFeB (α_Br = 0,115 %/K) это 1,7 % ремнантности ≈ те же 2 % потока, что Δr̄; у SmCo (0,03 %/K) — с запасом;
#      * Δ(доля площади за коленом) > 1 % — «новая ячейка за коленом» в устойчивой к сетке форме: на грубой сетке это и
#        есть первая же ячейка, на мелкой — не перезапуск свипа на каждом шаге из-за одной ячейки у кромки.
#    Между пересчётами каналы стали отстают не больше чем на ≈ 2·(2 %) по потоку² (замер выше: +2,8 % на границе
#    триггеров), вихревые магнита — на остаток насыщения и неоднородности (−1,7 % там же); вся карта — меньше 1 %.
#    Фактическое расхождение на каждом пересчёте прогона пишется в журнал (`CoreLossFeedback.refresh_log`).
#    Чем грубее пороги, тем больше эта ошибка; нулевые пороги — пересчёт на каждом шаге (эталон уровня 2).
#
# Это остаётся расщеплением по времени (уровень 2, docs/math/coupled_problem.md §8): источник шага — по состоянию в его
# начале; внутришаговой итерации магнит↔тепло нет.


def remanence_factor(magnet: AnisotropicBHTMagnet, T) -> np.ndarray:
    """b(T) = B_r(T)/B_r0 = 1 − alpha_Br·(T − T0)/100 по массиву температур (тот же множитель, что `magnet.Br`)."""
    return 1.0 - float(magnet.alpha_Br) * (np.asarray(T, dtype=float) - float(magnet.T0)) / 100.0


def magnet_flux_factor(magnet: AnisotropicBHTMagnet, T, retention) -> np.ndarray:
    """Ремнантность ячейки в долях B_r0: r·b(T) — то, что задаёт источник свипа потерь (ν·r·B_r(T))."""
    return np.asarray(retention, dtype=float) * remanence_factor(magnet, T)


def _as_channels(channels, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(q_mm, q_mi, q_ii) по ячейкам магнита; одна карта вместо тройки — пульсация целиком от магнита (q, 0, 0)."""
    if not isinstance(channels, tuple):
        q = np.broadcast_to(np.asarray(channels, dtype=float), (n,))
        return q, np.zeros(n), np.zeros(n)
    if len(channels) != 3:
        raise ValueError("каналы вихревых магнита — (q_mm, q_mi, q_ii).")
    return tuple(np.broadcast_to(np.asarray(c, dtype=float), (n,)) for c in channels)


def rescale_magnet_channel(channels, T, retention, *, magnet: AnisotropicBHTMagnet, resistivity: MagnetResistivity,
                           sigma_T: float, flux_ref) -> np.ndarray:
    """
    Вихревые магнита при состоянии (T, r) по каналам `channels` = (q_mm, q_mi, q_ii), снятым при ремнантности
    `flux_ref` = r_ref·b(T_ref) и проводимости σ(sigma_T): q = σ(T)/σ(sigma_T)·[φ²·q_mm + φ·q_mi + q_ii],
    φ = r·b(T)/flux_ref (см. шапку модуля). Массивы — по ячейкам магнита; одна карта вместо тройки — (q, 0, 0).
    """
    ref = np.asarray(flux_ref, dtype=float)
    if np.any(ref <= 0.0):
        raise ValueError("flux_ref ≤ 0: опорная ремнантность карты должна быть положительной.")
    phi = np.atleast_1d(magnet_flux_factor(magnet, T, retention) / ref)
    n = max(phi.size, np.asarray(channels[0] if isinstance(channels, tuple) else channels).size)
    phi = np.broadcast_to(phi, (n,))
    q_mm, q_mi, q_ii = _as_channels(channels, n)
    return resistivity.conductivity_ratio(T, float(sigma_T)) * (phi * phi * q_mm + phi * q_mi + q_ii)


def magnet_channel_sensitivity(channels, T, retention, *, magnet: AnisotropicBHTMagnet,
                               resistivity: MagnetResistivity, sigma_T: float, flux_ref,
                               H_par=None, include_retention_term: bool = False, dT: float = 0.25) -> np.ndarray:
    """
    Чувствительность вихревых магнита к температуре ∂q_pm/∂T [Вт/(м³·K)] по ячейкам магнита — вклад канала магнита в
    порог разгона (RW′, `runaway.runaway_margin`). Из q_pm = σ(T)/σ(T_σ)·[φ²q_mm + φq_mi + q_ii], φ ∝ r·b(T):
        ∂q_pm/∂T = q_pm·d ln σ/dT + σ(T)/σ(T_σ)·(2φ²q_mm + φq_mi)·[ d ln b/dT + (∂r/∂T)/r ].
    Обратимые члены (σ(T), B_r(T)) ЛОКАЛЬНЫ и точны. Член σ ≤ 0 всегда; потоковый ≤ 0, пока ослабление магнита
    уменьшает пульсацию (2φq_mm + q_mi > 0 — обычный случай; при сильном взаимном гашении пульсаций магнита и тока знак
    может смениться — `runaway_margin` знакопеременную s принимает).
    Необратимый член (`include_retention_term`, по умолчанию выключен) — односторонняя (только нагрев) производная
    ∂r_now/∂T при НЕПОДВИЖНОМ поле H∥ (`H_par`), только в ячейках на главной кривой (r = r_now < 1). Она не учитывает,
    что с ослаблением магнита его собственное размагничивающее поле тоже слабеет, поэтому ЗАВЫШАЕТ стабилизацию —
    выключена, чтобы порог не ошибался в опасную сторону.
    """
    T = np.atleast_1d(np.asarray(T, dtype=float))
    r = np.broadcast_to(np.asarray(retention, dtype=float), T.shape)
    b = remanence_factor(magnet, T)
    phi = magnet_flux_factor(magnet, T, r) / np.asarray(flux_ref, dtype=float)
    q_mm, q_mi, _ = _as_channels(channels, T.size)
    q = rescale_magnet_channel(channels, T, r, magnet=magnet, resistivity=resistivity, sigma_T=sigma_T,
                               flux_ref=flux_ref)
    d_flux = resistivity.conductivity_ratio(T, float(sigma_T)) * (2.0 * phi * phi * q_mm + phi * q_mi)
    dlog_phi = -(float(magnet.alpha_Br) / 100.0) / b
    if include_retention_term:
        if H_par is None:
            raise ValueError("include_retention_term=True требует рабочее поле H_par ячеек магнита.")
        H = np.asarray(H_par, dtype=float)
        drdT = np.zeros_like(r)
        for i in range(r.size):
            r_now = float(magnet.retention_now(H[i], T[i]))
            if r_now < 1.0 and r_now <= r[i] * (1.0 + 1.0e-9) and r[i] > 0.0:
                d = (float(magnet.retention_now(H[i], T[i] + dT))
                     - float(magnet.retention_now(H[i], T[i] - dT))) / (2.0 * dT)
                drdT[i] = min(d, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            dlog_phi = dlog_phi + np.where(r > 0.0, drdT / r, 0.0)
    return q * resistivity.dlog_conductivity_dT(T) + d_flux * dlog_phi


@dataclass(frozen=True, slots=True)
class CoreLossTriggers:
    """
    Пороги полного пересчёта карты потерь ядра (с последнего пересчёта; обоснование — в шапке модуля). Нули — пересчёт
    на каждом шаге (эталон для проверки дешёвого пересчёта).
    """

    d_retention: float = 0.02        # Δ средней по площади доли r
    d_temperature: float = 15.0      # K, наибольшее |ΔT| по ячейкам магнита
    d_knee_fraction: float = 0.01    # прирост доли площади магнита за коленом

    def __post_init__(self) -> None:
        for nm in ("d_retention", "d_temperature", "d_knee_fraction"):
            v = float(getattr(self, nm))
            if not np.isfinite(v) or v < 0.0:
                raise ValueError(f"{nm} должен быть конечным и неотрицательным.")


class CoreLossFeedback:
    """
    Источник потерь ядра, зависящий от состояния магнита (Л-32), для `solve_coupled_magneto_thermal_transient
    (magnet_state_loss=…)`: вызов (T_cells, state) → q (n_cells,) [Вт/м³].

    `q_core` — полная карта ядра при опорном состоянии (`T_ref`, `retention_ref` по ячейкам магнита; скаляры
    допустимы), вихревые магнита в ней — при проводимости σ(`sigma_T`). Вихревые магнита — её значения в `magnet_cells`
    (вне магнита их нет), разделённые по источнику пульсации `magnet_channels` = (q_mm, q_mi, q_ii) по ячейкам магнита
    (`magnet_loss.magnet_rotor_loss_channels`; сумма обязана совпасть с q_core в магните); None — пульсация целиком от
    магнита (q_mi = q_ii = 0 — точно без тока). Они пересчитываются на каждом вызове (`rescale_magnet_channel`); прочее
    (сталь статора и ярма) держится до полного пересчёта. `recompute(T_magnet_cells, retention)` — полный пересчёт при
    фактическом состоянии с той же σ(`sigma_T`): q_core или (q_core, каналы); вызывается, когда срабатывает
    `triggers`. None — без полного пересчёта. Журнал пересчётов — `refresh_log`: на каждый пересчёт — причина,
    состояние и сверка по сечению [Вт/м] — вихревые магнита дешёвым пересчётом от прежней опоры (`pm_rescaled`) против
    полного (`pm_full`), прочая карта до и после (`other_before`, `other_full`), опорная карта магнита до пересчёта
    при σ(`sigma_T`) (`pm_ref_before`): фактическая ошибка между пересчётами, а не оценка. Флаг выхода T магнита за
    данные σ(T) — `sigma_extrapolated`.
    """

    def __init__(self, q_core, *, magnet: AnisotropicBHTMagnet, magnet_cells, cell_areas,
                 resistivity: MagnetResistivity, sigma_T: float, T_ref, retention_ref=1.0, magnet_channels=None,
                 recompute: Callable[[np.ndarray, np.ndarray], object] | None = None,
                 triggers: CoreLossTriggers | None = None, knee_fraction_ref: float = 0.0) -> None:
        q = np.asarray(q_core, dtype=float).reshape(-1)
        idx = np.asarray(magnet_cells, dtype=int).reshape(-1)
        areas = np.asarray(cell_areas, dtype=float).reshape(-1)
        if areas.shape != q.shape:
            raise ValueError("cell_areas — по ячейкам сетки, как q_core.")
        if idx.size == 0:
            raise ValueError("нет ячеек магнита.")
        if not isinstance(resistivity, MagnetResistivity):
            raise ValueError("resistivity — MagnetResistivity (σ(T) магнита, Л-32).")
        self.magnet = magnet
        self.resistivity = resistivity
        self.sigma_T = float(sigma_T)
        self.idx = idx
        self._areas = areas.copy()
        self.a_mag = areas[idx]
        self.recompute = recompute
        self.triggers = triggers or CoreLossTriggers()
        self.refresh_log: list[dict] = []
        self.n_calls = 0
        self._set_reference(q, magnet_channels, np.broadcast_to(np.asarray(T_ref, dtype=float), idx.shape).copy(),
                            np.broadcast_to(np.asarray(retention_ref, dtype=float), idx.shape).copy(),
                            float(knee_fraction_ref))
        self.last_T: np.ndarray | None = None
        self.last_retention: np.ndarray | None = None
        self.last_H_par: np.ndarray | None = None
        self.T_seen: tuple[float, float] | None = None   # (min, max) T магнита за все вызовы — для статуса σ(T)

    # --- опорное состояние (последний полный пересчёт) ---
    def _set_reference(self, q_core: np.ndarray, channels, T_ref: np.ndarray, r_ref: np.ndarray,
                       knee_frac: float) -> None:
        q_mag = q_core[self.idx]
        if channels is None:
            ch = (q_mag.copy(), np.zeros_like(q_mag), np.zeros_like(q_mag))
        else:
            ch = tuple(np.asarray(c, dtype=float).reshape(-1).copy() for c in channels)
            if len(ch) != 3 or any(c.shape != q_mag.shape for c in ch):
                raise ValueError("magnet_channels — три массива (q_mm, q_mi, q_ii) по ячейкам магнита.")
            scale = max(float(np.max(np.abs(q_mag))), 1.0e-300)
            if np.max(np.abs(ch[0] + ch[1] + ch[2] - q_mag)) > 1.0e-9 * scale:
                raise ValueError("каналы вихревых магнита не складываются в карту q_core в магните.")
        self.channels = ch
        self.q_other = q_core.copy()
        self.q_other[self.idx] = 0.0
        self.T_ref = T_ref
        self.r_ref = r_ref
        self.flux_ref = magnet_flux_factor(self.magnet, T_ref, r_ref)
        self.r_mean_ref = float(np.average(r_ref, weights=self.a_mag))
        self.knee_ref = float(knee_frac)

    def _mean_r(self, r: np.ndarray) -> float:
        return float(np.average(r, weights=self.a_mag))

    def _magnet_power(self, channels) -> float:
        """∫ вихревых магнита опорной карты по сечению [Вт/м] — при опорном состоянии и σ(sigma_T)."""
        return float(((channels[0] + channels[1] + channels[2]) * self.a_mag).sum())

    def trigger_reason(self, T_mag, retention, knee_fraction: float) -> str | None:
        """Какой триггер полного пересчёта сработал при данном состоянии (None — ни один)."""
        tr = self.triggers
        dr = abs(self._mean_r(np.asarray(retention, dtype=float)) - self.r_mean_ref)
        if dr > tr.d_retention:
            return "Δr̄=%.4f" % dr
        dT = float(np.max(np.abs(np.asarray(T_mag, dtype=float) - self.T_ref)))
        if dT > tr.d_temperature:
            return "ΔT=%.2f K" % dT
        dk = float(knee_fraction) - self.knee_ref
        if dk > tr.d_knee_fraction:
            return "Δколено=%.4f" % dk
        return None

    # --- канал магнита ---
    def magnet_channel(self, T_mag, retention) -> np.ndarray:
        """Вихревые магнита по его ячейкам при состоянии (T, r) — дешёвый пересчёт от опорных каналов."""
        return rescale_magnet_channel(self.channels, T_mag, retention, magnet=self.magnet,
                                      resistivity=self.resistivity, sigma_T=self.sigma_T, flux_ref=self.flux_ref)

    def density(self, T_mag, retention) -> np.ndarray:
        """Полная карта ядра (n_cells,) при состоянии магнита (T, r) без проверки триггеров."""
        q = self.q_other.copy()
        q[self.idx] = self.magnet_channel(T_mag, retention)
        return q

    def __call__(self, T_cells, state) -> np.ndarray:
        idx = np.asarray(state.idx, dtype=int)
        if idx.shape != self.idx.shape or np.any(idx != self.idx):
            raise ValueError("ячейки магнита состояния и карты потерь не совпадают.")
        T_mag = np.asarray(T_cells, dtype=float)[self.idx]
        r = np.asarray(state.retention, dtype=float).copy()
        knee = float(self.a_mag[np.asarray(state.margins()) < 0.0].sum() / self.a_mag.sum())
        self.n_calls += 1
        if self.recompute is not None:
            reason = self.trigger_reason(T_mag, r, knee)
            if reason is not None:
                out = self.recompute(T_mag.copy(), r.copy())
                q_new, ch = out if isinstance(out, tuple) else (out, None)
                q_new = np.asarray(q_new, dtype=float).reshape(-1)
                if q_new.shape != self.q_other.shape:
                    raise ValueError("recompute вернул карту не той формы.")
                # Сверка дешёвого пересчёта с полным в момент пересчёта (∫ по сечению, Вт/м): насколько отстал канал
                # магнита и прочая карта (сталь) от фактического состояния — замер ошибки между пересчётами.
                pm_ref_before = self._magnet_power(self.channels)
                pm_rescaled = float((self.magnet_channel(T_mag, r) * self.a_mag).sum())
                other_before = float((self.q_other * self._areas).sum())
                self._set_reference(q_new, ch, T_mag.copy(), r.copy(), knee)
                self.refresh_log.append(dict(call=self.n_calls, reason=reason, r_mean=self._mean_r(r),
                                             T_min=float(T_mag.min()), T_max=float(T_mag.max()),
                                             knee_fraction=knee,
                                             pm_ref_before=pm_ref_before, pm_rescaled=pm_rescaled,
                                             pm_full=float((self.magnet_channel(T_mag, r) * self.a_mag).sum()),
                                             other_before=other_before,
                                             other_full=float((self.q_other * self._areas).sum())))
        self.last_T = T_mag
        self.last_retention = r
        self.last_H_par = np.asarray(getattr(state, "H_par", np.full(r.shape, np.nan)), dtype=float).copy()
        lo, hi = float(T_mag.min()), float(T_mag.max())
        self.T_seen = (lo, hi) if self.T_seen is None else (min(self.T_seen[0], lo), max(self.T_seen[1], hi))
        return self.density(T_mag, r)

    @property
    def n_refreshes(self) -> int:
        return len(self.refresh_log)

    @property
    def sigma_extrapolated(self) -> bool:
        """
        Выходила ли температура магнита за диапазон измерений σ(T) источника (`MagnetResistivity.in_data_range`) хоть
        на одном вызове: тогда σ(T) за краем — продолжение прямой, а не данные (как статус «экстраполяция» у B(H,T)).
        """
        return self.T_seen is not None and not self.resistivity.in_data_range(list(self.T_seen))

    # --- порог разгона ---
    def sensitivity(self, T_mag=None, retention=None, H_par=None, *, include_retention_term: bool = False) -> np.ndarray:
        """
        ∂q/∂T канала магнита по ячейкам сетки (n_cells,) [Вт/(м³·K)] при состоянии (T, r) — по умолчанию последнем,
        с которым вызывался источник; для `runaway.runaway_margin` вместе с медью (`machine_runaway_margin`).
        Каналы стали от T в модели не зависят (их зависимость от магнита — через полный пересчёт) — ноль.
        """
        T = self.last_T if T_mag is None else np.asarray(T_mag, dtype=float)
        r = self.last_retention if retention is None else np.asarray(retention, dtype=float)
        H = self.last_H_par if H_par is None else H_par
        if T is None or r is None:
            raise ValueError("состояние не задано и источник ещё не вызывался.")
        s = np.zeros(self.q_other.shape, dtype=float)
        s[self.idx] = magnet_channel_sensitivity(self.channels, T, r, magnet=self.magnet, resistivity=self.resistivity,
                                                 sigma_T=self.sigma_T, flux_ref=self.flux_ref, H_par=H,
                                                 include_retention_term=include_retention_term)
        return s
