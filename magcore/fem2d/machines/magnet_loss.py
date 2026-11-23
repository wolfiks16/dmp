from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from magcore.cancel import check as cancel_check
from magcore.constants import MU0
from magcore.domain.magnet_model import AnisotropicBHTMagnet
from magcore.domain.steel_curves import SteelBHCurve
from magcore.fem2d.machines.excitation import winding_current_density
from magcore.fem2d.machines.iron_loss import (
    SteinmetzCoefficients,
    hysteresis_density_minor_loops,
    iron_loss_density_from_waveform,
)
from magcore.fem2d.machines.pmsm_outrunner import (
    OutrunnerPMSMParams,
    Region,
    build_outrunner_spm_pmsm,
)
from magcore.fem2d.machines.rotor_sweep import (
    RotorDamage,
    _solve_at_angle,
    require_converged,
    sample_B_at_points,
)
from magcore.fem2d.machines.winding import star_of_slots_layout

# P-B4: вихревые в МАГНИТЕ + потери в стали РОТОРА — источники тепла, греющие магнит НАПРЯМУЮ.
#
# Ключ: и то и другое наводится ПУЛЬСАЦИЯМИ поля в СИСТЕМЕ РОТОРА (зубцовые + якорные гармоники),
# а НЕ фундаменталом. В лабораторной системе поле магнита огромно и «вращается» → даёт фантомный
# dB/dt; в системе ротора собственное поле магнита ПОСТОЯННО (едет вместе с ним), и остаётся
# только пульсация. Поэтому B снимается в СО-ВРАЩАЮЩИХСЯ точках (лаб = Rot(a)·p_ротор) и вектор
# поворачивается обратно в систему ротора (B_ротор = Rot(−a)·B_лаб).
#
# Вихревые в проводящей пластине шириной w в поле B(t): P_об = (σ·w²/12)·⟨(dB/dt)²⟩ [Вт/м³];
# для синусоиды B_m это σ·w²·(2πf)²·B_m²/24. Сегментация: w→w/N_seg ⇒ P ∝ 1/N_seg².
# Через безразмерную фазу φ∈[0,2π) снятого пролёта: dB/dt = (2π·f_ref)·dB/dφ,
# f_ref = ω_мех/mech_span (для полного оборота = n/60; для зубцового шага = n_slots·n/60).
#
# ГРАНИЦА (честно): скалярная 1D-оценка вихревых (skin depth ≫ w); w — представительная ширина
# сегмента. Полный оборот (mech_span=2π) захватывает ВСЕ гармоники (зубцовые+якорные), но требует
# N≳48 (12 зубцовых пролётов/об); зубцовый шаг (mech_span=2π/n_slots) дёшев и ловит доминирующую
# зубцовую пульсацию, но не якорные/ШИМ-гармоники (последние — через множитель, ШИМ×2, §12).
#
# НЕЗАВИСИМОСТЬ ОТ ПРОЛЁТА (Л-79, 2026-09-11). Пролёт свипа — ЧИСЛОВОЙ параметр: при любом
# пролёте, кратном периоду поля, ответ обязан быть один. Вихревые магнита таковы сами собой:
# (2π·f_ref)²·⟨(dB/dφ)²⟩ = ⟨(dB/dt)²⟩. Члены, зависящие от ЧАСТОТЫ, — скин-слой кольца и
# гистерезис — берут частоту КАЖДОЙ гармоники (m·f_ref) и считают каждую петлю, а не f_ref
# отрезка. Раньше брали f_ref: на холостом ходу IM-8008 при 3801 об/мин пролёт 90° давал
# 41,0 Вт, зубцовый 10° — 27,7 Вт при одной и той же волне. Закреплено тестами
# `test_rotor_loss_span_invariance.py`: волна, повторённая k раз на k-кратном пролёте, даёт
# те же потери.


def rotor_field_period(params: OutrunnerPMSMParams, *, loaded: bool, layout=None) -> float:
    """
    Наименьший механический угол [рад], через который поле в СИСТЕМЕ РОТОРА повторяется (Л-34).

    На холостом ходу ротор видит одинаковые зубцы — период зубцовое деление 2π/Z. Под нагрузкой к ним
    добавляются токи пазов, и период — наименьший сдвиг на m зубцовых делений, после которого картина токов,
    увиденная с ротора, та же: ток паза k + m при электрическом угле, сдвинутом на p·m·(2π/Z), равен току паза
    k до сдвига (`star_of_slots_layout` — та же раскладка, что у свипа; ротор и МДС вращаются синхронно, как в
    `rotor_frame_B_series`). Считается по самой раскладке, а не по формуле: у симметричных обмоток выходит
    2π/НОД(Z, 6p) (12/14 — 60°, 36/40 — 30°), а несимметричная раскладка (у звезды пазов 24/28 «ничьи»
    разрешаются неравномерно) повторяется только через полный оборот.

    Пролёт свипа ротора обязан быть кратен этому углу: волну дифференцируют периодической разностью, и на
    непериодическом отрезке стык даёт ложный скачок, который входит в потери как настоящая гармоника.
    """
    n_slots = int(params.n_slots)
    pitch = 2.0 * math.pi / n_slots
    if not loaded:
        return pitch
    lay = star_of_slots_layout(n_slots, params.n_poles) if layout is None else layout
    p = int(params.n_poles) // 2
    # ток паза k при электрическом угле θ: Re(c_k·e^{jθ}), c_k = знак·e^{−j·2π·фаза/3}
    c = np.asarray(lay.sign_of_slot, dtype=float) * np.exp(-2j * math.pi / 3.0 * np.asarray(lay.phase_of_slot))
    for m in range(1, n_slots + 1):
        if np.allclose(np.roll(c, -m) * np.exp(1j * p * m * pitch), c, rtol=0.0, atol=1e-12):
            return m * pitch
    raise AssertionError("полный оборот — всегда период")      # m = Z: сдвиг на 2π·p ≡ 0


def minimal_rotor_sweep(params: OutrunnerPMSMParams, *, loaded: bool,
                        positions_per_tooth_pitch: int) -> tuple[float, int]:
    """
    Наименьший верный пролёт свипа ротора и число положений на нём при заданной плотности выборки — столько
    положений на зубцовое деление (Л-34): под нагрузкой пролёт длиннее зубцового деления, а шаг по углу тот же,
    иначе центральная разность занизила бы dB/dt зубцовой гармоники. Возвращает (пролёт [рад], положений).
    """
    span = rotor_field_period(params, loaded=loaded)
    pitches = int(round(span / (2.0 * math.pi / params.n_slots)))
    return span, int(positions_per_tooth_pitch) * pitches


def skin_depth(freq: float, sigma: float, mu_r: float) -> float:
    """Глубина проникновения δ=√(2/(ω·μ·σ)) [м] (ω=2πf, μ=μ_r·μ₀)."""
    omega = 2.0 * math.pi * float(freq)
    if omega <= 0.0 or sigma <= 0.0 or mu_r <= 0.0:
        return float("inf")
    return math.sqrt(2.0 / (omega * float(mu_r) * MU0 * float(sigma)))


def effective_eddy_thickness(thickness: float, freq: float, sigma: float, mu_r: float) -> float:
    """
    Эффективная толщина для вихревых потерь с учётом ВЫТЕСНЕНИЯ ТОКА (скин-эффект).

    При δ ≫ w поле проникает насквозь ⇒ классический режим (потери ∝ σw²).
    При δ ≪ w ток вытеснен в скин-слой ⇒ участвует лишь ~δ, и формула ∝ σw² ЗАВЫШАЕТ
    (для массивного ярма Ст10 при 1400 Гц: δ≈0.16 мм против w=3 мм — завышение ~89×).
    Инженерная сшивка режимов: **w_eff = min(w, 2δ)**.

    ⚠ ГРАНИЦА МОДЕЛИ: сшивка приближённая (точное решение — через поверхностный импеданс),
    и δ зависит от μ_r, которая в насыщающейся стали меняется ⇒ параметр входит в анализ
    чувствительности (§12). Для магнита (μ_r≈1.05) δ≈12–15 мм > ширины полюса ⇒ предел не
    срабатывает, и модель P-B4 остаётся классической.
    """
    return min(float(thickness), 2.0 * skin_depth(freq, sigma, mu_r))


def _rotate(v: np.ndarray, angle: float) -> np.ndarray:
    """Повернуть набор 2D-векторов/точек на +angle (Rot(angle)·v)."""
    c, s = math.cos(float(angle)), math.sin(float(angle))
    v = np.asarray(v, dtype=float)
    return np.column_stack([v[:, 0] * c - v[:, 1] * s, v[:, 0] * s + v[:, 1] * c])


def magnet_segment_width(params: OutrunnerPMSMParams, n_seg: int = 1) -> float:
    """
    Представительная ширина сегмента магнита [м] = дуговая ширина полюса / N_seg.
    Дуга полюса = embrace·(2π/n_poles)·R_mag_ср. Сегментация делит её на N_seg.
    """
    r_mag = 0.5 * (params.R_mag_in + params.R_mag_out)
    pole_arc = params.magnet_embrace * (2.0 * math.pi / params.n_poles) * r_mag
    return float(pole_arc / max(int(n_seg), 1))


def magnet_eddy_loss_density_from_waveform(
    B_series: np.ndarray, cell_idx: np.ndarray, n_cells: int, *,
    freq: float, sigma: float, seg_width: float,
) -> np.ndarray:
    """
    Плотность вихревых потерь магнита q_pm [Вт/м³] по ячейкам из волны B_ротор(φ) за пролёт.

    `B_series` (N,P,2) — волна в системе РОТОРА за один снятый пролёт (φ=0…2π в N точках);
    `freq` — f_ref пролёта. P_об = (σ·w²/12)·(2π·f)²·⟨(dB/dφ)²⟩ (для синусоиды = σw²(2πf)²B²/24).
    Чистая функция — проверяется синтетической волной без прогонки ротора.
    """
    B = np.asarray(B_series, dtype=float)
    idx = np.asarray(cell_idx, dtype=int).reshape(-1)
    if B.ndim != 3 or B.shape[1] != idx.size or B.shape[2] != 2:
        raise ValueError("B_series должно быть (N, P, 2) с P = число cell_idx.")
    N = B.shape[0]
    dphi = 2.0 * math.pi / N
    dB = (np.roll(B, -1, axis=0) - np.roll(B, 1, axis=0)) / (2.0 * dphi)   # периодич. производная
    mean_sq = (dB ** 2).sum(axis=2).mean(axis=0)                          # ⟨(dB/dφ)²⟩ по ячейке
    p_vol = (float(sigma) * float(seg_width) ** 2 / 12.0) * (2.0 * math.pi * float(freq)) ** 2 * mean_sq
    q = np.zeros(int(n_cells), dtype=float)
    q[idx] = p_vol
    return q


def harmonic_rate_spectrum(B_series: np.ndarray, freq: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Разложение ⟨(dB/dt)²⟩ волны B (N,P,2) по ГАРМОНИКАМ снятого отрезка.

    Возвращает (f_m, S): f_m = m·freq [Гц] — частоты гармоник m = 0…⌊N/2⌋, S (M,P) — вклад
    гармоники m в ⟨(dB/dt)²⟩ по пробной точке (сумма по компонентам). Вес гармоники — тот же,
    что даёт периодическая центральная разность (sin(mΔφ)/Δφ вместо m), поэтому Σ_m S в точности
    равна среднему, по которому считает `magnet_eddy_loss_density_from_waveform`: разложение
    ничего не меняет, пока множитель от частоты не зависит, и позволяет взять частотно-зависимый
    множитель (скин-слой) у КАЖДОЙ гармоники.
    """
    B = np.asarray(B_series, dtype=float)
    if B.ndim != 3 or B.shape[2] != 2:
        raise ValueError("B_series должно быть (N, P, 2).")
    N = B.shape[0]
    X = np.fft.rfft(B, axis=0)                                   # (M, P, 2)
    m = np.arange(X.shape[0])
    dphi = 2.0 * math.pi / N
    g = np.sin(m * dphi) / dphi                                  # множитель центральной разности
    g[0] = 0.0
    if N % 2 == 0:
        g[-1] = 0.0                                              # Найквист: разность его не видит
    power = (np.abs(X) ** 2).sum(axis=2) * (2.0 / N ** 2)
    S = (2.0 * math.pi * float(freq)) ** 2 * (g ** 2)[:, None] * power
    return m * float(freq), S


def solid_steel_loss_density_from_waveform(
    B_series: np.ndarray, cell_idx: np.ndarray, n_cells: int, *,
    freq: float, sigma: float, thickness: float, mu_r: float,
    coeffs: SteinmetzCoefficients,
) -> np.ndarray:
    """
    Плотность потерь в МАССИВНОЙ (нешихтованной) стали [Вт/м³] по волне B (N,P,2) за снятый
    отрезок, повторяющийся с частотой `freq`.

    Вихревые — по модели сплошного тела со СКИН-ПРЕДЕЛОМ, ПО ГАРМОНИКАМ отрезка: у гармоники m
    своя частота f_m = m·freq и своя эффективная толщина w_eff(f_m) = min(w, 2δ(f_m)):
        q_e = (σ/12)·Σ_m w_eff(f_m)²·S_m,   S_m — вклад гармоники в ⟨(dB/dt)²⟩
    (`harmonic_rate_spectrum`). Гистерезис — по малым петлям (`hysteresis_density_minor_loops`):
    постоянный поток кольца петлю не образует.

    ⚠ ИСПРАВЛЕНО 2026-09-11 (Л-79): раньше и δ, и гистерезис брали частоту повторения отрезка
      `freq` — ответ зависел от выбора пролёта свипа.
    ⚠ Удельные ВИХРЕВЫЕ Вт/кг Штейнмеца здесь НЕПРИМЕНИМЫ: они калиброваны на толщину ЛИСТА
      шихтовки. Гистерезисный член от толщины не зависит и переиспользуется как есть.
    ⚠ ГРАНИЦА МОДЕЛИ: сшивка min(w, 2δ) и замыкание вихревого тока поперёк толщины в каждой
      ячейке — приближения; формулу выбирать по эталонному расчёту вихревых токов.
    """
    B = np.asarray(B_series, dtype=float)
    idx = np.asarray(cell_idx, dtype=int).reshape(-1)
    if B.ndim != 3 or B.shape[1] != idx.size or B.shape[2] != 2:
        raise ValueError("B_series должно быть (N, P, 2) с P = число cell_idx.")
    f_m, S = harmonic_rate_spectrum(B, freq)
    w_eff = np.array([effective_eddy_thickness(thickness, f, sigma, mu_r) for f in f_m])
    q = np.zeros(int(n_cells), dtype=float)
    q[idx] = (float(sigma) / 12.0) * (w_eff[:, None] ** 2 * S).sum(axis=0)
    q += hysteresis_density_minor_loops(B, idx, n_cells, freq=freq, coeffs=coeffs)
    return q


def rotor_frame_B_series(
    params: OutrunnerPMSMParams, magnet: AnisotropicBHTMagnet, steel: SteelBHCurve, *,
    speed_rpm: float, cell_idx: np.ndarray, i_peak: float = 0.0, gamma_elec: float = 0.0,
    turns_per_slot: float = 0.0, T: float = 20.0, mech_span: float | None = None,
    n_positions: int = 48, method: str = "newton", relaxation: float = 0.1, max_iter: int = 300,
    tol: float | None = None, damage: RotorDamage | None = None,
) -> tuple[np.ndarray, float]:
    """
    Волна B в СИСТЕМЕ РОТОРА в заданных ячейках за механический пролёт `mech_span`.

    `cell_idx` — ячейки эталонной (угол 0) геометрии = роторные опорные точки. На каждом угле a
    геометрия перестраивается, поле решается, B снимается в лаб-точках Rot(a)·p_ротор и
    поворачивается в систему ротора Rot(−a)·B_лаб. Возвращает (B_series (N,P,2), f_ref).
    mech_span по умолчанию 2π (полный оборот, все гармоники). f_ref = (2π·n/60)/mech_span.
    Пролёт обязан быть кратен периоду поля в системе ротора (`rotor_field_period`): под нагрузкой — периоду
    обмотки, на холостом ходу — зубцовому делению; иначе — ошибка (Л-34), а не тихо искажённые потери.
    Магнитная задача на угле — `_solve_at_angle` (`method`: Ньютон по умолчанию, 'picard' — эталон с `relaxation`);
    не сошлась хоть на одном положении — `ConvergenceError`: волна из приближения не выдаётся.
    `damage` — состояние магнита в РОТОРНОЙ системе (`RotorDamage`: множитель ремнантности по ячейкам, едет вместе с
    ротором); None — магнит цел (r = 1). Нужен полному пересчёту потерь по фактическому состоянию (Л-32).
    """
    span = 2.0 * math.pi if mech_span is None else float(mech_span)
    have_current = i_peak != 0.0 and turns_per_slot != 0.0
    layout = star_of_slots_layout(params.n_slots, params.n_poles)
    period = rotor_field_period(params, loaded=have_current, layout=layout)
    k = span / period
    if round(k) < 1 or abs(k - round(k)) > 1e-9 * max(1.0, k):
        raise ValueError(
            "пролёт свипа ротора %.6g рад не кратен периоду поля в системе ротора %.6g рад (%s): волна на нём "
            "не периодична, и производная на стыке дала бы ложную гармонику (Л-34). Верный пролёт — "
            "`minimal_rotor_sweep` или полный оборот."
            % (span, period, "под нагрузкой — по картине токов пазов" if have_current else "зубцовое деление"))
    geo0 = build_outrunner_spm_pmsm(params)
    idx = np.asarray(cell_idx, dtype=int).reshape(-1)
    p_rotor = np.array([geo0.mesh.cell_centroid(int(c)) for c in idx], dtype=float)
    p_pairs = params.n_poles // 2

    angles = np.arange(int(n_positions)) * span / int(n_positions)
    B_series = np.empty((int(n_positions), idx.size, 2), dtype=float)
    conv = np.empty(angles.size, dtype=bool)
    for i, a in enumerate(angles):
        cancel_check()                               # отмена расчёта — между положениями ротора
        geo = build_outrunner_spm_pmsm(replace(params, rotor_angle=float(a)))
        gamma_abs = float(gamma_elec) + p_pairs * float(a)
        jz = (winding_current_density(geo, layout, i_peak=i_peak, gamma_elec=gamma_abs,
                                      turns_per_slot=turns_per_slot) if have_current else None)
        ret = None if damage is None else damage.sample(geo)
        em = _solve_at_angle(geo, magnet, steel, T=T, retention=ret, j_cells=jz,
                             method=method, relaxation=relaxation, max_iter=max_iter, tol=tol)
        conv[i] = bool(em.converged)
        lab_pts = _rotate(p_rotor, a)                        # ротор → лаб
        B_lab = sample_B_at_points(geo.mesh, em.B_cells, lab_pts)
        B_series[i] = _rotate(B_lab, -a)                     # лаб → ротор (вектор)
    require_converged(conv, angles, "волна B в системе ротора")

    f_ref = (2.0 * math.pi * float(speed_rpm) / 60.0) / span
    return B_series, f_ref


def magnet_rotor_loss_density(
    params: OutrunnerPMSMParams, magnet: AnisotropicBHTMagnet, steel: SteelBHCurve, *,
    speed_rpm: float, sigma_pm: float, magnet_seg_width: float,
    i_peak: float = 0.0, gamma_elec: float = 0.0, turns_per_slot: float = 0.0, T: float = 20.0,
    steinmetz: SteinmetzCoefficients | None = None, mech_span: float | None = None,
    n_positions: int = 48, method: str = "newton", relaxation: float = 0.1, max_iter: int = 300,
    rotor_solid: bool = False, sigma_rotor: float | None = None,
    rotor_thickness: float | None = None, rotor_mu_r: float = 500.0,
    damage: RotorDamage | None = None,
) -> tuple[np.ndarray, float]:
    """
    Поэлементная карта потерь РОТОР-СТОРОНЫ q [Вт/м³] (n_cells,) = вихревые магнита + сталь ротора
    (оба из поля в системе ротора, греют магнит). ОДИН свип на обе области. Возвращает (q, f_ref).

    `rotor_solid=True` — ярмо ротора **массивное** (не шихтованное, напр. Сталь 10 изделия):
    вихревые считаются по модели сплошного тела со скин-пределом (`sigma_rotor`,
    `rotor_thickness` по умолчанию = радиальная толщина ярма, `rotor_mu_r`), а не по
    удельным Вт/кг Штейнмеца. Гистерезис — в обоих случаях по малым петлям (Л-79).
    Свип и потери разделены: `rotor_frame_B_series` + `rotor_side_loss_density_from_waveform`.
    `damage` — состояние магнита в роторной системе (`RotorDamage`), None — магнит цел; `sigma_pm` — проводимость
    магнита при температуре свипа `T` (вихревые линейны по σ, пересчёт на другую T — `MagnetResistivity`).
    """
    geo0 = build_outrunner_spm_pmsm(params)
    mag_idx, ry_idx = rotor_side_cells(geo0)
    B, f_ref = rotor_frame_B_series(
        params, magnet, steel, speed_rpm=speed_rpm, cell_idx=np.concatenate([mag_idx, ry_idx]),
        i_peak=i_peak, gamma_elec=gamma_elec, turns_per_slot=turns_per_slot, T=T,
        mech_span=mech_span, n_positions=n_positions, method=method, relaxation=relaxation,
        max_iter=max_iter, damage=damage,
    )
    q = rotor_side_loss_density_from_waveform(
        geo0, B, f_ref, sigma_pm=sigma_pm, magnet_seg_width=magnet_seg_width, steinmetz=steinmetz,
        rotor_solid=rotor_solid, sigma_rotor=sigma_rotor, rotor_thickness=rotor_thickness,
        rotor_mu_r=rotor_mu_r)
    return q, f_ref


def magnet_eddy_channels(
    B_full: np.ndarray, B_magnet: np.ndarray, cell_idx: np.ndarray, n_cells: int, *,
    freq: float, sigma: float, seg_width: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Вихревые магнита, разделённые по ИСТОЧНИКУ пульсации (Л-32: «канал магнита» и «канал тока»).

    `B_full` (N,P,2) — волна при рабочем токе, `B_magnet` — при том же состоянии магнита без тока (тот же пролёт и
    положения). Пульсация B = B_m + D, где D = B_full − B_m — всё, что током добавлено к полю магнита. Формула вихревых —
    квадратичная форма волны (периодическая разность линейна, среднее квадратов квадратично), поэтому при умножении
    ремнантности магнита на φ (поле магнита ∝ φ в линейной цепи) ТОЧНО
        q(φ) = φ²·q_mm + φ·q_mi + q_ii,   q_mm = F(B_m), q_ii = F(D), q_mi = F(B_full) − q_mm − q_ii (перекрёстный),
    и q(1) = F(B_full) — карта рабочей точки. Возвращает (q_mm, q_mi, q_ii) по ячейкам сетки (n_cells,). q_mi может
    быть отрицательным (пульсации магнита и тока частично гасят друг друга); q(φ) ≥ 0 при любом φ.
    """
    kw = dict(freq=freq, sigma=sigma, seg_width=seg_width)
    Bf = np.asarray(B_full, dtype=float)
    Bm = np.asarray(B_magnet, dtype=float)
    if Bf.shape != Bm.shape:
        raise ValueError("волны с током и без тока должны быть сняты на одних положениях и в одних ячейках.")
    q_full = magnet_eddy_loss_density_from_waveform(Bf, cell_idx, n_cells, **kw)
    q_mm = magnet_eddy_loss_density_from_waveform(Bm, cell_idx, n_cells, **kw)
    q_ii = magnet_eddy_loss_density_from_waveform(Bf - Bm, cell_idx, n_cells, **kw)
    return q_mm, q_full - q_mm - q_ii, q_ii


def magnet_rotor_loss_channels(
    params: OutrunnerPMSMParams, magnet: AnisotropicBHTMagnet, steel: SteelBHCurve, *,
    speed_rpm: float, sigma_pm: float, magnet_seg_width: float,
    i_peak: float = 0.0, gamma_elec: float = 0.0, turns_per_slot: float = 0.0, T: float = 20.0,
    steinmetz: SteinmetzCoefficients | None = None, mech_span: float | None = None,
    n_positions: int = 48, method: str = "newton", relaxation: float = 0.1, max_iter: int = 300,
    rotor_solid: bool = False, sigma_rotor: float | None = None,
    rotor_thickness: float | None = None, rotor_mu_r: float = 500.0,
    damage: RotorDamage | None = None,
) -> tuple[np.ndarray, float, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    То же, что `magnet_rotor_loss_density` (карта ротор-стороны — та же, теми же вызовами), плюс разделение вихревых
    магнита по источнику пульсации (`magnet_eddy_channels`) для пересчёта по состоянию магнита в связке (Л-32).
    При токе — второй свип ротора без тока на тех же положениях; без тока канал целиком магнитный (q_mi = q_ii = 0).
    Возвращает (q, f_ref, (q_mm, q_mi, q_ii)) — каналы по ячейкам МАГНИТА (порядок `rotor_side_cells`).
    """
    geo0 = build_outrunner_spm_pmsm(params)
    mag_idx, ry_idx = rotor_side_cells(geo0)
    nm = mag_idx.size
    sweep = dict(speed_rpm=speed_rpm, T=T, mech_span=mech_span, n_positions=n_positions, method=method,
                 relaxation=relaxation, max_iter=max_iter, damage=damage)
    B, f_ref = rotor_frame_B_series(
        params, magnet, steel, cell_idx=np.concatenate([mag_idx, ry_idx]),
        i_peak=i_peak, gamma_elec=gamma_elec, turns_per_slot=turns_per_slot, **sweep)
    q = rotor_side_loss_density_from_waveform(
        geo0, B, f_ref, sigma_pm=sigma_pm, magnet_seg_width=magnet_seg_width, steinmetz=steinmetz,
        rotor_solid=rotor_solid, sigma_rotor=sigma_rotor, rotor_thickness=rotor_thickness,
        rotor_mu_r=rotor_mu_r)
    B_mag = B[:, :nm]
    if i_peak != 0.0 and turns_per_slot != 0.0:
        B_m, _ = rotor_frame_B_series(params, magnet, steel, cell_idx=mag_idx, **sweep)
    else:
        B_m = B_mag
    nc = geo0.mesh.n_cells
    ch = magnet_eddy_channels(B_mag, B_m, mag_idx, nc, freq=f_ref, sigma=sigma_pm, seg_width=magnet_seg_width)
    return q, f_ref, tuple(c[mag_idx] for c in ch)


def rotor_side_cells(geometry) -> tuple[np.ndarray, np.ndarray]:
    """Ячейки ротор-стороны эталонной геометрии: (магнит, ярмо ротора) — в этом порядке идёт волна."""
    mag_idx = np.where(geometry.region == int(Region.MAGNET))[0]
    ry_idx = np.where(geometry.region == int(Region.ROTOR_YOKE))[0]
    return mag_idx, ry_idx


def rotor_side_loss_density_from_waveform(
    geometry, B_series: np.ndarray, f_ref: float, *, sigma_pm: float, magnet_seg_width: float,
    steinmetz: SteinmetzCoefficients | None = None, rotor_solid: bool = False,
    sigma_rotor: float | None = None, rotor_thickness: float | None = None,
    rotor_mu_r: float = 500.0,
) -> np.ndarray:
    """
    Карта потерь ротор-стороны q [Вт/м³] (n_cells,) по УЖЕ СНЯТОЙ волне B (N,P,2) в ячейках
    `rotor_side_cells(geometry)` (сначала магнит, затем ярмо) за отрезок с частотой повторения
    `f_ref`. Отделено от свипа, чтобы дорогую волну можно было хранить, а формулы — менять
    без новых свипов.
    """
    mag_idx, ry_idx = rotor_side_cells(geometry)
    B = np.asarray(B_series, dtype=float)
    if B.ndim != 3 or B.shape[1] != mag_idx.size + ry_idx.size or B.shape[2] != 2:
        raise ValueError("волна должна быть (N, P, 2) по ячейкам rotor_side_cells(geometry).")
    nc = geometry.mesh.n_cells
    nm = mag_idx.size
    cf = steinmetz or SteinmetzCoefficients.m270_35a_cogent()
    q = magnet_eddy_loss_density_from_waveform(
        B[:, :nm], mag_idx, nc, freq=f_ref, sigma=sigma_pm, seg_width=magnet_seg_width)
    if rotor_solid:
        if sigma_rotor is None:
            raise ValueError("rotor_solid=True требует sigma_rotor (проводимость стали ротора).")
        w = geometry.params.h_rotor_yoke if rotor_thickness is None else float(rotor_thickness)
        q += solid_steel_loss_density_from_waveform(
            B[:, nm:], ry_idx, nc, freq=f_ref, sigma=sigma_rotor, thickness=w,
            mu_r=rotor_mu_r, coeffs=cf)
    else:
        q += iron_loss_density_from_waveform(B[:, nm:], ry_idx, nc, freq=f_ref, coeffs=cf,
                                             hysteresis="loops")
    return q
