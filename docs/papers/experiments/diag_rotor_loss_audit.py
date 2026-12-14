"""
АУДИТ ПОТЕРЬ РОТОРА (п. 1 плана отчёта «2D поле и 3D тепло», 2026-11-27).

ВОПРОС. Карта потерь ядра outrunner 12/14 (Сталь 10, массивный колокол, 7000 об/мин) даёт ~5,1 кВт/м ≈ 150 Вт потерь, не
зависящих от тока (медь при 41 А — ~22 Вт); у серийных дроновых аутраннеров весь холостой ход 10–50 Вт. Откуда 150 Вт и
можно ли им верить?

ЧТО СЧИТАЕТСЯ (одна и та же волна поля в системе ротора, разными формулами):
  0. Разбивка карты кода (`precompute_core_loss_density`) по областям: статор (зубцы/ярмо), магниты, колокол.
  1. Магниты — формула кода: q = σ·w²/12·⟨|dB/dt|²⟩ с w = дуга полюса, ОБЕ компоненты B с одной w; плюс раздельно
     вклад радиальной и тангенциальной компонент.
  2. Магниты — строгая 2D-оценка без реакции вихревых токов (resistance-limited) с НУЛЕВЫМ суммарным током каждого
     куска: J_z = −σ(∂A/∂t − ⟨∂A/∂t⟩_кусок), q = σ⟨(∂A/∂t − C)²⟩ (A_z в ко-вращающихся точках = производная вдоль
     материальной точки). Для N_seg = 1, 2, 4 (куски — равные дуги полюса).
  3. Колокол — формула кода (w_eff = min(толщина, 2δ) по гармоникам, плотность на ВЕСЬ объём ярма) при μ_r = 500/100/50,
     и ПЛОСКАЯ СЛОИСТАЯ модель вихревых токов по гармоникам (`bell_loss_layered`): источник — пространственно-временной
     спектр B_r у поверхности колокола, реакция вихревых токов учтена (экранирование потока). Гистерезис — как в коде.
     (Первая попытка — поверхностный импеданс при НЕэкранированном B_n — давала 0,5–3 кВт: B_n из магнитостатики при
     скин-эффекте не держится, вихревые токи его ослабляют; отброшена.)
  4. Скорость: та же волна (магнитостатика) при 3500 / 7000 / 10500 об/мин.
Режимы: холостой ход и 41 А в угле максимума момента. Магнит NdFeB при 100 °C (σ при 100 °C); SmCo — только σ (магниты).

⚠ Обе оценки колокола — без решения задачи вихревых токов; поверхностный импеданс предполагает линейную сталь с
постоянной μ и δ ≪ толщины. Это проверка порядка величины и чувствительности, а не замена расчёта вихревых токов.

Запуск:  PYTHONPATH=<repo> python docs/papers/experiments/diag_rotor_loss_audit.py [--quick]
Выход:   docs/papers/experiments/output_bfull/rotor_loss_audit.json
"""
from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scenario_paper1 as cfg  # noqa: E402
from magcore.constants import MU0  # noqa: E402
from magcore.domain.magnet_model import n42sh_magnet, sm2co17_magnet  # noqa: E402
from magcore.fem2d.machines.excitation import winding_current_density  # noqa: E402
from magcore.fem2d.machines.iron_loss import hysteresis_density_minor_loops  # noqa: E402
from magcore.fem2d.machines.magnet_loss import (  # noqa: E402
    _rotate,
    harmonic_rate_spectrum,
    magnet_eddy_loss_density_from_waveform,
    magnet_segment_width,
    minimal_rotor_sweep,
    skin_depth,
    solid_steel_loss_density_from_waveform,
)
from magcore.fem2d.machines.pmsm_outrunner import OutrunnerPMSMParams, Region, build_outrunner_spm_pmsm  # noqa: E402
from magcore.fem2d.machines.rotor_sweep import _bary, _solve_at_angle, require_converged  # noqa: E402
from magcore.fem2d.machines.thermal_scenario import precompute_core_loss_density  # noqa: E402
from magcore.fem2d.machines.winding import star_of_slots_layout  # noqa: E402

QUICK = "--quick" in sys.argv
OUT = HERE / "output_bfull"
STEEL = "steel10"
SPEED = cfg.N_OPER
T_MAG = 100.0
MESH = 0.006 if QUICK else 0.004
NPT = 6 if QUICK else 12                # положений на зубцовое деление
N_RING = 14 * (8 if QUICK else 24)      # точек на окружности колокола (кратно числу полюсов)
MU_LIST = [500.0, 100.0, 50.0]
SPEEDS = [3500.0, 7000.0, 10500.0]


def _params():
    return OutrunnerPMSMParams(n_slots=12, n_poles=14, mesh_size=MESH,
                               mesh_size_by_region=None if QUICK else cfg.critical_mesh())


def _locate(mesh, cent, pts):
    """(cell, λ) для каждой точки: ячейка, содержащая точку (как sample_B_at_points), и барицентрические координаты."""
    cells, lams = np.empty(len(pts), dtype=int), np.empty((len(pts), 3))
    for i, p in enumerate(pts):
        order = np.argsort(((cent - p) ** 2).sum(axis=1))
        hit, lam_hit = int(order[0]), None
        for c in order[:12]:
            lam = _bary(p, mesh.cell_vertices(int(c)))
            if lam is not None and min(lam) >= -1e-9:
                hit, lam_hit = int(c), lam
                break
        if lam_hit is None:      # на ребре: ближайший центроид, A — среднее по вершинам
            lam_hit = (1 / 3, 1 / 3, 1 / 3)
        cells[i], lams[i] = hit, lam_hit
    return cells, lams


def sweep(params, magnet, steel, *, i_peak, gamma_elec, span, n_pos):
    """Волна в системе ротора: B в ячейках магнита и колокола, A_z в центроидах ячеек магнита, B на кольце колокола."""
    geo0 = build_outrunner_spm_pmsm(params)
    mag = np.where(geo0.region == int(Region.MAGNET))[0]
    ry = np.where(geo0.region == int(Region.ROTOR_YOKE))[0]
    p_mag = np.array([geo0.mesh.cell_centroid(int(c)) for c in mag])
    p_ry = np.array([geo0.mesh.cell_centroid(int(c)) for c in ry])
    r_ring = params.R_mag_out - 0.05 * params.h_magnet              # у поверхности колокола (B_n непрерывна)
    th = np.arange(N_RING) * 2 * math.pi / N_RING
    p_ring = np.column_stack([r_ring * np.cos(th), r_ring * np.sin(th)])
    layout = star_of_slots_layout(params.n_slots, params.n_poles)
    pp = params.n_poles // 2
    have_i = i_peak != 0.0
    angles = np.arange(n_pos) * span / n_pos
    Bm = np.empty((n_pos, mag.size, 2)); Br_ = np.empty((n_pos, ry.size, 2))
    Am = np.empty((n_pos, mag.size)); Bring = np.empty((n_pos, N_RING, 2))
    conv = np.empty(n_pos, dtype=bool)
    for i, a in enumerate(angles):
        geo = build_outrunner_spm_pmsm(replace(params, rotor_angle=float(a)))
        jz = (winding_current_density(geo, layout, i_peak=i_peak, gamma_elec=float(gamma_elec) + pp * float(a),
                                      turns_per_slot=cfg.TURNS_PER_SLOT) if have_i else None)
        em = _solve_at_angle(geo, magnet, steel, T=T_MAG, retention=None, j_cells=jz)
        conv[i] = bool(em.converged)
        cent = np.array([geo.mesh.cell_centroid(c) for c in range(geo.mesh.n_cells)])
        for pts, dstB, dstA in ((p_mag, Bm, Am), (p_ry, Br_, None), (p_ring, Bring, None)):
            lab = _rotate(pts, a)
            cells, lams = _locate(geo.mesh, cent, lab)
            dstB[i] = _rotate(em.B_cells[cells], -a)
            if dstA is not None:
                verts = np.array([geo.mesh.cells[c] for c in cells])
                dstA[i] = (np.asarray(em.a)[verts] * lams).sum(axis=1)
        print("    положение %2d/%d [%s]" % (i + 1, n_pos, "сошлось" if conv[i] else "НЕ СОШЛОСЬ"), flush=True)
    require_converged(conv, angles, "аудит")
    areas = np.array([geo0.mesh.cell_area(int(c)) for c in range(geo0.mesh.n_cells)])
    return dict(geo0=geo0, mag=mag, ry=ry, p_mag=p_mag, Bm=Bm, Bry=Br_, Am=Am, Bring=Bring, th=th, r_ring=r_ring,
                areas=areas)


def _f_ref(span, speed):
    return (2 * math.pi * speed / 60.0) / span


def magnet_pieces(p_mag, params, n_seg):
    """Номер куска для каждой ячейки магнита: полюс по углу центроида, внутри полюса — равные дуги."""
    th = np.mod(np.arctan2(p_mag[:, 1], p_mag[:, 0]), 2 * math.pi)
    pitch = 2 * math.pi / params.n_poles
    # центр полюса k — там, где центр магнита; находим сдвиг по кругу как круговое среднее остатка
    rem = np.mod(th, pitch)
    shift = math.atan2(np.sin(rem * 2 * math.pi / pitch).mean(), np.cos(rem * 2 * math.pi / pitch).mean())
    shift = np.mod(shift, 2 * math.pi) * pitch / (2 * math.pi)        # угол центра полюса внутри шага
    rel = np.mod(th - shift + 0.5 * pitch, 2 * math.pi)               # 0..2π, полюс k: [k·pitch, (k+1)·pitch)
    pole = np.floor(rel / pitch).astype(int)
    x = rel - pole * pitch                                            # 0..pitch, центр магнита на pitch/2
    half = 0.5 * params.magnet_embrace * pitch
    u = np.clip((x - (0.5 * pitch - half)) / (2 * half), 0.0, 1.0 - 1e-12)
    return pole * n_seg + np.floor(u * n_seg).astype(int)


def magnet_loss_rigorous(sw, params, sigma, freq, n_seg):
    """σ·⟨(∂A/∂t − C_кусок)²⟩·площадь, суммарно по кускам [Вт/м]."""
    A = sw["Am"]
    N = A.shape[0]
    dphi = 2 * math.pi / N
    dA = (np.roll(A, -1, axis=0) - np.roll(A, 1, axis=0)) / (2 * dphi) * (2 * math.pi * freq)   # ∂A/∂t
    a = sw["areas"][sw["mag"]]
    piece = magnet_pieces(sw["p_mag"], params, n_seg)
    P = 0.0
    for k in np.unique(piece):
        m = piece == k
        C = (dA[:, m] * a[m]).sum(axis=1) / a[m].sum()               # среднее по куску в каждый момент
        P += sigma * (((dA[:, m] - C[:, None]) ** 2).mean(axis=0) * a[m]).sum()
    return float(P)


def magnet_loss_code(sw, sigma, freq, w, comp=None):
    """Формула кода, [Вт/м]; comp='r'|'t' — только радиальная/тангенциальная компонента волны."""
    B = sw["Bm"].copy()
    if comp is not None:
        th = np.arctan2(sw["p_mag"][:, 1], sw["p_mag"][:, 0])
        er = np.column_stack([np.cos(th), np.sin(th)]); et = np.column_stack([-np.sin(th), np.cos(th)])
        e = er if comp == "r" else et
        Bc = (B * e[None]).sum(axis=2)
        B = Bc[:, :, None] * e[None]
    idx = np.arange(sw["mag"].size)
    q = magnet_eddy_loss_density_from_waveform(B, idx, idx.size, freq=freq, sigma=sigma, seg_width=w)
    return float((q * sw["areas"][sw["mag"]]).sum())


def bell_loss_code(sw, params, freq, mu_r, coeffs):
    """Формула кода для массивного колокола (вихревые + гистерезис), [Вт/м]; и отдельно гистерезис."""
    idx = np.arange(sw["ry"].size)
    a = sw["areas"][sw["ry"]]
    sig = 1.0 / cfg.STEEL_KINDS[STEEL]["resistivity"]
    q = solid_steel_loss_density_from_waveform(sw["Bry"], idx, idx.size, freq=freq, sigma=sig,
                                               thickness=params.h_rotor_yoke, mu_r=mu_r, coeffs=coeffs)
    qh = hysteresis_density_minor_loops(sw["Bry"], idx, idx.size, freq=freq, coeffs=coeffs)
    return float((q * a).sum()), float((qh * a).sum())


def bell_loss_layered(sw, params, freq, mu_r):
    """
    Вихревые колокола по ПЛОСКОЙ СЛОИСТОЙ модели для каждой гармоники (s, f) пульсации B_r на его поверхности, [Вт/м];
    и доля потока, остающаяся после экранирования вихревыми токами (средневзвешенная по мощности).

    Слои (от статора): статор — идеальное железо с токовым слоем K (источник гармоники); зазор + магнит толщиной
    d = g + h_m с μ₀; колокол — проводящее полупространство, γ = √(k² + jωμ_rμ₀σ), β = γ/μ_r. Решение A = a·ch(ky) + b·sh(ky):
        B_n(d) / B_n(d)|_{колокол = идеальное железо} = k·sh(kd) / (k·sh(kd) + β·ch(kd)),
        P/S = ½·(ω/μ₀)·|A(d)|²·Im β,   A(d) = B_n(d)/(jk).
    Источник: B_n гармоники из магнитостатики, где колокол — нелинейная сталь с большой μ, то есть почти идеальное
    железо; поэтому B_n магнитостатики берётся за B_n при идеальном железе. Плоская геометрия (k = s/R), линейная μ_r колокола.
    """
    th = sw["th"]
    B = sw["Bring"]
    Bn = B[:, :, 0] * np.cos(th)[None] + B[:, :, 1] * np.sin(th)[None]   # B_r(t, θ) в системе ротора
    Bn = Bn - Bn.mean(axis=0, keepdims=True)                               # постоянное в системе ротора не греет
    N, M = Bn.shape
    X = np.fft.fft2(Bn) / (N * M)
    sig = 1.0 / cfg.STEEL_KINDS[STEEL]["resistivity"]
    R = sw["r_ring"]
    d = params.air_gap + params.h_magnet
    P, w_sum, shield = 0.0, 0.0, 0.0
    for mt in range(1, N // 2 + 1):
        om = 2 * math.pi * mt * freq
        for s in range(M):
            s_sig = s if s <= M // 2 else s - M
            if s_sig == 0:
                continue
            amp = (1.0 if (mt == N // 2 and N % 2 == 0) else 2.0) * abs(X[mt, s])   # пик бегущей волны
            if amp == 0.0:
                continue
            k = abs(s_sig) / R
            gam = np.sqrt(k * k + 1j * om * mu_r * MU0 * sig)
            beta = gam / mu_r
            kS, C = k * math.sinh(k * d), math.cosh(k * d)
            ratio = kS / (kS + beta * C)
            Ad = amp * ratio / k                                         # |A(d)|
            p = 0.5 * (om / MU0) * abs(Ad) ** 2 * float(np.imag(beta)) * (2 * math.pi * R)
            P += p
            w_sum += p
            shield += p * abs(ratio)
    return float(P), (shield / w_sum if w_sum > 0 else float("nan"))


def breakdown_code(params, magnet, steel, *, i_peak, gamma, sigma_pm, mu_r=cfg.ROTOR_MU_R):
    """Карта кода — по областям [Вт/м]."""
    span, n_rotor = minimal_rotor_sweep(params, loaded=i_peak != 0.0, positions_per_tooth_pitch=NPT)
    kw = dict(cfg.steel_loss_kwargs(STEEL))
    if kw.get("rotor_solid"):
        kw["rotor_mu_r"] = mu_r
    q = precompute_core_loss_density(
        params, magnet, steel, speed_rpm=SPEED, i_peak=i_peak, gamma_elec=gamma, turns_per_slot=cfg.TURNS_PER_SLOT,
        T=T_MAG, sigma_pm=sigma_pm, magnet_seg_width=magnet_segment_width(params, cfg.N_SEG),
        mech_span=span, n_positions=NPT, rotor_n_positions=n_rotor, method="newton", **kw)
    geo = build_outrunner_spm_pmsm(params)
    a = np.array([geo.mesh.cell_area(c) for c in range(geo.mesh.n_cells)])
    return {Region(r).name.lower(): float((q * a)[geo.region == int(r)].sum()) for r in Region}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    params = _params()
    L = params.axial_length
    nd = n42sh_magnet((1.0, 0.0, 0.0))
    steel = cfg.STEEL_KINDS[STEEL]["curve"]()
    coeffs = cfg.steel_loss_kwargs(STEEL)["steinmetz"]
    sig_nd, sig_sm = cfg.magnet_conductivity("ndfeb", T_MAG), cfg.magnet_conductivity("smco", T_MAG)
    w1 = magnet_segment_width(params, 1)
    report = dict(speed_rpm=SPEED, T_magnet=T_MAG, axial_length=L, quick=QUICK, sigma_ndfeb=sig_nd,
                  sigma_smco=sig_sm, pole_arc_w=w1, rotor_thickness=params.h_rotor_yoke, cases={})
    print("АУДИТ ПОТЕРЬ РОТОРА: %s, %.0f об/мин, магнит %.0f °C, L = %.0f мм, дуга полюса %.1f мм; σ NdFeB %.3g, "
          "SmCo %.3g См/м%s" % (STEEL, SPEED, T_MAG, 1e3 * L, 1e3 * w1, sig_nd, sig_sm,
                                "  [QUICK — грубо]" if QUICK else ""), flush=True)
    i41 = round(cfg.current_for_density(12.0), 1)
    for name, ip in (("no_load", 0.0), ("load_41A", i41)):
        print("\n=== режим %s (i = %.1f А) ===" % (name, ip), flush=True)
        from magcore.fem2d.machines.scenario import machine_scenario
        sc = machine_scenario(params, nd, steel)
        gamma = cfg.max_torque_gamma(sc, i_peak=ip, T=T_MAG).gamma if ip else 0.0
        span, n_pos = minimal_rotor_sweep(params, loaded=ip != 0.0, positions_per_tooth_pitch=NPT)
        case = dict(i_peak=ip, gamma_deg=math.degrees(gamma), span_deg=math.degrees(span), n_positions=n_pos)
        print("  0. карта кода по областям ...", flush=True)
        bd = breakdown_code(params, nd, steel, i_peak=ip, gamma=gamma, sigma_pm=sig_nd)
        case["code_breakdown_W"] = {k: v * L for k, v in bd.items()}
        print("     " + ", ".join("%s %.1f Вт" % (k, v) for k, v in case["code_breakdown_W"].items() if v), flush=True)
        print("  1–3. свип с A_z и кольцом колокола ...", flush=True)
        sw = sweep(params, nd, steel, i_peak=ip, gamma_elec=gamma, span=span, n_pos=n_pos)
        res = {}
        for spd in SPEEDS:
            f = _f_ref(span, spd)
            r = dict(
                magnet_code_nd=magnet_loss_code(sw, sig_nd, f, w1) * L,
                magnet_code_nd_radial=magnet_loss_code(sw, sig_nd, f, w1, "r") * L,
                magnet_code_nd_tangential=magnet_loss_code(sw, sig_nd, f, w1, "t") * L,
                magnet_rigorous_nd={n: magnet_loss_rigorous(sw, params, sig_nd, f, n) * L for n in (1, 2, 4)},
                magnet_rigorous_sm={n: magnet_loss_rigorous(sw, params, sig_sm, f, n) * L for n in (1, 2, 4)},
                magnet_code_sm=magnet_loss_code(sw, sig_sm, f, w1) * L,
                bell={},
            )
            for mu in MU_LIST:
                tot, hyst = bell_loss_code(sw, params, f, mu, coeffs)
                pl, sh = bell_loss_layered(sw, params, f, mu)
                r["bell"][str(mu)] = dict(code_total=tot * L, code_hysteresis=hyst * L, code_eddy=(tot - hyst) * L,
                                          layered_eddy=pl * L, layered_flux_ratio=sh)
            res[str(spd)] = r
            b5 = r["bell"]["500.0"]
            print("  n=%5.0f: магниты код %.1f Вт (радиальная %.1f, тангенц. %.1f), строго N=1/2/4: %s Вт; "
                  "колокол (μ=500) код %.1f (вихр. %.1f, гист. %.1f), слоистая модель %.1f Вт (поток ×%.2f)"
                  % (spd, r["magnet_code_nd"], r["magnet_code_nd_radial"], r["magnet_code_nd_tangential"],
                     "/".join("%.1f" % v for v in r["magnet_rigorous_nd"].values()),
                     b5["code_total"], b5["code_eddy"], b5["code_hysteresis"], b5["layered_eddy"], b5["layered_flux_ratio"]),
                  flush=True)
            for mu in MU_LIST[1:]:
                b = r["bell"][str(mu)]
                print("           колокол μ=%3.0f: код вихр. %.1f Вт, слоистая модель %.1f Вт (поток ×%.2f)"
                      % (mu, b["code_eddy"], b["layered_eddy"], b["layered_flux_ratio"]), flush=True)
        case["by_speed"] = res
        report["cases"][name] = case
    (OUT / ("rotor_loss_audit%s.json" % ("_quick" if QUICK else ""))).write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print("\n[rotor_loss_audit%s.json; %.0f с]" % ("_quick" if QUICK else "", time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
