"""
§12 п.7 — АНАЛИЗ ЧУВСТВИТЕЛЬНОСТИ вокруг базовой точки решения.

БАЗА задана ЗАРАНЕЕ, по условиям эксплуатации, а не по результату (решение Sergey 2026-11-23, вариант C; §12
coupled_problem.md — условия не подгоняются под ответ): наихудший ДЛИТЕЛЬНЫЙ режим карты B-full — длительный ток
(12 А/мм², как `harvest_bfull.MAP_CURRENTS[0]`) при максимальной расчётной среде карты (130 °C, `harvest_bfull.AMBIENTS`).
NdFeB.

ВОПРОС (вариант D): устойчив ли вывод «на Стали 10 (статор шихт. 0.5 мм + ротор массивный) NdFeB теряет БОЛЬШЕ, чем на
M270 (шихтованный ротор)» на всём правдоподобном диапазоне плохо известных параметров? Мера — падение K_e по честной
прогонке ротора (Л-125): разность Ст10 − M270 и отношение Ст10 / M270 в каждом варианте.

История. До 2026-11-23 база была числом (среда 70 °C, ток 40 А — порог карты 2026-10), а вопрос — качественный: «на Стали 10
NdFeB размагничивается, на M270 — нет». После перехода на найденный угол тока (Л-126) в той точке демага нет ни на одной
стали, а при 130 °C теряют обе (карта 19.11, прокси: Ст10 0,84 %, M270 0,14 % при 41 А) — качественного контраста
нет, есть количественный. Рассматривался и порог «самая холодная среда с потерей» — отвергнут: точка зависит от
ответа, а сетка сред (40/70/100/130) делает «порог» интервалом.

Метод: по одному параметру за раз (OAT) вокруг базы. Параметры только Стали 10 (k_hyst, μ_r ярма ротора, ρ) варьируются
на Стали 10, M270 сравнивается в своей базе; общие (обдув, σ магнита, сегментация) — на обеих сталях с тем же
значением. Для каждого — T магнита, падение K_e (прокси и честная прогонка), ret_min, исход. Плюс контроль SmCo в самом
жёстком варианте на Стали 10 (должен остаться цел).

Угол тока — та же рабочая точка, что в карте B-full: максимум момента для тока и среды (Л-126). До 2026-11-19
здесь стоял `cfg.GAMMA_ELEC = 0` с подписью «worst-case d» — у 12/14 это на 30° от оси +d, то есть ток в
основном НАМАГНИЧИВАЮЩИЙ; база «критическая точка карты» при этом считалась не в той точке, что карта.

Запуск:  PYTHONPATH=<repo> python docs/papers/experiments/sensitivity_paper1.py [--picard] [--jobs=N]
         (N процессов по прогонам; прогоны независимы, результат тот же)
Выход:   docs/papers/experiments/output_bfull/sensitivity.json
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scenario_paper1 as cfg  # noqa: E402
from magcore.domain.magnet_model import n42sh_magnet, sm2co17_magnet  # noqa: E402
from magcore.fem2d.machines.iron_loss import (  # noqa: E402
    STEEL10_ALPHA_LIT,
    STEEL10_DENSITY,
    SteinmetzCoefficients,
)
from magcore.fem2d.machines.magnet_loss import magnet_segment_width, minimal_rotor_sweep  # noqa: E402
from magcore.fem2d.machines.pmsm_outrunner import OutrunnerPMSMParams  # noqa: E402
from magcore.fem2d.machines.scenario import machine_scenario  # noqa: E402
from magcore.fem2d.machines.thermal_scenario import run_machine_thermal_demag  # noqa: E402

OUT = Path(__file__).resolve().parent / "output_bfull"
# Магнитная задача шага: Ньютон (по умолчанию с 2026-10-13); `--picard` — эталон-Пикар для сверки (Л-119),
# сводка — sensitivity_picard.json.
METHOD = "picard" if "--picard" in sys.argv else "newton"
SUFFIX = "_picard" if METHOD == "picard" else ""

JOBS = next((int(a.split("=", 1)[1]) for a in sys.argv[1:] if a.startswith("--jobs=")), 1)

# База — наихудший длительный режим карты B-full, задан заранее (см. шапку). Числа те же, что в `harvest_bfull`
# (MAP_CURRENTS[0] и max(AMBIENTS)); сам модуль не импортируется — он разбирает sys.argv при импорте.
J_LONG = 12.0            # А/мм² СКЗ — длительный режим
T_AMB_MAX = 130.0        # °C — максимальная расчётная среда карты
BASE = dict(T_amb=T_AMB_MAX, i_peak=round(cfg.current_for_density(J_LONG), 1), material="ndfeb",
            rule="задана заранее: длительный ток %.0f А/мм² при максимальной расчётной среде карты %.0f °C "
                 "(решение Sergey 2026-11-23, вариант C)" % (J_LONG, T_AMB_MAX),
            question="Ст10 теряет больше, чем M270 (вариант D)")
STEELS = ("steel10", "m270")
# Сетка: 4 мм — только для регионов вне магнита и зазора; магнит и зазор — политика `mesh_policy` (мельчайшие).
# До 2026-11-18 здесь была равномерная 4 мм, и падение K_e расходилось с боевой сеткой до ×11 (3,66 % против 0,32 %).
MESH, DT, N_STEPS, LOSS_NP, SUBSTEPS = 0.004, 0.5, 90, 12, 8

# Базовые значения варьируемых параметров
B_KH, B_MUR, B_HOUT, B_RHO, B_SIGSC, B_NSEG = 0.10, 500.0, 20.0, 0.14e-6, 1.0, 1

# Диапазоны (обоснование — sources_registry.md, bfull_parameters.md §5). Третий элемент — параметр относится только к
# Стали 10 (у M270 своё значение по datasheet и шихтованный ротор: варьировать его на M270 бессмысленно).
VARIATIONS = [
    ("k_hyst Ст10 [ЛИТ., LOW]", "k_hyst", [0.06, 0.10, 0.15], True),
    ("μ_r ярма ротора (скин)", "mu_r", [200.0, 500.0, 1000.0], True),
    ("h_out обдув", "h_out", [10.0, 20.0, 50.0], False),
    ("ρ стали 10", "rho", [0.13e-6, 0.14e-6, 0.16e-6], True),
    ("σ магнита ×(ШИМ/разброс)", "sigma_scale", [0.85, 1.0, 1.15, 2.0], False),
    ("сегментация магнита N", "n_seg", [1, 2, 4], False),
]
BASE_VALUES = {"k_hyst": B_KH, "mu_r": B_MUR, "h_out": B_HOUT, "rho": B_RHO, "sigma_scale": B_SIGSC, "n_seg": B_NSEG}
STEEL10_ONLY = ("k_hyst", "mu_r", "rho")


def run_case(material="ndfeb", steel="steel10", *, k_hyst=B_KH, mu_r=B_MUR, h_out=B_HOUT, rho=B_RHO,
             sigma_scale=B_SIGSC, n_seg=B_NSEG, T_amb=None, i_peak=None):
    T_amb = BASE["T_amb"] if T_amb is None else T_amb
    i_peak = BASE["i_peak"] if i_peak is None else i_peak
    # магнит и зазор — мельчайшая сетка (политика cfg.critical_mesh), как в карте B-full. До 2026-11-23 здесь, вопреки
    # комментарию у MESH (п. 12 плана 2026-11-18), сетка оставалась равномерной 4 мм: зазор 1 мм не разрешался.
    params = OutrunnerPMSMParams(n_slots=12, n_poles=14, mesh_size=MESH, mesh_size_by_region=cfg.critical_mesh())
    magnet = (n42sh_magnet if material == "ndfeb" else sm2co17_magnet)((1.0, 0.0, 0.0))
    sc = machine_scenario(params, magnet, cfg.STEEL_KINDS[steel]["curve"]())
    # Л-34: под нагрузкой пролёт свипа ротора — период картины токов пазов (у 12/14 — 60°), 12 положений на зубцовое деление
    span, n_rotor = minimal_rotor_sweep(params, loaded=True, positions_per_tooth_pitch=LOSS_NP)
    gamma = cfg.max_torque_gamma(sc, i_peak=i_peak, T=T_amb).gamma       # угол от параметров потерь не зависит
    if steel == "steel10":
        # коэффициенты Штейнмеца: k_eddy ВЫВОДИТСЯ из ρ и толщины листа (физика), k_hyst — варьируем
        cf = SteinmetzCoefficients.from_lamination(
            k_hyst=k_hyst, alpha=STEEL10_ALPHA_LIT, thickness=cfg.LAMINATION_THICKNESS,
            resistivity=rho, density=STEEL10_DENSITY)
        steel_kw = dict(steinmetz=cf, rotor_solid=True, sigma_rotor=1.0 / rho, rotor_mu_r=mu_r)
    else:
        if (k_hyst, mu_r, rho) != (B_KH, B_MUR, B_RHO):
            raise ValueError("k_hyst, μ_r, ρ — параметры Стали 10; у %s они не варьируются" % steel)
        steel_kw = cfg.steel_loss_kwargs(steel)      # как в карте B-full
    res = run_machine_thermal_demag(
        sc, i_peak=i_peak, turns_per_slot=cfg.TURNS_PER_SLOT, gamma_elec=gamma,
        slot_fill=cfg.SLOT_FILL, h=h_out, T_amb=T_amb, h_in=cfg.H_IN, T_frame=T_amb,
        dt=DT, n_steps=N_STEPS, thermal=cfg.build_thermal_props(material, cfg.N_OPER, steel),
        T0=T_amb, T_cap=cfg.T_CAP, steady_tol=cfg.STEADY_TOL, max_substeps=SUBSTEPS,
        core_losses=True, speed_rpm=cfg.N_OPER,
        sigma_pm=cfg.magnet_conductivity(material, T_amb) * sigma_scale,
        magnet_seg_width=magnet_segment_width(params, n_seg),
        loss_mech_span=span, loss_n_positions=LOSS_NP, loss_rotor_n_positions=n_rotor,
        method=METHOD, **steel_kw,
    )
    tr = res.transient
    chk = cfg.ke_drop_cross_check_recorded(sc, res)    # честная прогонка ротора рядом с прокси (Л-125)
    return dict(gamma_deg=math.degrees(gamma),
                T_magnet=float(res.T_magnet_max), ke_drop=float(res.torque_constant_drop),
                ke_drop_honest=chk["ke_drop_honest"], ke_proxy_rel_err=chk["ke_proxy_rel_err"],
                ke_proxy_ok=chk["ke_proxy_ok"], **({"ke_check_error": chk["ke_check_error"]}
                                                   if "ke_check_error" in chk else {}),
                ret_min=float(res.retention.min()), survived=bool(res.survived),
                runaway=bool(tr.runaway), cascade=bool(tr.magnet_cascade),
                em_failed=bool(tr.em_failed), stop=str(tr.stop_reason))


def log(*a):
    print(*a, flush=True)


def _task(task):
    """Один прогон; исключение — результат прогона (перегрев за предел модели), а не сбой сбора."""
    material, steel, kw = task
    t = time.time()
    try:
        r = run_case(material, steel, **kw)
    except Exception as e:
        r = dict(error=str(e)[:160], T_magnet=float("nan"), ke_drop=float("nan"), ke_drop_honest=float("nan"),
                 ke_proxy_rel_err=float("nan"), ke_proxy_ok=False, ret_min=float("nan"), survived=False,
                 runaway=True, cascade=False, em_failed=False, stop="исключение: %s" % str(e)[:80])
    r.update(material=material, steel=steel, seconds=time.time() - t, **kw)
    return r


def _fmt(r):
    return ("T_маг=%6.1f  K_e-drop=%6.2f%% (прогонка %6.2f%%%s)  ret_min=%.3f  выж=%s кск=%s нсх=%s [%.0fs]"
            % (r["T_magnet"], 100 * r["ke_drop"], 100 * r["ke_drop_honest"],
               "" if r["ke_proxy_ok"] else " РАСХОЖДЕНИЕ", r["ret_min"], r["survived"], r["cascade"],
               r["em_failed"], r["seconds"]))


def compare(s10, m270):
    """Ст10 против M270 в одном варианте: разность и отношение падения K_e по честной прогонке ротора."""
    a, b = s10["ke_drop_honest"], m270["ke_drop_honest"]
    ok = bool(np.isfinite(a) and np.isfinite(b))
    return dict(s10_ke_drop_honest=a, m270_ke_drop_honest=b,
                diff=(a - b) if ok else float("nan"),
                ratio=(a / b) if ok and b > 0 else None,          # None: M270 цел (или нет числа)
                s10_greater=bool(ok and a > b), m270_intact=bool(ok and b <= 0.0))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log("=" * 84)
    log("§12 АНАЛИЗ ЧУВСТВИТЕЛЬНОСТИ — база: NdFeB, среда %.0f °C, ток %.1f А (%.0f А/мм²); Сталь 10 против M270"
        % (BASE["T_amb"], BASE["i_peak"], J_LONG))
    log("БАЗА: %s" % BASE["rule"])
    log("ВОПРОС: устойчив ли вывод «на Стали 10 NdFeB теряет больше, чем на M270»?")
    log("=" * 84)

    # все прогоны независимы: база на обеих сталях, варианты (значение базы не пересчитывается — берётся база),
    # общие параметры — на обеих сталях, параметры Стали 10 — только на ней; контроль наихудшего варианта
    worst = dict(k_hyst=0.15, h_out=10.0, sigma_scale=2.0)
    tasks = {("base", s): ("ndfeb", s, {}) for s in STEELS}
    for _, key, values, s10_only in VARIATIONS:
        for v in values:
            if abs(v - BASE_VALUES[key]) < 1e-12:
                continue
            for s in (("steel10",) if s10_only else STEELS):
                tasks[(key, v, s)] = ("ndfeb", s, {key: v})
    tasks[("worst", "smco")] = ("smco", "steel10", dict(worst))
    tasks[("worst", "ndfeb")] = ("ndfeb", "steel10", dict(worst))
    log("прогонов: %d, процессов: %d" % (len(tasks), JOBS))

    keys = list(tasks)
    if JOBS > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=JOBS) as pool:
            res = dict(zip(keys, pool.map(_task, [tasks[k] for k in keys])))
    else:
        res = {k: _task(tasks[k]) for k in keys}

    base = {s: res[("base", s)] for s in STEELS}
    report = {"base": BASE, "method": METHOD, "base_result": base, "runs": {}, "comparison": {}}
    for s in STEELS:
        log("БАЗА %-7s: %s  %s" % (s, _fmt(base[s]), base[s]["stop"][:60]))
    comps = [dict(param="база", value=None, **compare(base["steel10"], base["m270"]))]

    for title, key, values, s10_only in VARIATIONS:
        log("\n--- %s%s ---" % (title, "  (только Ст10; M270 — в своей базе)" if s10_only else ""))
        rows = []
        for v in values:
            is_base = abs(v - BASE_VALUES[key]) < 1e-12
            r10 = base["steel10"] if is_base else res[(key, v, "steel10")]
            rm = base["m270"] if (is_base or s10_only) else res[(key, v, "m270")]
            c = dict(param=key, value=v, **compare(r10, rm))
            rows.append(dict(value=v, steel10=r10, m270=rm, comparison=c))
            if not is_base:
                comps.append(c)
            log("  %-12s=%-9.3g Ст10: %s%s" % (key, v, _fmt(r10), "  <- база" if is_base else ""))
            if not s10_only:
                log("  %-12s %-9s M270: %s" % ("", "", _fmt(rm)))
            log("  %-22s Ст10 − M270 = %+.3f п.п.,  Ст10 / M270 = %s"
                % ("", 100 * c["diff"], "M270 цел" if c["ratio"] is None else "%.2f" % c["ratio"]))
        report["runs"][key] = rows

    sm, nd = res[("worst", "smco")], res[("worst", "ndfeb")]
    report["worst_case"] = {"smco": sm, "ndfeb": nd}
    log("\n--- контроль SmCo в НАИХУДШЕМ варианте на Стали 10 (k_hyst=0.15, h_out=10, σ×2) ---")
    log("  SmCo : %s" % _fmt(sm))
    log("  NdFeB: %s" % _fmt(nd))

    # ВЕРДИКТ устойчивости (D): Ст10 теряет больше M270 во всех вариантах?
    all_runs = list(res.values())
    n_bad = sum(1 for r in all_runs if not r["ke_proxy_ok"])
    n_err = sum(1 for r in all_runs if "error" in r)
    diffs = [c["diff"] for c in comps if np.isfinite(c["diff"])]
    ratios = [c["ratio"] for c in comps if c["ratio"] is not None]
    n_greater = sum(1 for c in comps if c["s10_greater"])
    report["comparison"] = comps
    report["verdict"] = dict(
        n_variants=len(comps), n_s10_greater=n_greater, n_m270_intact=sum(1 for c in comps if c["m270_intact"]),
        diff_min=float(min(diffs)) if diffs else float("nan"), diff_max=float(max(diffs)) if diffs else float("nan"),
        ratio_min=float(min(ratios)) if ratios else None, ratio_max=float(max(ratios)) if ratios else None,
        robust=bool(n_greater == len(comps)), ke_proxy_mismatch=n_bad, n_errors=n_err,
        smco_intact_worst=bool(np.isfinite(sm["ke_drop_honest"]) and sm["ke_drop_honest"] <= 1e-9))
    v = report["verdict"]
    log("\n" + "=" * 84)
    log("ВЕРДИКТ: Ст10 теряет больше M270 в %d из %d вариантов (M270 цел в %d); разность от %+.3f до %+.3f п.п.; "
        "отношение от %s до %s"
        % (n_greater, len(comps), v["n_m270_intact"], 100 * v["diff_min"], 100 * v["diff_max"],
           "—" if v["ratio_min"] is None else "%.2f" % v["ratio_min"],
           "—" if v["ratio_max"] is None else "%.2f" % v["ratio_max"]))
    log("         вывод %s; прокси вне допуска в %d прогонах, исключений %d"
        % ("УСТОЙЧИВ" if v["robust"] else "НЕ УСТОЙЧИВ", n_bad, n_err))
    log("         SmCo в наихудшем варианте %s"
        % ("ЦЕЛ" if v["smco_intact_worst"] else "ПОВРЕЖДЁН (контроль не пройден!)"))
    log("=" * 84)

    (OUT / ("sensitivity%s.json" % SUFFIX)).write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    log("[sensitivity%s.json сохранён; всего %.0f с]" % (SUFFIX, time.time() - t0))


if __name__ == "__main__":
    main()
