"""
P-B7 — B-full харвест Статьи 1: собранный пред-регистрированный сценарий (scenario_paper1)
со ВСЕЙ физикой (дифф. ГУ статор→рама, Тейлор-зазор, core_losses = сталь+магнит+ротор),
рабочая точка — угол тока максимального момента (ищется для каждой точки, Л-126), горячая среда.
Режимы: MODE='smoke' (быстрая проверка сборки) / 'map' (карта) / 'full' (свип).

Запуск:  PYTHONPATH=<repo> python docs/papers/experiments/harvest_bfull.py [smoke|map|full] [steel10|m270] [--picard]
         [--jobs=N]   (N процессов по точкам карты; точки независимы, результат тот же, порядок записей — прежний)
Выход:   docs/papers/experiments/output_bfull/

Падение K_e каждой точки — прокси (`ke_drop`) и рядом честная прогонка ротора (`ke_drop_honest`, Л-125); точки, где они
расходятся сверх допуска или прогонка не сошлась, помечены `ke_proxy_ok = false`.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))   # scenario_paper1 лежит рядом
import scenario_paper1 as cfg  # noqa: E402
from magcore.domain.magnet_model import n42sh_magnet, sm2co17_magnet
from magcore.domain.steel_curves import m270_35a_bh_curve
from magcore.fem2d.machines.magnet_loss import magnet_segment_width, minimal_rotor_sweep
from magcore.fem2d.machines.pmsm_outrunner import OutrunnerPMSMParams
from magcore.fem2d.machines.scenario import machine_scenario
from magcore.fem2d.machines.thermal_scenario import machine_runaway_margin, run_machine_thermal_demag
from magcore.fem2d.runaway import runaway_threshold
from magcore.fem2d.spaces import LagrangeP1Space2D

# Магнитная задача шага: Ньютон (по умолчанию с 2026-10-13); `--picard` — эталон-Пикар для сверки
# (Л-119), сводка — с суффиксом _picard.
METHOD = "picard" if "--picard" in sys.argv else "newton"
JOBS = next((int(a.split("=", 1)[1]) for a in sys.argv[1:] if a.startswith("--jobs=")), 1)
_ARGS = [a for a in sys.argv[1:] if a != "--picard" and not a.startswith("--jobs=")]
MODE = _ARGS[0] if len(_ARGS) > 0 else "smoke"
STEEL_KIND = _ARGS[1] if len(_ARGS) > 1 else "steel10"   # магнитопровод: steel10|m270
SUFFIX = "_picard" if METHOD == "picard" else ""
OUT = Path(__file__).resolve().parent / "output_bfull"

# Оси карты (пред-регистрированы): среда — литературный диапазон (каркас на солнце 55-65°,
# агродрон держат <120°, eVTOL-пики >150° — см. sources_registry.md §4); ток — номинал 40 А …
# перегруз. Свипуются ОБА материала при ПОБИТОВО одинаковых условиях (§12 п.2).
AMBIENTS = [40.0, 70.0, 100.0, 130.0]
# ⚠ Токи ПЕРЕСЧИТАНЫ 2026-09-08 после правки обмотки (20 → 7 вит./паз, аудит 2026-09-03).
#   Прежний список [40, 70, 100, 140] А при 20 витках давал 33…117 А/мм² — свип начинался
#   НА ПИКЕ и уходил за предел разрушения. Теперь токи выводятся из ПЛОТНОСТИ ТОКА, для
#   которой есть нормы (см. `scenario_paper1.LOAD_REGIMES`).
MAP_CURRENTS = [round(cfg.current_for_density(j), 1) for j in (12.0, 18.0, 24.0, 30.0)]

CONF = {
    "smoke": dict(mesh=0.004, currents=[round(cfg.current_for_density(24.0), 1)],
                  ambients=[cfg.T_AMB_HOT], dt=0.5, n_steps=60,
                  loss_np=12, mech_span=None, substeps=8),
    "map": dict(mesh=0.004, currents=MAP_CURRENTS, ambients=AMBIENTS, dt=0.5, n_steps=90,
                loss_np=12, mech_span=None, substeps=8),
    "full": dict(mesh=0.003, currents=cfg.sweep_currents(), ambients=[cfg.T_AMB_HOT], dt=cfg.DT,
                 n_steps=cfg.N_STEPS, loss_np=48, mech_span=2.0 * math.pi, substeps=8),
}[MODE]


def _magnet(material):
    return (n42sh_magnet if material == "ndfeb" else sm2co17_magnet)((1.0, 0.0, 0.0))


def run_point(material, i_peak, T_amb):
    """Транзиент одной точки карты; рабочий угол тока — максимум момента при этом токе и T_среды (Л-126).
    Возвращает (сценарий, результат, `MaxTorqueAngle`)."""
    # магнит и зазор — мельчайшая сетка (политика cfg.critical_mesh, уровень по сходимости)
    params = OutrunnerPMSMParams(n_slots=12, n_poles=14, mesh_size=CONF["mesh"],
                                 mesh_size_by_region=cfg.critical_mesh())
    sc = machine_scenario(params, _magnet(material), cfg.STEEL_KINDS[STEEL_KIND]["curve"]())
    op = cfg.max_torque_gamma(sc, i_peak=i_peak, T=T_amb)     # магнит в начале транзиента: T_среды, цел
    gamma_elec = op.gamma
    # Л-34: mech_span=None — наименьший верный пролёт ротора под нагрузкой (у 12/14 — 60°) с той же плотностью
    # выборки, loss_np положений на зубцовое деление; в режиме full — полный оборот
    span, n_rotor = ((CONF["mech_span"], CONF["loss_np"]) if CONF["mech_span"] is not None else
                     minimal_rotor_sweep(params, loaded=True, positions_per_tooth_pitch=CONF["loss_np"]))
    res = run_machine_thermal_demag(
        sc, i_peak=i_peak, turns_per_slot=cfg.TURNS_PER_SLOT, gamma_elec=gamma_elec,
        slot_fill=cfg.SLOT_FILL, h=cfg.H_OUT, T_amb=T_amb, h_in=cfg.H_IN, T_frame=T_amb,
        dt=CONF["dt"], n_steps=CONF["n_steps"],
        thermal=cfg.build_thermal_props(material, cfg.N_OPER, STEEL_KIND),
        T0=T_amb, T_cap=cfg.T_CAP, steady_tol=cfg.STEADY_TOL, max_substeps=CONF["substeps"],
        core_losses=True, speed_rpm=cfg.N_OPER, sigma_pm=cfg.magnet_conductivity(material, T_amb),
        magnet_seg_width=magnet_segment_width(params, cfg.N_SEG),
        loss_mech_span=span, loss_n_positions=CONF["loss_np"], loss_rotor_n_positions=n_rotor,
        method=METHOD, **cfg.steel_loss_kwargs(STEEL_KIND),
    )
    return sc, res, op    # сценарий — честному пересчёту падения K_e (summarize, Л-125), op — рабочий угол (Л-126)


def energy_balance_err(tr):
    st = np.asarray(tr.stored_energy); lp = np.asarray(tr.loss_power); of = np.asarray(tr.outflow)
    if st.size < 3:
        return float("nan")
    d = np.diff(st) / CONF["dt"]
    return float(np.max(np.abs(d[1:] - (lp[2:] - of[2:])) / np.maximum(np.abs(lp[2:]), 1.0)))


def core_loss_summary(sc, res, material, i_peak):
    """Источник ядра с обратной связью (Л-32): сколько было полных пересчётов карты, вышла ли σ(T) магнита за данные
    источника, и запас до теплового разгона — по одной меди и с каналом магнита (∂q/∂T по состоянию конца расчёта,
    `machine_runaway_margin(magnet_loss_sensitivity=…)`)."""
    fb = res.core_loss
    if fb is None:
        return dict(core_loss_feedback=False)
    kw = dict(i_peak=i_peak, turns_per_slot=cfg.TURNS_PER_SLOT, slot_fill=cfg.SLOT_FILL, h=cfg.H_OUT, h_in=cfg.H_IN,
              thermal=cfg.build_thermal_props(material, cfg.N_OPER, STEEL_KIND))
    out = dict(core_loss_feedback=True, n_core_refreshes=int(fb.n_refreshes),
               core_refresh_reasons=[str(e.get("reason")) for e in fb.refresh_log],
               sigma_extrapolated=bool(fb.sigma_extrapolated))
    try:
        out["lambda_copper"] = float(machine_runaway_margin(sc, **kw))
        out["lambda_copper_and_magnet"] = float(machine_runaway_margin(
            sc, magnet_loss_sensitivity=fb.sensitivity(), **kw))
    except Exception as e:          # запас — диагностика; его сбой не роняет точку, а записывается
        out["lambda_error"] = str(e)[:160]
    return out


def summarize(point):
    sc, res = point
    tr = res.transient
    # Падение K_e: прокси и честная прогонка ротора рядом (Л-125); сбой прогонки записывается, а не роняет точку.
    chk = cfg.ke_drop_cross_check_recorded(sc, res)
    return dict(
        ke_drop_honest=chk["ke_drop_honest"], ke_proxy_rel_err=chk["ke_proxy_rel_err"],
        ke_proxy_ok=chk["ke_proxy_ok"], **({"ke_check_error": chk["ke_check_error"]} if "ke_check_error" in chk
                                           else {}),
        T_magnet_max=float(res.T_magnet_max), ke_drop=float(res.torque_constant_drop),
        ret_min=float(res.retention.min()), survived=bool(res.survived),
        runaway=bool(tr.runaway), cascade=bool(tr.magnet_cascade),
        em_failed=bool(tr.em_failed), method=str(tr.em_method),
        em_iter_max=int(np.max(tr.em_iterations)), em_res_max=float(np.max(tr.em_residual)),
        n_knee_end=int(tr.n_past_knee[-1]), loss0=float(tr.loss_power[0]),
        loss_end=float(tr.loss_power[-1]), t_end=float(tr.times[-1]), n_steps=int(len(tr.times)),
        eb_err=energy_balance_err(tr), stop=str(tr.stop_reason),
        times=[float(x) for x in tr.times], T_max=[float(x) for x in tr.T_max],
        T_magnet=[float(x) for x in tr.T_magnet], retention_mean=[float(x) for x in tr.retention_mean],
        n_past_knee=[int(x) for x in tr.n_past_knee],
    )


def log(*a):
    print(*a, flush=True)


def _point_task(task):
    """Одна точка карты целиком (транзиент + сводка); исключение — результат точки, а не сбой сбора."""
    Ta, ip, tag, key = task
    t = time.time()
    try:
        sc, res, op = run_point(key, ip, Ta)
        s = summarize((sc, res))
        s.update(core_loss_summary(sc, res, key, ip))
        s["op_gamma_deg"] = math.degrees(op.gamma)
        s["op_torque0"] = float(op.torque)
        s["op_shift_from_geometric_q_deg"] = math.degrees(op.shift_from_geometric_q)
    except Exception as e:      # перегрев за предел модели магнита = результат, не сбой
        s = dict(error=str(e)[:160], T_magnet_max=float("nan"), ke_drop=float("nan"),
                 ke_drop_honest=float("nan"), ke_proxy_rel_err=float("nan"), ke_proxy_ok=False,
                 ret_min=float("nan"), survived=False, runaway=True, cascade=False,
                 loss0=float("nan"), loss_end=float("nan"), eb_err=float("nan"),
                 stop="исключение: %s" % str(e)[:80])
    s["i_peak"] = ip
    s["T_amb"] = Ta
    s["seconds"] = time.time() - t
    return s


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log("=" * 78)
    log("P-B7 B-full харвест [MODE=%s, магнитопровод=%s%s, магн. задача: %s]: outrunner 12/14, рабочая точка —"
        " максимум момента"
        % (MODE, STEEL_KIND, ", ротор МАССИВНЫЙ" if cfg.STEEL_KINDS[STEEL_KIND]["rotor_solid"]
           else ", ротор шихтованный", METHOD))
    log("  сетка=%.4f (магнит/зазор %.4f/%.4f) dt=%.2f n_steps=%d loss_np=%d"
        % (CONF["mesh"], cfg.critical_mesh()["magnet"], cfg.critical_mesh()["air_gap"], CONF["dt"],
           CONF["n_steps"], CONF["loss_np"]))
    log("  среды=%s °C   токи=%s А   (ОДИНАКОВЫ обоим материалам, §12)"
        % (CONF["ambients"], CONF["currents"]))
    log("  ⚠ ОДНА конфигурация = отработка физики; вывод о материале НЕ переносится на класс машин")
    log("=" * 78)
    report = {"mode": MODE, "steel_kind": STEEL_KIND, "method": METHOD,
              "conf": {k: (v if not isinstance(v, float) else round(v, 5))
                       for k, v in CONF.items()}, "ndfeb": [], "smco": [],
              "op_gamma": "максимум момента для каждой точки (cfg.max_torque_gamma, Л-126)"}

    # V — порог разгона s_crit (быстро, независимо от сценария)
    params = OutrunnerPMSMParams(n_slots=12, n_poles=14, mesh_size=CONF["mesh"],
                                 mesh_size_by_region=cfg.critical_mesh())
    sc0 = machine_scenario(params, _magnet("ndfeb"), m270_35a_bh_curve())
    space = LagrangeP1Space2D(sc0.geometry.mesh)
    k_cells, _ = cfg.build_thermal_props("ndfeb", cfg.N_OPER).cell_fields(sc0.geometry)
    s_crit = float(runaway_threshold(space, k_cells, cfg.H_OUT))
    report["s_crit"] = s_crit
    log("V. s_crit=%.4g" % s_crit)

    # РАБОЧАЯ ТОЧКА: демаг И момент считаем на ОДНОЙ оси q — угле максимума момента (решение 2026-08-26:
    # демаг здесь ТЕМПЕРАТУРНЫЙ, реальная работа греет магнит; «худший по мгновенному полю» γ и γ = 0 —
    # несогласованы с моментом). ⚠ До 2026-11-19 здесь стояло γ = 90° с подписью «q-ось, MTPA»: γ кода — от
    # оси фазы A, у 12/14 это 0,87 тока по −q и 0,5 тока по −d (РАЗМАГНИЧИВАЮЩЕГО), момент 84 % максимума
    # (Л-126). Теперь угол ищется для каждой точки (`cfg.max_torque_gamma`) и пишется в сводку.
    # cfg.worst_case_gamma оставлена дремать для будущего раздела «авария/field-weakening».
    log("V. рабочая точка — угол максимума момента, ищется для каждой точки (ток, T_среды; Л-126)")

    # свип: среда × ток × материал (в smoke/full — одна среда)
    n_pt = len(CONF["ambients"]) * len(CONF["currents"]) * 2
    done = 0
    tasks = [(Ta, ip, tag, key) for Ta in CONF["ambients"] for ip in CONF["currents"]
             for tag, key in (("NdFeB", "ndfeb"), ("SmCo", "smco"))]
    if JOBS > 1:
        from concurrent.futures import ProcessPoolExecutor
        log("V. %d процессов по точкам" % JOBS)
        pool = ProcessPoolExecutor(max_workers=JOBS)
        # горячие точки (повреждение, полные пересчёты потерь по колену — Л-32) — самые долгие: в очередь первыми;
        # в сводку точки идут в прежнем порядке
        futs = {i: pool.submit(_point_task, tasks[i])
                for i in sorted(range(len(tasks)), key=lambda i: (-tasks[i][0], -tasks[i][1]))}
        results = (futs[i].result() for i in range(len(tasks)))
    else:
        pool, results = None, map(_point_task, tasks)
    for (Ta, ip, tag, key), s in zip(tasks, results):
        report[key].append(s)
        done += 1
        log("  [%2d/%d] %-5s T_ср=%3.0f i=%3.0f γ=%5.1f°: T_mag=%6.1f  K_e-drop=%6.2f%% (прогонка %6.2f%%%s)"
            "  ret_min=%.3f  surv=%s run=%s casc=%s не_сошлась=%s  eb=%.0e  [%.0fs]"
            % (done, n_pt, tag, Ta, ip, s.get("op_gamma_deg", float("nan")), s["T_magnet_max"],
               100 * s["ke_drop"], 100 * s["ke_drop_honest"],
               "" if s["ke_proxy_ok"] else " РАСХОЖДЕНИЕ", s["ret_min"],
               s["survived"], s["runaway"], s["cascade"], s.get("em_failed"), s["eb_err"],
               s["seconds"]))
        (OUT / ("summary_%s_%s%s.json" % (MODE, STEEL_KIND, SUFFIX))).write_text(   # промежуточное
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if pool is not None:
        pool.shutdown()

    pts = [s for key in ("ndfeb", "smco") for s in report[key]]
    bad = [s for s in pts if not s.get("ke_proxy_ok", False)]
    report["ke_cross_check"] = dict(n_points=len(pts), n_mismatch_or_failed=len(bad))
    log("Падение K_e — прокси против прогонки ротора (Л-125): расхождение сверх допуска или сбой прогонки в %d из %d "
        "точек%s" % (len(bad), len(pts), "" if not bad else " — числа этих точек в статью без честного пересчёта не идут"))
    tag_out = "summary_%s_%s%s.json" % (MODE, STEEL_KIND, SUFFIX)
    (OUT / tag_out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    log("\n[%s сохранён; всего %.0f с]" % (tag_out, time.time() - t0))
    log("=" * 78)


if __name__ == "__main__":
    main()
