"""
ДЛИТЕЛЬНЫЙ (КРЕЙСЕРСКИЙ) ТОК ПО НАГРЕВУ — для сценария «крейсер → пик → крейсер» (scenario_cruise_peak.py).

ПОЧЕМУ. Проба 2026-11-24 (probe_steady.py, 41 А = 12 А/мм², Ст10, обдув 20 Вт/(м²·К)): при среде 70…130 °C длительный
ток доводит машину до предела изоляции — SmCo упирается в 200 °C за 90…200 с, NdFeB «устанавливается» при магните
183…190 °C только потому, что сам размагничивается (ret_min 0,34…0,19) и потери в стали падают с потоком. В такой тепловой
среде (2D-сечение без осевого отвода, обдув «зависание») 12 А/мм² — не длительный режим.

РЕШЕНИЕ Sergey 2026-11-24 (вариант Б): крейсерский ток определяется инженерно — наибольший ток, при котором машина в
УСТАНОВИВШЕМСЯ режиме не превышает T_LIMIT = 155 °C (класс изоляции F) при данной среде. Один ток на оба магнита (тот же
двигатель, тот же режим полёта): берётся меньший из допустимых для NdFeB и SmCo. Пиковые режимы — в тех же кратностях
к крейсеру, что в `cfg.LOAD_REGIMES` (22/12 и 33/12).

Метод: бисекция по плотности тока J в [J_LO, J_HI]; «выдерживает» = вышел на установление (`STEADY_TOL`) с T_max ≤ T_LIMIT;
упёрся в T_LIMIT или не установился за горизонт — «не выдерживает» (консервативно). Сетка грубая: тепловая часть по
сетке сошлась (probe_steady.py, fig_risk_map.py); ток подбирается тепловой, числа повреждения отсюда не берутся.

Запуск:  PYTHONPATH=<repo> python docs/papers/experiments/cruise_rating.py [--ambients=70,100,130] [--jobs=N]
Выход:   docs/papers/experiments/output_bfull/cruise_rating_steel10.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scenario_paper1 as cfg  # noqa: E402
from magcore.domain.magnet_model import n42sh_magnet, sm2co17_magnet  # noqa: E402
from magcore.fem2d.machines.magnet_loss import magnet_segment_width, minimal_rotor_sweep  # noqa: E402
from magcore.fem2d.machines.pmsm_outrunner import OutrunnerPMSMParams  # noqa: E402
from magcore.fem2d.machines.scenario import machine_scenario  # noqa: E402
from magcore.fem2d.machines.thermal_scenario import run_machine_thermal_demag  # noqa: E402


def _opt(name, default):
    return next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--%s=" % name)), default)


STEEL = "steel10"
T_LIMIT = 155.0                     # °C — класс F, решение Sergey 2026-11-24
J_LO, J_HI, J_TOL = 1.0, 12.0, 0.25  # А/мм² СКЗ
HORIZON_S = 1800.0
MESH, LOSS_NP = 0.004, 12
AMBIENTS = [float(x) for x in _opt("ambients", "70,100,130").split(",")]
JOBS = int(_opt("jobs", "1"))
OUT = HERE / "output_bfull"


def trial(material, T_amb, J):
    """Один прогон до установления при плотности тока J: (выдерживает?, сводка)."""
    params = OutrunnerPMSMParams(n_slots=12, n_poles=14, mesh_size=MESH)
    sc = machine_scenario(params, (n42sh_magnet if material == "ndfeb" else sm2co17_magnet)((1.0, 0.0, 0.0)),
                          cfg.STEEL_KINDS[STEEL]["curve"]())
    i_peak = cfg.current_for_density(J)
    span, n_rotor = minimal_rotor_sweep(params, loaded=True, positions_per_tooth_pitch=LOSS_NP)
    gamma = cfg.max_torque_gamma(sc, i_peak=i_peak, T=T_amb).gamma
    t = time.time()
    res = run_machine_thermal_demag(
        sc, i_peak=i_peak, turns_per_slot=cfg.TURNS_PER_SLOT, gamma_elec=gamma,
        slot_fill=cfg.SLOT_FILL, h=cfg.H_OUT, T_amb=T_amb, h_in=cfg.H_IN, T_frame=T_amb,
        dt=cfg.DT, n_steps=int(HORIZON_S / cfg.DT), thermal=cfg.build_thermal_props(material, cfg.N_OPER, STEEL),
        T0=T_amb, T_cap=T_LIMIT, steady_tol=cfg.STEADY_TOL, max_substeps=8,
        core_losses=True, speed_rpm=cfg.N_OPER, sigma_pm=cfg.magnet_conductivity(material, T_amb),
        magnet_seg_width=magnet_segment_width(params, cfg.N_SEG),
        loss_mech_span=span, loss_n_positions=LOSS_NP, loss_rotor_n_positions=n_rotor,
        method="newton", **cfg.steel_loss_kwargs(STEEL),
    )
    tr = res.transient
    steady = "установившийся" in tr.stop_reason
    ok = bool(steady and not tr.runaway and not tr.magnet_cascade and not tr.em_failed
              and float(max(tr.T_max)) <= T_LIMIT)
    return ok, dict(J=J, i_peak=i_peak, ok=ok, steady=steady, T_max=float(max(tr.T_max)),
                    T_magnet=float(res.T_magnet_max), ret_min=float(res.retention.min()), t_end=float(tr.times[-1]),
                    stop=str(tr.stop_reason), seconds=time.time() - t)


def rate(task):
    """Наибольший J, который выдерживает данный магнит при данной среде (бисекция)."""
    material, T_amb = task
    log_ = []
    ok, s = trial(material, T_amb, J_LO)
    log_.append(s)
    if not ok:
        return dict(material=material, T_amb=T_amb, J_max=None, trials=log_,
                    note="даже %.1f А/мм² не выдерживается — длительного режима при этой среде нет" % J_LO)
    ok, s = trial(material, T_amb, J_HI)
    log_.append(s)
    if ok:
        return dict(material=material, T_amb=T_amb, J_max=J_HI, trials=log_, note="выдерживает верх диапазона")
    lo, hi = J_LO, J_HI
    while hi - lo > J_TOL:
        mid = 0.5 * (lo + hi)
        ok, s = trial(material, T_amb, mid)
        log_.append(s)
        lo, hi = (mid, hi) if ok else (lo, mid)
    return dict(material=material, T_amb=T_amb, J_max=lo, trials=log_)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tasks = [(m, Ta) for Ta in AMBIENTS for m in ("ndfeb", "smco")]
    print("ДЛИТЕЛЬНЫЙ ТОК ПО НАГРЕВУ: T_max установившегося режима ≤ %.0f °C; J в [%.1f, %.1f] А/мм², точность %.2f; "
          "среды %s; процессов %d" % (T_LIMIT, J_LO, J_HI, J_TOL, AMBIENTS, JOBS), flush=True)
    if JOBS > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=JOBS) as pool:
            recs = list(pool.map(rate, tasks))
    else:
        recs = [rate(t) for t in tasks]
    rating = {}
    for Ta in AMBIENTS:
        js = [r["J_max"] for r in recs if r["T_amb"] == Ta]
        J = None if any(j is None for j in js) else min(js)
        rating[str(Ta)] = dict(J_cruise=J, i_cruise=(None if J is None else cfg.current_for_density(J)),
                               by_material={r["material"]: r["J_max"] for r in recs if r["T_amb"] == Ta})
    for r in recs:
        print("  %-5s %3.0f °C: J_max = %s   %s" % (r["material"], r["T_amb"],
                                                   "—" if r["J_max"] is None else "%.2f А/мм²" % r["J_max"],
                                                   r.get("note", "")), flush=True)
        for s in r["trials"]:
            print("        J=%5.2f (%5.1f А): %s  T_max=%6.1f  T_маг=%6.1f  ret_min=%.3f  t=%5.0f с  %s [%.0fs]"
                  % (s["J"], s["i_peak"], "ДА " if s["ok"] else "нет", s["T_max"], s["T_magnet"], s["ret_min"],
                     s["t_end"], s["stop"][:50], s["seconds"]), flush=True)
    for Ta, v in rating.items():
        print("СРЕДА %s °C: крейсер J = %s" % (Ta, "нет" if v["J_cruise"] is None
                                             else "%.2f А/мм² (%.1f А)" % (v["J_cruise"], v["i_cruise"])), flush=True)
    path = OUT / ("cruise_rating_%s.json" % STEEL)
    path.write_text(json.dumps(dict(T_limit=T_LIMIT, h_out=cfg.H_OUT, rating=rating, records=recs),
                               ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print("[%s сохранён; всего %.0f с]" % (path.name, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
