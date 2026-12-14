"""
СЦЕНАРИЙ «КРЕЙСЕР → ПИК → КРЕЙСЕР»: когда SmCo становится выгоднее NdFeB по характеристикам двигателя.

ТЕЗИС РАБОТЫ (Sergey, 2026-11-24). Мы не доказываем, что магнит размагничивается. Сравниваем, какой магнит при паспортных
характеристиках даёт лучший двигатель — момент, КПД, тягу. Утверждение: в ТЕПЛОНАГРУЖЕННОМ двигателе при пиковых
нагрузках NdFeB ослабевает (обратимо — Br(T), и необратимо — за коленом) настолько, что SmCo становится выгоднее. Вне
теплонагруженных режимов NdFeB заведомо лучше. Мотив — перевозка грузов и длительные полёты: пик может ослабить магнит
так, что аппарату не хватит тяги продолжать полёт.

ПОЧЕМУ НЕ КАРТА B-full. Точка карты — вспышка 45 с с ХОЛОДНОЙ машины (старт при T среды); к концу магнит ещё греется.
По картам 2026-11-23 NdFeB выигрывает по моменту во всех точках (ближе всего Ст10, 82 А, 130 °C: +1,3 %). Реальный пик
приходит на ПРОГРЕТУЮ крейсером машину и длится дольше.

СЦЕНАРИЙ (для каждого магнита, среды и пикового режима):
  A. крейсер — длительный ток ПО НАГРЕВУ (cruise_rating.py: наибольший ток, при котором установившаяся T_max ≤ 155 °C при
     этой среде, один на оба магнита — решение Sergey 2026-11-24, вариант Б) со старта при T среды до установления;
  B. пик — крейсер × кратность режима (`cfg.LOAD_REGIMES`: перегрузка 22/12, пик 33/12) из конечного состояния A (тёплый старт: поле T и
     латч необратимости r), с контрольными точками `CHECKPOINTS` [с]; в каждой — момент и КПД ПРИ ПИКОВОМ токе и момент при
     КРЕЙСЕРСКОМ токе в этом же горячем состоянии; пик прерывается разгоном/пределом изоляции — это тоже результат;
  C. возврат на крейсер — из конца B до установления: сколько крейсерской тяги осталось после пика (необратимая часть).
Угол тока на каждом этапе — максимум момента в состоянии магнита на начало этапа (Л-126). Показатели — как в
`performance_paper1.perf_at_state`: состояние магнита = T hot-spot + равномерная эквивалентная ремнантность 1 − падение
K_e по ЧЕСТНОЙ прогонке ротора (Л-125). Тяга при токовом ограничении ∝ моменту (см. performance_paper1).

ГЛАВНЫЕ ВЕЛИЧИНЫ: t* — длительность пика, после которой момент SmCo ≥ NdFeB (при пиковом токе); тяга на крейсере после
пика относительно крейсера до пика.

Запуск:  PYTHONPATH=<repo> python docs/papers/experiments/scenario_cruise_peak.py [steel10|m270] [--smoke] [--jobs=N]
         [--ambients=70,100,130] [--regimes=overload,peak]
Выход:   docs/papers/experiments/output_bfull/cruise_peak_<сталь>[_smoke].json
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


_POS = [a for a in sys.argv[1:] if not a.startswith("--")]
STEEL = _POS[0] if _POS else "steel10"
SMOKE = "--smoke" in sys.argv
JOBS = int(_opt("jobs", "1"))
AMBIENTS = [float(x) for x in _opt("ambients", "70,100,130").split(",")]
REGIMES = _opt("regimes", "overload,peak").split(",")
OUT = HERE / "output_bfull"

MESH, LOSS_NP, SUBSTEPS = 0.004, 12, 8
DT = cfg.DT                                   # 0,5 с — dt-оракул (крупнее — неверно, см. scenario_paper1)
J_NOMINAL = cfg.LOAD_REGIMES["continuous"][0]    # 12 А/мм² — номинал, к которому заданы кратности пиков
RATING_FILE = OUT / "cruise_rating_steel10.json"


def cruise_density(T_amb):
    """Крейсерская J [А/мм²] при среде — из cruise_rating.py (`--smoke`: номинал 12 А/мм², рейтинг не нужен)."""
    if SMOKE:
        return J_NOMINAL
    rating = json.loads(RATING_FILE.read_text(encoding="utf-8"))["rating"]
    J = rating.get(str(float(T_amb)), {}).get("J_cruise")
    if J is None:
        raise RuntimeError("при среде %.0f °C длительного режима по нагреву нет (%s)" % (T_amb, RATING_FILE.name))
    return float(J)


def peak_density(T_amb, regime):
    return cruise_density(T_amb) * cfg.LOAD_REGIMES[regime][0] / J_NOMINAL
CRUISE_MAX_S = 60.0 if SMOKE else 1800.0      # предел этапа A (если не установился — записывается)
RECOVERY_MAX_S = 60.0 if SMOKE else 1800.0
CHECKPOINTS = [5.0, 10.0] if SMOKE else [20.0, 60.0, 180.0, 600.0]   # с от начала пика
if SMOKE:
    MESH_BY_REGION = None                     # грубая сетка — только проверка сборки, числам не верить
else:
    MESH_BY_REGION = cfg.critical_mesh()


def _magnet(material):
    return (n42sh_magnet if material == "ndfeb" else sm2co17_magnet)((1.0, 0.0, 0.0))


def _params():
    return OutrunnerPMSMParams(n_slots=12, n_poles=14, mesh_size=MESH, mesh_size_by_region=MESH_BY_REGION)


def _scenario(material):
    return machine_scenario(_params(), _magnet(material), cfg.STEEL_KINDS[STEEL]["curve"]())


def run_stage(sc, material, *, i_peak, T_amb, duration, T0=None, retention0=None, T_mag=None, steady=False):
    """Один этап: угол — максимум момента в состоянии магнита на начало этапа; тёплый старт из (T0, retention0)."""
    T_state = T_amb if T_mag is None else T_mag
    gamma = cfg.max_torque_gamma(sc, i_peak=i_peak, T=T_state, retention=retention0).gamma
    span, n_rotor = minimal_rotor_sweep(sc.geometry.params, loaded=True, positions_per_tooth_pitch=LOSS_NP)
    kw = {} if retention0 is None else dict(retention0=retention0)
    res = run_machine_thermal_demag(
        sc, i_peak=i_peak, turns_per_slot=cfg.TURNS_PER_SLOT, gamma_elec=gamma,
        slot_fill=cfg.SLOT_FILL, h=cfg.H_OUT, T_amb=T_amb, h_in=cfg.H_IN, T_frame=T_amb,
        dt=DT, n_steps=max(1, int(round(duration / DT))),
        thermal=cfg.build_thermal_props(material, cfg.N_OPER, STEEL),
        T0=T_amb if T0 is None else T0, T_cap=cfg.T_CAP,
        steady_tol=cfg.STEADY_TOL if steady else None, max_substeps=SUBSTEPS,
        core_losses=True, speed_rpm=cfg.N_OPER, sigma_pm=cfg.magnet_conductivity(material, T_amb),
        magnet_seg_width=magnet_segment_width(sc.geometry.params, cfg.N_SEG),
        loss_mech_span=span, loss_n_positions=LOSS_NP, loss_rotor_n_positions=n_rotor,
        method="newton", **kw, **cfg.steel_loss_kwargs(STEEL),
    )
    return res, gamma


def evaluate(sc, material, res, *, i_eval):
    """Показатели в конечном состоянии этапа при токах i_eval {имя: ток}: как performance_paper1.perf_at_state."""
    from performance_paper1 import perf_at_state     # noqa: E402 — импорт тут: модуль разбирает sys.argv

    tr = res.transient
    chk = cfg.ke_drop_cross_check_recorded(sc, res)
    drop = chk["ke_drop_honest"] if math.isfinite(chk["ke_drop_honest"]) else chk["ke_drop"]
    T_mag = float(tr.T_magnet[-1])
    out = dict(t=float(tr.times[-1]), T_magnet=T_mag, T_max=float(tr.T_max[-1]),
               ke_drop=chk["ke_drop"], ke_drop_honest=chk["ke_drop_honest"], ke_proxy_ok=chk["ke_proxy_ok"],
               ret_min=float(res.retention.min()), loss_w_per_m=float(tr.loss_power[-1]),
               runaway=bool(tr.runaway), cascade=bool(tr.magnet_cascade), em_failed=bool(tr.em_failed),
               stop=str(tr.stop_reason))
    for name, ip in i_eval.items():
        try:
            p = perf_at_state(sc, material, T_magnet=T_mag, ratio=1.0 - drop, i_peak=ip,
                              T_winding=float(tr.T_max[-1]), loss_w_per_m=float(tr.loss_power[-1]))
            # КПД честен только при токе, с которым посчитаны потери этапа
            out[name] = dict(i_peak=ip, torque=p["torque"], gamma_deg=p["gamma_deg"],
                             efficiency=(p["efficiency"] if name == "at_stage_current" else None))
        except Exception as e:     # noqa: BLE001
            out[name] = dict(i_peak=ip, error=str(e)[:160])
    return out


def _state(res):
    return res.transient.T_hist[-1].copy(), res.retention.copy(), float(res.transient.T_magnet[-1])


def _stopped(res):
    tr = res.transient
    return bool(tr.runaway or tr.magnet_cascade or tr.em_failed)


def scenario(task):
    """Этапы A → B → C для (материал, среда, режим пика)."""
    material, T_amb, regime = task
    t0 = time.time()
    sc = _scenario(material)
    rec = dict(material=material, T_amb=T_amb, regime=regime, steel=STEEL,
               regime_duration_s=cfg.LOAD_REGIMES[regime][1])
    try:
        rec.update(J_cruise=cruise_density(T_amb), J_peak=peak_density(T_amb, regime))
        i_c = round(cfg.current_for_density(rec["J_cruise"]), 1)
        i_p = round(cfg.current_for_density(rec["J_peak"]), 1)
        rec.update(i_cruise=i_c, i_peak=i_p)
        # A. крейсер до установления
        resA, gA = run_stage(sc, material, i_peak=i_c, T_amb=T_amb, duration=CRUISE_MAX_S, steady=True)
        rec["cruise"] = dict(evaluate(sc, material, resA, i_eval={"at_stage_current": i_c}), gamma_deg=math.degrees(gA),
                             steady=(not _stopped(resA)) and resA.transient.times[-1] < CRUISE_MAX_S - 1e-9)
        if _stopped(resA):
            rec["note"] = "крейсер не выдержан: %s" % resA.transient.stop_reason
            return _finish(rec, t0)
        # B. пик по контрольным точкам (тёплый старт цепочкой)
        T0, r0, Tm = _state(resA)
        rec["peak"] = []
        t_prev, last = 0.0, resA
        for t_cp in CHECKPOINTS:
            resB, gB = run_stage(sc, material, i_peak=i_p, T_amb=T_amb, duration=t_cp - t_prev,
                                 T0=T0, retention0=r0, T_mag=Tm)
            ev = evaluate(sc, material, resB, i_eval={"at_stage_current": i_p, "at_cruise_current": i_c})
            ev.update(t_peak=t_prev + float(resB.transient.times[-1]), gamma_deg=math.degrees(gB))
            rec["peak"].append(ev)
            last = resB
            if _stopped(resB):
                rec["peak_stopped"] = "пик прерван на %.1f с: %s" % (ev["t_peak"], resB.transient.stop_reason)
                break
            T0, r0, Tm = _state(resB)
            t_prev = t_cp
        # C. возврат на крейсер из последнего ПРИНЯТОГО состояния
        T0, r0, Tm = _state(last) if not _stopped(last) else (T0, r0, Tm)
        resC, gC = run_stage(sc, material, i_peak=i_c, T_amb=T_amb, duration=RECOVERY_MAX_S,
                             T0=T0, retention0=r0, T_mag=Tm, steady=True)
        rec["recovery"] = dict(evaluate(sc, material, resC, i_eval={"at_stage_current": i_c}),
                               gamma_deg=math.degrees(gC))
    except Exception as e:     # noqa: BLE001 — сбой сценария записывается, сбор продолжается
        rec["error"] = str(e)[:240]
    return _finish(rec, t0)


def _finish(rec, t0):
    rec["seconds"] = time.time() - t0
    return rec


def compare(recs):
    """NdFeB против SmCo в одной (среда, режим): t* по моменту на пике и тяга крейсера после пика."""
    by = {(r["T_amb"], r["regime"], r["material"]): r for r in recs}
    rows = []
    for (Ta, rg) in sorted({(r["T_amb"], r["regime"]) for r in recs}):
        nd, sm = by.get((Ta, rg, "ndfeb")), by.get((Ta, rg, "smco"))
        if nd is None or sm is None:
            continue
        row = dict(T_amb=Ta, regime=rg, i_peak=nd.get("i_peak"), i_cruise=nd.get("i_cruise"), checkpoints=[])
        for a, b in zip(nd.get("peak", []), sm.get("peak", [])):
            ta, tb = a["at_stage_current"].get("torque"), b["at_stage_current"].get("torque")
            ca, cb = a["at_cruise_current"].get("torque"), b["at_cruise_current"].get("torque")
            row["checkpoints"].append(dict(
                t_peak=a["t_peak"], T_mag_nd=a["T_magnet"], T_mag_sm=b["T_magnet"],
                ke_drop_nd=a["ke_drop_honest"], ke_drop_sm=b["ke_drop_honest"],
                torque_peak_nd=ta, torque_peak_sm=tb,
                ratio_peak_sm_nd=(tb / ta) if ta and tb else None,
                ratio_cruise_hot_sm_nd=(cb / ca) if ca and cb else None,
                winner_peak=(None if not (ta and tb) else ("SmCo" if tb >= ta else "NdFeB"))))
        t_star = next((c["t_peak"] for c in row["checkpoints"] if c["winner_peak"] == "SmCo"), None)
        row["t_star_s"] = t_star
        for tag, r in (("nd", nd), ("sm", sm)):
            c0 = r.get("cruise", {}).get("at_stage_current", {}).get("torque")
            c1 = r.get("recovery", {}).get("at_stage_current", {}).get("torque")
            row["cruise_torque_before_%s" % tag] = c0
            row["cruise_torque_after_%s" % tag] = c1
            row["cruise_retained_%s" % tag] = (c1 / c0) if c0 and c1 else None
        a1, b1 = row["cruise_torque_after_nd"], row["cruise_torque_after_sm"]
        row["cruise_after_ratio_sm_nd"] = (b1 / a1) if a1 and b1 else None
        rows.append(row)
    return rows


def log(*a):
    print(*a, flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tasks = [(m, Ta, rg) for Ta in AMBIENTS for rg in REGIMES for m in ("ndfeb", "smco")]
    log("=" * 96)
    log("КРЕЙСЕР → ПИК → КРЕЙСЕР [%s%s]: среды %s °C, режимы пика %s, контрольные точки пика %s с"
        % (STEEL, ", SMOKE — грубая сетка, числам не верить" if SMOKE else "", AMBIENTS,
           ["%s %.0f А/мм²" % (r, cfg.LOAD_REGIMES[r][0]) for r in REGIMES], CHECKPOINTS))
    for Ta in AMBIENTS:
        try:
            log("  среда %3.0f °C: крейсер %.2f А/мм² (%.1f А), пики %s"
                % (Ta, cruise_density(Ta), cfg.current_for_density(cruise_density(Ta)),
                   ", ".join("%s %.2f А/мм² (%.1f А)" % (r, peak_density(Ta, r),
                                                         cfg.current_for_density(peak_density(Ta, r)))
                             for r in REGIMES)))
        except RuntimeError as e:
            log("  среда %3.0f °C: %s" % (Ta, e))
    log("крейсер до установления, не дольше %.0f с; возврат — не дольше %.0f с; сценариев %d, процессов %d"
        % (CRUISE_MAX_S, RECOVERY_MAX_S, len(tasks), JOBS))
    log("=" * 96)
    if JOBS > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=JOBS) as pool:
            recs = []
            for r in pool.map(scenario, tasks):
                recs.append(r)
                _log_rec(r)
    else:
        recs = []
        for t in tasks:
            r = scenario(t)
            recs.append(r)
            _log_rec(r)
    rows = compare(recs)
    log("\n" + "=" * 96)
    log("NdFeB против SmCo: момент на ПИКЕ (SmCo/NdFeB) по контрольным точкам; t* — пик, после которого SmCo не хуже")
    for row in rows:
        cps = "  ".join("%.0fс:%s" % (c["t_peak"], "—" if c["ratio_peak_sm_nd"] is None
                                       else "%.3f" % c["ratio_peak_sm_nd"]) for c in row["checkpoints"])
        log("  среда %3.0f °C, %-8s (%.1f А): %s  → t* = %s;  крейсер после пика SmCo/NdFeB = %s"
            % (row["T_amb"], row["regime"], row["i_peak"] or float("nan"), cps,
               "нет" if row["t_star_s"] is None else "%.0f с" % row["t_star_s"],
               "—" if row["cruise_after_ratio_sm_nd"] is None else "%.3f" % row["cruise_after_ratio_sm_nd"]))
    log("=" * 96)
    path = OUT / ("cruise_peak_%s%s.json" % (STEEL, "_smoke" if SMOKE else ""))
    path.write_text(json.dumps(dict(steel=STEEL, smoke=SMOKE, ambients=AMBIENTS, regimes=REGIMES,
                                    checkpoints=CHECKPOINTS, cruise_max_s=CRUISE_MAX_S, records=recs,
                                    comparison=rows), ensure_ascii=False, indent=2, default=float),
                    encoding="utf-8")
    log("[%s сохранён; всего %.0f с]" % (path.name, time.time() - t0))


def _log_rec(r):
    if "error" in r:
        log("  %-5s %3.0f °C %-8s: ОШИБКА %s [%.0fs]" % (r["material"], r["T_amb"], r["regime"], r["error"],
                                                       r["seconds"]))
        return
    c = r.get("cruise", {})
    log("  %-5s %3.0f °C %-8s: крейсер T_маг=%.1f (t=%.0f с, установился=%s) M=%.3f; %s; возврат M=%s [%.0fs]"
        % (r["material"], r["T_amb"], r["regime"], c.get("T_magnet", float("nan")), c.get("t", float("nan")),
           c.get("steady"), c.get("at_stage_current", {}).get("torque", float("nan")),
           " ".join("пик %.0fс: T=%.1f M=%.3f" % (p["t_peak"], p["T_magnet"],
                                                p["at_stage_current"].get("torque", float("nan")))
                    for p in r.get("peak", [])) or r.get("note", ""),
           "%.3f" % r["recovery"]["at_stage_current"]["torque"]
           if "torque" in r.get("recovery", {}).get("at_stage_current", {}) else "—", r["seconds"]))


if __name__ == "__main__":
    main()
