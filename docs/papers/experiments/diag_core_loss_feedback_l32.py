"""
Л-32: потери ядра следят за состоянием магнита (`machines/core_loss_feedback.py`) — замеры к закрытию записи.

Режим `rescale` (≈1 мин): насыщенная машина под нагрузкой (12/14, M270, N42SH, 40 А, 20 вит./паз, 7000 об/мин,
сетка 5 мм, ось d). Опорная карта ядра с каналами — при 60 °C и целом магните. При однородном состоянии (T, r) на
границе триггеров (75 °C, r = 0,98) и далеко за ней (110 °C, r = 0,85) полный пересчёт карты (свипы заново, магнит в
роторной системе, σ при T множителем) — эталон; против него: дешёвый пересчёт канала магнита (σ(T) и ремнантность по
источнику), он же без разделения по источнику и прежняя замороженная карта; вся карта — со сталью, держащейся до
полного пересчёта, как в связке.

Режим `bfull T_amb J` (≈ десятки минут): точка карты B-full (сталь 10, массивный ротор, ось γ = 90°, как в
`harvest_bfull` в режиме map: сетка 4 мм, магнит и зазор по `critical_mesh`, dt 0,5 с, 90 шагов, 12 положений на
зубцовое деление) для NdFeB и SmCo — карта ядра замороженная (`core_loss_feedback=False`, как до 2026-11-19) против
следящей; журнал пересчётов, запас до разгона по меди и по меди с каналом магнита.

Запуск:  PYTHONPATH=<repo> python docs/papers/experiments/diag_core_loss_feedback_l32.py rescale
         PYTHONPATH=<repo> python docs/papers/experiments/diag_core_loss_feedback_l32.py bfull 130 24
Выход:   docs/papers/experiments/output_bfull/l32_rescale.json, l32_bfull_<T>_<J>.json.
Итог 2026-11-19 — в docs/pitfalls.md, Л-32.
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "..")))
import scenario_paper1 as cfg  # noqa: E402
from magcore.domain.magnet_model import n42sh_magnet, sm2co17_magnet  # noqa: E402
from magcore.domain.steel_curves import m270_35a_bh_curve  # noqa: E402
from magcore.fem2d.machines.core_loss_feedback import remanence_factor, rescale_magnet_channel  # noqa: E402
from magcore.fem2d.machines.magnet_loss import (  # noqa: E402
    magnet_segment_width, minimal_rotor_sweep, rotor_side_cells)
from magcore.fem2d.machines.pmsm_outrunner import OutrunnerPMSMParams, build_outrunner_spm_pmsm  # noqa: E402
from magcore.fem2d.machines.rotor_sweep import RotorDamage  # noqa: E402
from magcore.fem2d.machines.scenario import machine_scenario  # noqa: E402
from magcore.fem2d.machines.thermal_scenario import (  # noqa: E402
    machine_runaway_margin, precompute_core_loss_density, run_machine_thermal_demag)

OUT = os.path.join(HERE, "output_bfull")


def _pct(a, b):
    return 100.0 * (float(a) / float(b) - 1.0)


def rescale():
    p = OutrunnerPMSMParams(n_slots=12, n_poles=14, mesh_size=0.005)
    m, steel = n42sh_magnet((1.0, 0.0, 0.0)), m270_35a_bh_curve()
    geo = build_outrunner_spm_pmsm(p)
    mag, _ = rotor_side_cells(geo)
    areas = np.array([geo.mesh.cell_area(c) for c in range(geo.mesh.n_cells)])
    a = areas[mag]
    res = m.resistivity
    span, n_rot = minimal_rotor_sweep(p, loaded=True, positions_per_tooth_pitch=6)      # Л-34
    T_ref = 60.0
    kw = dict(speed_rpm=7000.0, i_peak=40.0, gamma_elec=0.0, turns_per_slot=20.0,
              sigma_pm=float(res.conductivity(T_ref)), magnet_seg_width=magnet_segment_width(p, 1),
              mech_span=span, n_positions=12, rotor_n_positions=n_rot)
    q0, ch0 = precompute_core_loss_density(p, m, steel, T=T_ref, with_channels=True, **kw)
    pm0, all0 = float((q0[mag] * a).sum()), float((q0 * areas).sum())
    out = dict(T_ref=T_ref, magnet_ref_w_per_m=pm0, whole_ref_w_per_m=all0, points=[])
    print("опора 60 °C, r = 1: вихревые магнита %.4g Вт/м, вся карта %.4g Вт/м" % (pm0, all0), flush=True)
    for T, r in ((75.0, 0.98), (110.0, 0.85)):
        fold = r * float(remanence_factor(m, T) / remanence_factor(m, T_ref))      # r·B_r(T) при свипе на T_ref
        q1, _ = precompute_core_loss_density(p, m, steel, T=T_ref, damage=RotorDamage(geo, np.full(mag.size, fold)),
                                             with_channels=True, **kw)
        sig = float(res.conductivity_ratio(T, T_ref))
        full_pm = sig * float((q1[mag] * a).sum())                             # σ(T) — множителем (вихревые ∝ σ)
        full_other = float((q1 * areas).sum()) - float((q1[mag] * a).sum())
        cheap_pm = float((rescale_magnet_channel(ch0, T, r, magnet=m, resistivity=res, sigma_T=T_ref,
                                                 flux_ref=float(remanence_factor(m, T_ref))) * a).sum())
        nosplit_pm = sig * fold ** 2 * pm0
        other0 = all0 - pm0
        pt = dict(T=T, r=r,
                  magnet_cheap_pct=_pct(cheap_pm, full_pm), magnet_no_split_pct=_pct(nosplit_pm, full_pm),
                  magnet_frozen_pct=_pct(pm0, full_pm), steel_lag_pct=_pct(other0, full_other),
                  whole_cheap_pct=_pct(other0 + cheap_pm, full_other + full_pm),
                  whole_frozen_pct=_pct(all0, full_other + full_pm))
        out["points"].append(pt)
        print("T = %g °C, r = %g: магнит — дешёвый %+.2f %%, без разделения %+.2f %%, замороженный %+.2f %%; "
              "сталь отстаёт %+.2f %%; вся карта — дешёвый %+.2f %%, замороженная %+.2f %%"
              % (T, r, pt["magnet_cheap_pct"], pt["magnet_no_split_pct"], pt["magnet_frozen_pct"],
                 pt["steel_lag_pct"], pt["whole_cheap_pct"], pt["whole_frozen_pct"]), flush=True)
    return out


def bfull(T_amb, J):
    steel_kind = "steel10"
    i_peak = round(cfg.current_for_density(J), 1)
    mesh, dt, n_steps, npp = 0.004, 0.5, 90, 12
    out = dict(T_amb=T_amb, J=J, i_peak=i_peak, steel=steel_kind, gamma_deg=90.0, mesh=mesh, dt=dt,
               n_steps=n_steps, positions_per_tooth_pitch=npp, runs={})
    for mat in ("ndfeb", "smco"):
        for feedback in (False, True):
            t0 = time.time()
            params = OutrunnerPMSMParams(n_slots=12, n_poles=14, mesh_size=mesh,
                                         mesh_size_by_region=cfg.critical_mesh())
            magnet = (n42sh_magnet if mat == "ndfeb" else sm2co17_magnet)((1.0, 0.0, 0.0))
            sc = machine_scenario(params, magnet, cfg.STEEL_KINDS[steel_kind]["curve"]())
            span, n_rot = minimal_rotor_sweep(params, loaded=True, positions_per_tooth_pitch=npp)
            thermal = cfg.build_thermal_props(mat, cfg.N_OPER, steel_kind)
            res = run_machine_thermal_demag(
                sc, i_peak=i_peak, turns_per_slot=cfg.TURNS_PER_SLOT, gamma_elec=math.pi / 2.0,
                slot_fill=cfg.SLOT_FILL, h=cfg.H_OUT, T_amb=T_amb, h_in=cfg.H_IN, T_frame=T_amb, dt=dt,
                n_steps=n_steps, thermal=thermal, T0=T_amb, T_cap=cfg.T_CAP, steady_tol=cfg.STEADY_TOL,
                max_substeps=8, core_losses=True, speed_rpm=cfg.N_OPER,
                sigma_pm=cfg.magnet_conductivity(mat, T_amb),
                magnet_seg_width=magnet_segment_width(params, cfg.N_SEG), loss_mech_span=span,
                loss_n_positions=npp, loss_rotor_n_positions=n_rot, core_loss_feedback=feedback,
                **cfg.steel_loss_kwargs(steel_kind))
            tr = res.transient
            d = dict(T_magnet_max=float(res.T_magnet_max), T_max=float(np.max(tr.T_max)),
                     ke_drop_pct=100.0 * float(res.torque_constant_drop), ret_min=float(res.retention.min()),
                     ret_mean_end=float(tr.retention_mean[-1]), loss0_w_per_m=float(tr.loss_power[0]),
                     loss_end_w_per_m=float(tr.loss_power[-1]), t_end=float(tr.times[-1]),
                     stop=str(tr.stop_reason), runaway=bool(tr.runaway), cascade=bool(tr.magnet_cascade),
                     em_failed=bool(tr.em_failed), seconds=time.time() - t0)
            if res.core_loss is not None:
                fb = res.core_loss
                kw = dict(i_peak=i_peak, turns_per_slot=cfg.TURNS_PER_SLOT, slot_fill=cfg.SLOT_FILL, h=cfg.H_OUT,
                          h_in=cfg.H_IN, thermal=thermal)
                d.update(n_refreshes=fb.n_refreshes, n_calls=fb.n_calls, sigma_extrapolated=fb.sigma_extrapolated,
                         refresh_log=fb.refresh_log,
                         lambda_copper=float(machine_runaway_margin(sc, **kw)),
                         lambda_copper_and_magnet=float(machine_runaway_margin(
                             sc, magnet_loss_sensitivity=fb.sensitivity(), **kw)))
            key = "%s_%s" % (mat, "feedback" if feedback else "frozen")
            out["runs"][key] = d
            print(key, {k: v for k, v in d.items() if k != "refresh_log"}, flush=True)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    mode = sys.argv[1] if len(sys.argv) > 1 else "rescale"
    if mode == "rescale":
        out, name = rescale(), "l32_rescale.json"
    elif mode == "bfull":
        T_amb, J = float(sys.argv[2]), float(sys.argv[3])
        out, name = bfull(T_amb, J), "l32_bfull_%g_%g.json" % (T_amb, J)
    else:
        raise SystemExit("режим: rescale | bfull T_amb J")
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)
    print("→", name)


if __name__ == "__main__":
    main()
