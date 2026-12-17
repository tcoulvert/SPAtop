import os

import h5py as h5
import mplhep as hep
import matplotlib.pyplot as plt
import numpy as np

from src.analysis.merged import parse_merged_w_target
from src.analysis.utils import calc_pur, calc_eff

plt.rcParams.update({'font.size': 8})  # 'text.usetex': True
hep.style.use(hep.style.ROOT)
colors = ['#3f90da', '#ffa90e', '#bd1f01', '#94a4a2', '#832db6', '#92dadd', '#e76300', '#717581', '#b9ac70']  # '#01bd9b' for vanilla

def calc_pur_eff(target_path, pred_path, bins_dict, mode: str='pur_eff', chi2: bool=False):
    # open files
    pred_h5 = h5.File(pred_path, "a")
    target_h5 = h5.File(target_path)
    small_jet_radius = 0.5 if 'collide2v' not in pred_path.lower() and 'cmsttjet' not in pred_path.lower() else 0.4
    print(f"Using AK{int(10*small_jet_radius)} jets")

    LUT_boosted, LUT_semiresolved_qq, LUT_semiresolved_bq, LUT_resolved, LUT_merged = None, None, None, None, None

    ## generate look up tables ##
    # boosted
    if 'FB' in bins_dict:
        LUT_boosted = parse_merged_w_target(target_h5, pred_h5, reco_regex='FB', chi2=chi2, small_jet_radius=small_jet_radius)

    # semi-resolved
    # qq
    if 'SRQQ' in bins_dict:
        LUT_semiresolved_qq = parse_merged_w_target(target_h5, pred_h5, reco_regex='SRqq', chi2=chi2, small_jet_radius=small_jet_radius)
    # bq
    if 'SRBQ' in bins_dict:
        LUT_semiresolved_bq = parse_merged_w_target(target_h5, pred_h5, reco_regex='SRbq', chi2=chi2, small_jet_radius=small_jet_radius)

    # resolved
    if 'FR' in bins_dict:
        LUT_resolved = parse_merged_w_target(target_h5, pred_h5, reco_regex='FR', chi2=chi2, small_jet_radius=small_jet_radius)

    # merged
    if 'ALL' in bins_dict:
        LUT_merged = parse_merged_w_target(target_h5, pred_h5, chi2=chi2, small_jet_radius=small_jet_radius)


    ## calculate efficiencies and purities for b+r, b, and r (and srqq, srbq if available) ##
    results = {}
    if 'pur' in mode.lower():
        if 'ALL' in bins_dict: results["pur_m"], results["purerr_m"] = calc_pur(LUT_merged, bins_dict['ALL'], type_='Merged')
        if 'FB' in bins_dict: results["pur_b"], results["purerr_b"] = calc_pur(LUT_boosted, bins_dict['FB'], type_='FB')
        if 'FR' in bins_dict: results["pur_r"], results["purerr_r"] = calc_pur(LUT_resolved, bins_dict['FR'], type_='FR')
        if 'SRQQ' in bins_dict: results["pur_srqq"], results["purerr_srqq"] = calc_pur(LUT_semiresolved_qq, bins_dict['SRQQ'], type_='SRQQ')
        if 'SRBQ' in bins_dict: results["pur_srbq"], results["purerr_srbq"] = calc_pur(LUT_semiresolved_bq, bins_dict['SRBQ'], type_='SRBQ')
    if 'eff' in mode.lower():
        if 'ALL' in bins_dict: results["eff_m"], results["efferr_m"] = calc_eff(LUT_merged, bins_dict['ALL'], type_='Merged')
        if 'FB' in bins_dict: results["eff_b"], results["efferr_b"] = calc_eff(LUT_boosted, bins_dict['FB'], type_='FB')
        if 'FR' in bins_dict: results["eff_r"], results["efferr_r"] = calc_eff(LUT_resolved, bins_dict['FR'], type_='FR')
        if 'SRQQ' in bins_dict: results["eff_srqq"], results["efferr_srqq"] = calc_eff(LUT_semiresolved_qq, bins_dict['SRQQ'], type_='SRQQ')
        if 'SRBQ' in bins_dict: results["eff_srbq"], results["efferr_srbq"] = calc_eff(LUT_semiresolved_bq, bins_dict['SRBQ'], type_='SRBQ')

    pred_h5.close(); target_h5.close()

    return results


# I started to use "efficiency" for describing how many gen tops were reconstructed
# and "purity" for desrcribing how many reco tops are actually gen tops
def plot_pur_eff_w_dict(
    plot_dict, save_path=None, proj_name=None, 
    bins_dict={
        'FR': (0, 300, 10), 
        'SRQQ': (100, 400, 10), 'SRBQ': (100, 400, 10), 
        'FB': (200, 1000, 50), 
        'ALL': (0, 1000, 50),
    }, 
    plot_emu_boost: bool=False, plot_emu_semi: bool=False
):
    bins_dict = {key.upper(): (round((val[1] - val[0]) / val[2]), val[0], val[1]) for key, val in bins_dict.items()}

    plot_bins_dict = {
        key: np.append(bins, 2 * bins[-1] - bins[-2])
        for key, bins in bins_dict.items()
    }
    bin_centers_dict = {
        key: [(plot_bins[i] + plot_bins[i + 1]) / 2 for i in range(plot_bins.size - 1)]
        for key, plot_bins in plot_bins_dict.items()
    }
    xerr_dict = {
        key: (plot_bins[1] - plot_bins[0]) / 2 * np.ones(plot_bins.shape[0] - 1)
        for key, plot_bins in plot_bins_dict.items()
    }

    # m: merged (b++sr+r)
    # b: boosted
    # r: resolved
    fig_m, ax_m = plt.subplots(1, 2, figsize=(30, 10))
    fig_b, ax_b = plt.subplots(1, 2, figsize=(30, 10))
    fig_r, ax_r = plt.subplots(1, 2, figsize=(30, 10))
    fig_srqq, ax_srqq = plt.subplots(1, 2, figsize=(30, 10))
    fig_srbq, ax_srbq = plt.subplots(1, 2, figsize=(30, 10))

    ## preset figure labels, titles, limits, etc. ##
    # merged
    ax_m[0].set(
        xlabel=r"All categories Reco top pT (GeV)",
        ylabel=r"Reconstruction Purity",
        title=f"Reconstruction Purity vs. All category Reco top pT",
    )
    ax_m[1].set(
        xlabel=r"All categories Gen top pT (GeV)",
        ylabel=r"Reconstruction Efficiency",
        title=f"Reconstruction Efficiency vs. All category Gen top pT",
    )
    # boosted
    ax_b[0].set(
        xlabel=r"Reco Boosted top pT (GeV)",
        ylabel=r"Reconstruction Purity",
        title=f"Reconstruction Purity vs. Reco Boosted top pT",
    )
    ax_b[1].set(
        xlabel=r"Gen Boosted top pT (GeV)",
        ylabel=r"Reconstruction Efficiency",
        title=f"Reconstruction Efficiency vs. Gen Boosted top pT",
    )
    # resolved
    ax_r[0].set(
        xlabel=r"Reco Resolved top pT (GeV)",
        ylabel=r"Reconstruction Purity",
        title=f"Reconstruction Purity vs. Reco Resolved top pT",
    )
    ax_r[1].set(
        xlabel=r"Gen Resolved top pT (GeV)",
        ylabel=r"Reconstruction Efficiency",
        title=f"Reconstruction Efficiency vs. Gen Resolved top pT",
    )
    # semi-resolved qq
    ax_srqq[0].set(
        xlabel=r"Reco Semi-Resolved top pT (GeV)",
        ylabel=r"Reconstruction Purity",
        title=f"Reconstruction Purity vs. Reco Semi-Resolved top pT",
    )
    ax_srqq[1].set(
        xlabel=r"Gen Semi-Resolved top pT (GeV)",
        ylabel=r"Reconstruction Efficiency",
        title=f"Reconstruction Efficiency vs. Gen Semi-Resolved top pT",
    )
    # semi-resolved bq
    ax_srbq[0].set(
        xlabel=r"Reco Semi-Resolved top pT (GeV)",
        ylabel=r"Reconstruction Purity",
        title=f"Reconstruction Purity vs. Reco Semi-Resolved top pT",
    )
    ax_srbq[1].set(
        xlabel=r"Gen Semi-Resolved top pT (GeV)",
        ylabel=r"Reconstruction Efficiency",
        title=f"Reconstruction Efficiency vs. Gen Semi-Resolved top pT",
    )

    ## plot purities and efficiencies ##
    for i, (tag, paths) in enumerate(plot_dict.items()):
        tag = rf'{tag}'.replace('chi^2', r'$\chi^2$')
        pred_path, target_path = tuple(paths)
        print("Processing", tag)
        if 'chi2' in tag.lower(): chi2 = True
        else: chi2 = False
        results = calc_pur_eff(target_path, pred_path, bins_dict, chi2=chi2)

        # merged
        if 'ALL' in bins_dict:
            hep.histplot(results["pur_m"], yerr=results["purerr_m"], ax=ax_m[0], label=tag, histtype="step", linewidth=2.5, color=colors[i])
            hep.histplot(results["eff_m"], yerr=results["efferr_m"], ax=ax_m[1], label=tag, histtype="step", linewidth=2.5, color=colors[i])
        # boosted
        if 'FB' in bins_dict and results["pur_b"] is not None:
            hep.histplot(results["pur_b"], yerr=results["purerr_b"], ax=ax_b[0], label=tag, histtype="step", linewidth=2.5, color=colors[i])
            hep.histplot(results["eff_b"], yerr=results["efferr_b"], ax=ax_b[1], label=tag, histtype="step", linewidth=2.5, color=colors[i])
        # resolved
        if 'FR' in bins_dict and results["pur_r"] is not None:
            hep.histplot(results["pur_r"], yerr=results["purerr_r"], ax=ax_r[0], label=tag, histtype="step", linewidth=2.5, color=colors[i])
            hep.histplot(results["eff_r"], yerr=results["efferr_r"], ax=ax_r[1], label=tag, histtype="step", linewidth=2.5, color=colors[i])
        # semi-resolved qq
        if 'SRQQ' in bins_dict and results["pur_srqq"] is not None:
            hep.histplot(results["pur_srqq"], yerr=results["purerr_srqq"], ax=ax_srqq[0], label=tag, histtype="step", linewidth=2.5, color=colors[i])
            hep.histplot(results["eff_srqq"], yerr=results["efferr_srqq"], ax=ax_srqq[1], label=tag, histtype="step", linewidth=2.5, color=colors[i])
        # semi-resolved bq
        if 'SRBQ' in bins_dict and results["pur_srbq"] is not None:
            hep.histplot(results["pur_srbq"], yerr=results["purerr_srbq"], ax=ax_srbq[0], label=tag, histtype="step", linewidth=2.5, color=colors[i])
            hep.histplot(results["eff_srbq"], yerr=results["efferr_srbq"], ax=ax_srbq[1], label=tag, histtype="step", linewidth=2.5, color=colors[i])

    ## adjust limits and legends + save plots ##
    # merged
    if 'ALL' in bins_dict: 
        ax_m[0].legend()
        ax_m[1].legend()
        ax_m[0].set_ylim([-0.1, 1.1])
        ax_m[1].set_ylim([-0.1, 1.1])
        if save_path is not None: fig_m.savefig(os.path.join(save_path, proj_name+'_merged.pdf'))
    # boosted
    if 'FB' in bins_dict:
        ax_b[0].legend()
        ax_b[1].legend()
        ax_b[0].set_ylim([-0.1, 1.1])
        ax_b[1].set_ylim([-0.1, 1.1])
        if save_path is not None: fig_b.savefig(os.path.join(save_path, proj_name+'_boosted.pdf'))
    # resolved
    if 'FR' in bins_dict:
        ax_r[0].legend()
        ax_r[1].legend()
        ax_r[0].set_ylim([-0.1, 1.1])
        ax_r[1].set_ylim([-0.1, 1.1])
        if save_path is not None: fig_r.savefig(os.path.join(save_path, proj_name+'_resolved.pdf'))
    # semi-resolved qq
    if 'SRQQ' in bins_dict:
        ax_srqq[0].legend()
        ax_srqq[1].legend()
        ax_srqq[0].set_ylim([-0.1, 1.1])
        ax_srqq[1].set_ylim([-0.1, 1.1])
        if save_path is not None: fig_srqq.savefig(os.path.join(save_path, proj_name+'_semiresolved_qq.pdf'))
    # semi-resolved bq
    if 'SRBQ' in bins_dict:
        ax_srbq[0].legend()
        ax_srbq[1].legend()
        ax_srbq[0].set_ylim([-0.1, 1.1])
        ax_srbq[1].set_ylim([-0.1, 1.1])
        if save_path is not None: fig_srbq.savefig(os.path.join(save_path, proj_name+'_semiresolved_bq.pdf'))

    return
