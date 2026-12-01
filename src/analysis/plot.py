import os

import h5py as h5
import mplhep as hep
import matplotlib.pyplot as plt
import numpy as np

from src.analysis.merged import parse_merged_w_target
from src.analysis.utils import calc_pur, calc_eff

# plt.rcParams.update({'font.size': 20})
# hep.style.use(hep.style.ROOT)
# colors = ['#3f90da', '#ffa90e', '#bd1f01', '#94a4a2', '#832db6', '#92dadd', '#e76300', '#717581', '#b9ac70']

def calc_pur_eff(target_path, pred_path, bins_dict, mode: str='pur_eff', chi2: bool=False):
    # open files
    pred_h5 = h5.File(pred_path, "a")
    target_h5 = h5.File(target_path)
    small_jet_radius = 0.5 if 'collide2v' not in pred_path.lower() and 'cmsttjet' not in pred_path.lower() else 0.4
    print(f"Using AK{int(10*small_jet_radius)} jets")

    ## generate look up tables ##
    # boosted
    LUT_boosted = parse_merged_w_target(target_h5, pred_h5, reco_regex='FB', chi2=chi2, small_jet_radius=small_jet_radius)

    # semi-resolved
    # qq
    LUT_semiresolved_qq = parse_merged_w_target(target_h5, pred_h5, reco_regex='SRqq', chi2=chi2, small_jet_radius=small_jet_radius)
    # bq
    LUT_semiresolved_bq = parse_merged_w_target(target_h5, pred_h5, reco_regex='SRbq', chi2=chi2, small_jet_radius=small_jet_radius)

    # resolved
    LUT_resolved = parse_merged_w_target(target_h5, pred_h5, reco_regex='FR', chi2=chi2, small_jet_radius=small_jet_radius)

    # merged
    LUT_merged = parse_merged_w_target(target_h5, pred_h5, chi2=chi2, small_jet_radius=small_jet_radius)


    ## calculate efficiencies and purities for b+r, b, and r (and srqq, srbq if available) ##
    results = {}
    if 'pur' in mode.lower():
        results["pur_m"], results["purerr_m"] = calc_pur(LUT_merged, bins_dict['all'], type_='Merged')
        results["pur_b"], results["purerr_b"] = calc_pur(LUT_boosted, bins_dict['FB'], type_='FB')
        results["pur_r"], results["purerr_r"] = calc_pur(LUT_resolved, bins_dict['FR'], type_='FR')
        results["pur_srqq"], results["purerr_srqq"] = calc_pur(LUT_semiresolved_qq, bins_dict['SRqq'], type_='SRqq')
        results["pur_srbq"], results["purerr_srbq"] = calc_pur(LUT_semiresolved_bq, bins_dict['SRbq'], type_='SRbq')
    if 'eff' in mode.lower():
        results["eff_m"], results["efferr_m"] = calc_eff(LUT_merged, bins_dict['all'], type_='Merged')
        results["eff_b"], results["efferr_b"] = calc_eff(LUT_boosted, bins_dict['FB'], type_='FB')
        results["eff_r"], results["efferr_r"] = calc_eff(LUT_resolved, bins_dict['FR'], type_='FR')
        results["eff_srqq"], results["efferr_srqq"] = calc_eff(LUT_semiresolved_qq, bins_dict['SRqq'], type_='SRqq')
        results["eff_srbq"], results["efferr_srbq"] = calc_eff(LUT_semiresolved_bq, bins_dict['SRbq'], type_='SRbq')

    pred_h5.close(); target_h5.close()

    return results


# I started to use "efficiency" for describing how many gen tops were reconstructed
# and "purity" for desrcribing how many reco tops are actually gen tops
def plot_pur_eff_w_dict(
    plot_dict, save_path=None, proj_name=None, 
    bins_dict={
        'FR': np.arange(0, 300, 10),
        'SRqq': np.arange(100, 400, 10),
        'SRbq': np.arange(100, 400, 10),
        'FB': np.arange(200, 1000, 50),
        'all': np.arange(0, 1000, 50),
    }, 
    plot_emu_boost: bool=False, plot_emu_semi: bool=False
):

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
    fig_m, ax_m = plt.subplots(1, 2, figsize=(15, 5))
    fig_b, ax_b = plt.subplots(1, 2, figsize=(15, 5))
    fig_r, ax_r = plt.subplots(1, 2, figsize=(15, 5))
    fig_srqq, ax_srqq = plt.subplots(1, 2, figsize=(15, 5))
    fig_srbq, ax_srbq = plt.subplots(1, 2, figsize=(15, 5))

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
        pred_path, target_path = tuple(paths)
        print("Processing", tag)
        if 'chi2' in tag.lower(): chi2 = True
        else: chi2 = False
        results = calc_pur_eff(target_path, pred_path, bins_dict, chi2=chi2)

        midpoint = lambda centers: centers[0] + (centers[-1] - centers[0]) / 2
        width = lambda centers, xerr: (midpoint(centers) - centers[0]) + xerr[0]

        # merged
        # if i == 0:
        #     ax_m[0].errorbar(x=bin_centers_dict['all'], y=results["pur_m"], xerr=xerr_dict['all'], yerr=results["purerr_m"], fmt="o", capsize=5, label=tag)
        #     ax_m[1].errorbar(x=bin_centers_dict['all'], y=results["eff_m"], xerr=xerr_dict['all'], yerr=results["efferr_m"], fmt="o", capsize=5, label=tag)
        # if i == 1:
        #     ax_m[0].errorbar(x=bin_centers_dict['all'], y=results["pur_m"], xerr=xerr_dict['all'], yerr=results["purerr_m"], fmt="o", capsize=5, label=tag, color='#92dadd')
        #     ax_m[1].errorbar(x=bin_centers_dict['all'], y=results["eff_m"], xerr=xerr_dict['all'], yerr=results["efferr_m"], fmt="o", capsize=5, label=tag, color='#92dadd')
        # ax_m[0].step(x=bin_centers_dict['all'], y=results["pur_m"], label=tag, linewidth=2.0, where='mid')
        # ax_m[1].step(x=bin_centers_dict['all'], y=results["eff_m"], label=tag, linewidth=2.0, where='mid')
        # ax_m[0].errorbar(x=bin_centers_dict['all'], y=results["pur_m"], yerr=results["purerr_m"], fmt="none", capsize=0, linewidth=2.0)
        # ax_m[1].errorbar(x=bin_centers_dict['all'], y=results["eff_m"], yerr=results["efferr_m"], fmt="none", capsize=0, linewidth=2.0)
        ax_m[0].errorbar(x=bin_centers_dict['all'], y=results["pur_m"], xerr=xerr_dict['all'], yerr=results["purerr_m"], fmt="o", capsize=5, label=tag)
        ax_m[1].errorbar(x=bin_centers_dict['all'], y=results["eff_m"], xerr=xerr_dict['all'], yerr=results["efferr_m"], fmt="o", capsize=5, label=tag)
        # boosted
        if results["pur_b"] is not None:
            ax_b[0].errorbar(x=bin_centers_dict['FB'], y=results["pur_b"], xerr=xerr_dict['FB'], yerr=results["purerr_b"], fmt="o", capsize=5, label=tag)
            ax_b[1].errorbar(x=bin_centers_dict['FB'], y=results["eff_b"], xerr=xerr_dict['FB'], yerr=results["efferr_b"], fmt="o", capsize=5, label=tag)
            if plot_emu_boost:
                ax_b[0].errorbar(x=midpoint(bin_centers_dict['FB']), y=0.49, xerr=width(bin_centers_dict['FB'], xerr_dict['FB']), yerr=0.0047, fmt="o", capsize=5, label="PNet TvsQCD Emulation", color="magenta")
                ax_b[1].errorbar(x=midpoint(bin_centers_dict['FB']), y=0.42, xerr=width(bin_centers_dict['FB'], xerr_dict['FB']), yerr=0.0040, fmt="o", capsize=5, label="PNet TvsQCD Emulation", color="magenta")
                plot_emu_boost = False
        # resolved
        if results["pur_r"] is not None:
            ax_r[0].errorbar(x=bin_centers_dict['FR'], y=results["pur_r"], xerr=xerr_dict['FR'], yerr=results["purerr_r"], fmt="o", capsize=5, label=tag)
            ax_r[1].errorbar(x=bin_centers_dict['FR'], y=results["eff_r"], xerr=xerr_dict['FR'], yerr=results["efferr_r"], fmt="o", capsize=5, label=tag)
        # semi-resolved qq
        if results["pur_srqq"] is not None:
            ax_srqq[0].errorbar(x=bin_centers_dict['SRqq'], y=results["pur_srqq"], xerr=xerr_dict['SRqq'], yerr=results["purerr_srqq"], fmt="o", capsize=5, label=tag)
            ax_srqq[1].errorbar(x=bin_centers_dict['SRqq'], y=results["eff_srqq"], xerr=xerr_dict['SRqq'], yerr=results["efferr_srqq"], fmt="o", capsize=5, label=tag)
            if plot_emu_semi:
                ax_srqq[0].errorbar(x=midpoint(bin_centers_dict['SRqq']), y=0.89, xerr=width(bin_centers_dict['SRqq'], xerr_dict['SRqq']), yerr=0.0048, fmt="o", capsize=5, label="PNet WvsQCD Emulation", color="magenta")
                ax_srqq[1].errorbar(x=midpoint(bin_centers_dict['SRqq']), y=0.29, xerr=width(bin_centers_dict['SRqq'], xerr_dict['SRqq']), yerr=0.0013, fmt="o", capsize=5, label="PNet WvsQCD Emulation", color="magenta")
                plot_emu_semi = False
        # semi-resolved bq
        if results["pur_srbq"] is not None:
            ax_srbq[0].errorbar(x=bin_centers_dict['SRbq'], y=results["pur_srbq"], xerr=xerr_dict['SRbq'], yerr=results["purerr_srbq"], fmt="o", capsize=5, label=tag)
            ax_srbq[1].errorbar(x=bin_centers_dict['SRbq'], y=results["eff_srbq"], xerr=xerr_dict['SRbq'], yerr=results["efferr_srbq"], fmt="o", capsize=5, label=tag)


    ## adjust limits and legends ##
    # merged
    ax_m[0].legend()
    ax_m[1].legend()
    ax_m[0].set_ylim([-0.1, 1.1])
    ax_m[1].set_ylim([-0.1, 1.1])
    # boosted
    ax_b[0].legend()
    ax_b[1].legend()
    ax_b[0].set_ylim([-0.1, 1.1])
    ax_b[1].set_ylim([-0.1, 1.1])
    # resolved
    ax_r[0].legend()
    ax_r[1].legend()
    ax_r[0].set_ylim([-0.1, 1.1])
    ax_r[1].set_ylim([-0.1, 1.1])
    # semi-resolved qq
    ax_srqq[0].legend()
    ax_srqq[1].legend()
    ax_srqq[0].set_ylim([-0.1, 1.1])
    ax_srqq[1].set_ylim([-0.1, 1.1])
    # semi-resolved bq
    ax_srbq[0].legend()
    ax_srbq[1].legend()
    ax_srbq[0].set_ylim([-0.1, 1.1])
    ax_srbq[1].set_ylim([-0.1, 1.1])

    plt.show()

    if save_path is not None:
        # merged
        fig_m.savefig(os.path.join(save_path, proj_name+'_merged.pdf'))
        # boosted
        fig_b.savefig(os.path.join(save_path, proj_name+'_boosted.pdf'))
        # resolved
        fig_r.savefig(os.path.join(save_path, proj_name+'_resolved.pdf'))
        # semi-resolved qq
        fig_srqq.savefig(os.path.join(save_path, proj_name+'_semiresolved_qq.pdf'))
        # semi-resolved bq
        fig_srbq.savefig(os.path.join(save_path, proj_name+'_semiresolved_bq.pdf'))

    return
