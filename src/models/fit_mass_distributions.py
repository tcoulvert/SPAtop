import argparse
import copy
import os
import sys

import h5py
import numba as nb
import numpy as np
import matplotlib.pyplot as plt
import mplhep as hep
from scipy.optimize import curve_fit

import awkward as ak
import vector as vec

vec.register_awkward()
hep.style.use(hep.style.ROOT)

N_TOPS = 2
# TOP_MASS = 172.52  # GeV
# TOP_SIGMA = 20.
# W_MASS = 80.37  # GeV
# W_SIGMA = 14.

AK8_SIZE = 0.8
AK5_SIZE = 0.5

parser = argparse.ArgumentParser()
parser.add_argument(
    "in_file", metavar="in-file", type=str, help="Filepath to h5 file to perform the analysis emulation over"
)
parser.add_argument(
    "--fit-func", default="gauss", type=str, help="Function to perform mass fits with, options are 'gauss' or 'lorentz'"
)
parser.add_argument(
    "--dump-plots", default="", type=str, help="Directory path to save mass distributions for SR and FR tops"
)
parser.add_argument(
    "--dry-run", action="store_true", help="Flag to setup script but not actually run anything"
)
args = parser.parse_args()
IN_FILEPATH = args.in_file
FIT_FUNC = args.fit_func
DRY_RUN = args.dry_run
PLOT_DIRPATH = args.dump_plots
PLOTMASS = (PLOT_DIRPATH != "")

################################################
# 1) Load arrays
################################################
with h5py.File(IN_FILEPATH, "r") as f:
    mask = f['INPUTS/Jets/MASK'][:]
    pt   = f['INPUTS/Jets/pt'][:]
    eta  = f['INPUTS/Jets/eta'][:]
    phi  = f['INPUTS/Jets/phi'][:]
    mass = f['INPUTS/Jets/mass'][:]
    btag = f['INPUTS/Jets/btag'][:]
    
    fj_mask = f['INPUTS/BoostedJets/MASK'][:]
    fj_pt   = f['INPUTS/BoostedJets/fj_pt'][:]
    fj_eta  = f['INPUTS/BoostedJets/fj_eta'][:]
    fj_phi  = f['INPUTS/BoostedJets/fj_phi'][:]
    fj_mass = f['INPUTS/BoostedJets/fj_mass'][:]
    fj_Ttag = f['INPUTS/BoostedJets/fj_Ttag'][:]
    fj_Wtag = f['INPUTS/BoostedJets/fj_Wtag'][:]

    # FR
    tgt_FR_dict = {
        'FRt1/b': f['TARGETS/FRt1/b'][:],
        'FRt1/q1': f['TARGETS/FRt1/q1'][:],
        'FRt1/q2': f['TARGETS/FRt1/q2'][:],
        'FRt1/mask': f["TARGETS/FRt1/MASK"][:],

        'FRt2/b': f['TARGETS/FRt2/b'][:],
        'FRt2/q1': f['TARGETS/FRt2/q1'][:],
        'FRt2/q2': f['TARGETS/FRt2/q2'][:],
        'FRt2/mask': f["TARGETS/FRt2/MASK"][:],
    }

    # SRqq
    tgt_SRqq_dict = {
        'SRqqt1/b': f['TARGETS/SRqqt1/b'][:],
        'SRqqt1/qq': f['TARGETS/SRqqt1/qq'][:],
        'SRqqt1/mask': f["TARGETS/SRqqt1/MASK"][:],

        'SRqqt2/b': f['TARGETS/SRqqt2/b'][:],
        'SRqqt2/qq': f['TARGETS/SRqqt2/qq'][:],
        'SRqqt2/mask': f["TARGETS/SRqqt2/MASK"][:],
    }
if DRY_RUN:
    print(f"DRY RUN: Confirmed input h5 file can be loaded with required columns.")
    sys.exit(0)

################################################
# 2) Build jagged [events][jets] array
_jets_ = ak.from_regular(ak.zip({
    "pt": pt,
    "eta": eta,
    "phi": phi,
    "mass": mass,
    "btag": btag
}, with_name="Momentum4D"))
_jets_["index"] = ak.local_index(_jets_, axis=1)
evt_order = np.arange(ak.num(_jets_, axis=0))

_fjets_ = ak.from_regular(ak.zip({
    "pt": fj_pt,
    "eta": fj_eta,
    "phi": fj_phi,
    "mass": fj_mass,
    "Ttag": fj_Ttag,
    "Wtag": fj_Wtag
}, with_name="Momentum4D"))
_fjets_["index"] = ak.local_index(_fjets_, axis=1)

################################################
## Mass Fits ##
################################################

################################################
# Semi-Resolved
SR_ts = []
for i in range(N_TOPS):
    SR_ti = ak.zip({
        'b': _jets_[_jets_["index"] == tgt_SRqq_dict[f"SRqqt{i+1}/b"]][tgt_SRqq_dict[f"SRqqt{i+1}/mask"]],
        'w': _fjets_[_fjets_["index"] == tgt_SRqq_dict[f"SRqqt{i+1}/qq"]][tgt_SRqq_dict[f"SRqqt{i+1}/mask"]]
    })
    SR_ti = ak.with_field(SR_ti, SR_ti.w.mass, "Wmass")
    SR_ti = ak.with_field(SR_ti, (SR_ti.b + SR_ti.w).mass, "mass")
    SR_ts.append(SR_ti)
SR_ts = ak.concatenate(SR_ts)

################################################
# Fully-Resolved
FR_ts = []
for i in range(N_TOPS):
    FR_ti = ak.zip({
        'b': _jets_[_jets_["index"] == tgt_FR_dict[f"FRt{i+1}/b"]][tgt_FR_dict[f"FRt{i+1}/mask"]],
        'q1': _jets_[_jets_["index"] == tgt_FR_dict[f"FRt{i+1}/q1"]][tgt_FR_dict[f"FRt{i+1}/mask"]],
        'q2': _jets_[_jets_["index"] == tgt_FR_dict[f"FRt{i+1}/q2"]][tgt_FR_dict[f"FRt{i+1}/mask"]]
    })
    FR_ti = ak.with_field(FR_ti, (FR_ti.q1 + FR_ti.q2).mass, "Wmass")
    FR_ti = ak.with_field(FR_ti, (FR_ti.b + FR_ti.q1 + FR_ti.q2).mass, "mass")
    FR_ts.append(FR_ti)
FR_ts = ak.concatenate(FR_ts)


################################################
## Outputs ##
################################################

################################################
# Plots mass distributions + fits
def gauss(x, *p):
    A, mu, sigma = p
    return A * np.exp(-(x-mu)**2 / (2.*sigma**2))
def lorentz(x, *p):
    A, x0, gamma = p
    return A * gamma**2 / ((x - x0)**2 + gamma**2)
    
def mass_figure(hist, fit: tuple[np.ndarray, np.ndarray], xlabel: str, fitlabel: str, range_: tuple[float, float], bins_: int, title: str, savepath: str):
    plt.figure(figsize=(12, 10))
    plt.hist(hist, range=range_, bins=bins_, label=f"Gen-matched {'FR' if 'FR' in xlabel else 'SR'}", stacked=True)
    plt.plot(fit[0], fit[1], label=f"Gaussian fit - "+fitlabel, linewidth=2.0)
    plt.xlabel(xlabel)
    plt.ylabel("N. evts")
    plt.title(title)
    plt.grid(True)
    plt.legend(loc='upper right')
    os.makedirs(PLOT_DIRPATH, exist_ok=True)
    plt.savefig(os.path.join(PLOT_DIRPATH, savepath))
def plot_mass(mass, p0, xlabel: str, title: str, savepath: str, range_: tuple[float, float]=(0, 200), bins_: int=50):
    hist, bin_edges = np.histogram(mass, range=range_, bins=bins_)
    p0 = [np.max(hist)]+p0  # Handles differences in scale (A) due to bin widths
    bin_centres = (bin_edges[:-1] + bin_edges[1:])/2
    coeff, var_matrix = curve_fit(globals()[FIT_FUNC], bin_centres, hist, p0=p0)
    fitlabel = r'$\mu = $'+f"{coeff[1]:.1f}"+(
        r' $\sigma = $'+f"{coeff[2]:.1f}"
        if FIT_FUNC == 'gauss' else
        r' $\gamma = $'+f"{coeff[2]:.1f}"
    )
    print(xlabel+' - '+fitlabel)
    if PLOTMASS:
        xvals = np.linspace(bin_edges[0], bin_edges[-1], num=1_000)
        fit = gauss(xvals, *coeff)
        mass_figure(
            mass, (xvals, fit), xlabel, fitlabel, range_, bins_, title, savepath
        )

################################################
# Perform fits and optionally plot mass distributions
w_mass_range = (40, 120)
w_bins = round((w_mass_range[-1] - w_mass_range[0]) / 2.)
t_mass_range = (50, 350)
t_bins = round((t_mass_range[-1] - t_mass_range[0]) / 2.)
plot_mass(ak.to_numpy(SR_ts['Wmass']).flatten(), [80, 15], r'$M_{W_{SR}}$', 'SR W mass + Gaussian fit', 'sr_w_mass_gaussianFit.png', range_=w_mass_range, bins_=w_bins)
plot_mass(ak.to_numpy(SR_ts['mass']).flatten(), [170, 20], r'$M_{t_{SR}}$', 'SR top mass + Gaussian fit', 'sr_top_mass_gaussianFit.png', range_=t_mass_range, bins_=t_bins)
plot_mass(ak.to_numpy(FR_ts['Wmass']).flatten(), [80, 15], r'$M_{W_{FR}}$', 'FR W mass + Gaussian fit', 'fr_w_mass_gaussianFit.png', range_=w_mass_range, bins_=w_bins)
plot_mass(ak.to_numpy(FR_ts['mass']).flatten(), [170, 20], r'$M_{t_{FR}}$', 'FR top mass + Gaussian fit', 'fr_top_mass_gaussianFit.png', range_=t_mass_range, bins_=t_bins)