import argparse
import copy
import os
import sys

import h5py
import numba as nb
import numpy as np
import matplotlib.pyplot as plt
import mplhep as hep
from sklearn.metrics import roc_curve, auc

import awkward as ak
import vector as vec

vec.register_awkward()
hep.style.use(hep.style.ROOT)

N_TOPS = 2
TOP_MASS = 172.52  # GeV
TOP_SIGMA = 20.
W_MASS = 80.37  # GeV
W_SIGMA = 12.

AK8_SIZE = 0.8
AK5_SIZE = 0.5

FILL_VALUE = 1e5

parser = argparse.ArgumentParser()
parser.add_argument(
    "in_file", metavar="in-file", type=str, help="Filepath to h5 file to perform the analysis emulation over"
)
parser.add_argument(
    "--out-file", default="", type=str, help="Filepath to h5 file to output the analysis emulation selections"
)
parser.add_argument(
    "--chi2-fr-cut", default=FILL_VALUE, type=float, help="Maximum value for FR χ² to be accepted, defaults to no cut"
)
parser.add_argument(
    "--chi2-sr-cut", default=FILL_VALUE, type=float, help="Maximum value for SR χ² to be accepted, defaults to no cut"
)
parser.add_argument(
    "--dump-chi2", default="", type=str, help="Directory path to save χ² distributions for SR and FR tops"
)
parser.add_argument(
    "--dry-run", action="store_true", help="Flag to setup script but not actually run anything"
)
args = parser.parse_args()
IN_FILEPATH = args.in_file
OUT_FILEPATH = args.out_file
MAKEOUT = (OUT_FILEPATH != "")
CHI2_FR_CUT = args.chi2_fr_cut
CHI2_SR_CUT = args.chi2_sr_cut
DRY_RUN = args.dry_run
PLOT_DIRPATH = args.dump_chi2
PLOTCHI2 = (PLOT_DIRPATH != "")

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

    # FB
    tgt_FB_dict = {
        'FBt1/bqq': f['TARGETS/FBt1/bqq'][:],
        'FBt1/mask': f["TARGETS/FBt1/MASK"][:],

        'FBt2/bqq': f['TARGETS/FBt2/bqq'][:],
        'FBt2/mask': f["TARGETS/FBt2/MASK"][:],
    }
if DRY_RUN:
    if not os.path.exists(OUT_FILEPATH):
        file = h5py.File(OUT_FILEPATH, 'a')
        file.close()
        os.remove(OUT_FILEPATH)
    print(f"DRY RUN: Confirmed input h5 file can be loaded with required columns and output h5 file location is accessible.")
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
## Selection ##
################################################
dataset = {}
n_selected_tops = ak.zeros_like(evt_order)

################################################
# Fill Boosted events
fjets = ak.mask(_fjets_, fj_mask)
bqq_fjets = ak.drop_none(ak.mask(fjets, fjets['Ttag']), axis=1)
selected_bqq = ak.pad_none(bqq_fjets[ak.argsort(bqq_fjets.pt, axis=1, ascending=False)], N_TOPS, axis=1, clip=True)

n_selected_tops = n_selected_tops + ak.sum(~ak.is_none(selected_bqq, axis=1), axis=1)
print(f"n_selected after Boosted = {np.unique(n_selected_tops, return_counts=True)}")
for i in range(N_TOPS):
    dataset[f'TARGETS/FBt{i+1}/detection_probability'] = (ak.sum(~ak.is_none(selected_bqq, axis=1), axis=1) > i)
    dataset[f'TARGETS/FBt{i+1}/bqq'] = ak.fill_none(selected_bqq["index"][:, i], -1)
    dataset[f'TARGETS/FBt{i+1}/assignment_probability'] = dataset[f'TARGETS/FBt{i+1}/detection_probability']

postFB_fj_mask = copy.deepcopy(fj_mask); postFB_j_mask = copy.deepcopy(mask)
for i in range(N_TOPS):
    postFB_fj_mask = np.logical_and(
        postFB_fj_mask, 
        np.logical_and(
            _fjets_["index"] != dataset[f'TARGETS/FBt{i+1}/bqq'],
            _fjets_.deltaR(
                ak.fill_none(
                    ak.firsts(_fjets_[_fjets_["index"] == dataset[f'TARGETS/FBt{i+1}/bqq']], axis=1),
                    ak.zip({'pt': -999, 'eta': -999, 'phi': -999, 'mass': -999}, with_name="Momentum4D")
                )
            ) > AK8_SIZE
        )
    )
    postFB_j_mask = np.logical_and(
        postFB_j_mask, 
        _jets_.deltaR(
            ak.fill_none(
                ak.firsts(_fjets_[_fjets_["index"] == dataset[f'TARGETS/FBt{i+1}/bqq']], axis=1),
                ak.zip({'pt': -999, 'eta': -999, 'phi': -999, 'mass': -999}, with_name="Momentum4D")
            )
        ) > AK8_SIZE
    )

################################################
# Fill Semi-Resolved (qq) events
fjets = ak.mask(_fjets_, postFB_fj_mask)
jets = ak.mask(_jets_, postFB_j_mask)
qq_fjets = ak.drop_none(ak.mask(fjets, fjets['Wtag']), axis=1)
b_jets = ak.drop_none(ak.mask(jets, jets['btag']), axis=1)

t = ak.cartesian({'w': qq_fjets, 'b': b_jets}, axis=1)
t = ak.with_field(t, (t.w + t.b).mass, "mass")
t = ak.with_field(t, t.w.deltaR(t.b), "deltaR")
t = ak.with_field(t, ((t.mass - TOP_MASS) / TOP_SIGMA)**2, "chi2")

t_mask = (t["deltaR"] > AK8_SIZE)

selected_qq, selected_b, selected_chi2 = [], [], []
for i in range(N_TOPS):
    chi2_SRqq = ak.where(t_mask, t["chi2"], FILL_VALUE)
    best_idx = ak.argmin(chi2_SRqq, axis=1)
    best_chi2 = ak.firsts(chi2_SRqq[ak.local_index(chi2_SRqq) == best_idx], axis=1)
    best_t = ak.firsts(t[ak.local_index(t) == best_idx], axis=1)

    good_chi2 = ((N_TOPS - n_selected_tops) > i) & (best_chi2 != FILL_VALUE) & (best_chi2 < CHI2_SR_CUT)
    selected_qq.append(ak.mask(best_t.w, good_chi2)); selected_b.append(ak.mask(best_t.b, good_chi2))
    selected_chi2.append(ak.mask(best_chi2, good_chi2))

    t_mask = t_mask & (
        ((t.w["index"] != best_t.w["index"]) & (t.b["index"] != best_t.b["index"]))
        | ~good_chi2
    )
    t_mask = ak.fill_none(t_mask, [], axis=0)

selected_qq = ak.concatenate([selection[:, np.newaxis] for selection in selected_qq], axis=1)
selected_b = ak.concatenate([selection[:, np.newaxis] for selection in selected_b], axis=1)
sr_selected_chi2 = ak.concatenate([selection[:, np.newaxis] for selection in selected_chi2], axis=1)

n_selected_tops = n_selected_tops + ak.sum(~ak.is_none(selected_qq, axis=1), axis=1)
print(f"n_selected after Semi-Resolved = {np.unique(n_selected_tops, return_counts=True)}")
for i in range(N_TOPS):
    dataset[f'TARGETS/SRqqt{i+1}/detection_probability'] = (ak.sum(~ak.is_none(selected_qq, axis=1), axis=1) > i)
    dataset[f'TARGETS/SRqqt{i+1}/b'] = ak.fill_none(selected_b["index"][:, i], -1)
    dataset[f'TARGETS/SRqqt{i+1}/qq'] = ak.fill_none(selected_qq["index"][:, i], -1)
    dataset[f'TARGETS/SRqqt{i+1}/assignment_probability'] = dataset[f'TARGETS/SRqqt{i+1}/detection_probability']

postSR_fj_mask = copy.deepcopy(postFB_fj_mask); postSR_j_mask = copy.deepcopy(postFB_j_mask)
for i in range(N_TOPS):
    postSR_fj_mask = np.logical_and(
        postSR_fj_mask, 
        np.logical_and(
            _fjets_["index"] != dataset[f'TARGETS/SRqqt{i+1}/qq'],
            _fjets_.deltaR(
                ak.fill_none(
                    ak.firsts(_fjets_[_fjets_["index"] == dataset[f'TARGETS/SRqqt{i+1}/qq']], axis=1),
                    ak.zip({'pt': -999, 'eta': -999, 'phi': -999, 'mass': -999}, with_name="Momentum4D")
                )
            ) > AK8_SIZE
        )
    )
    postSR_j_mask = np.logical_and(
        postSR_j_mask, 
        np.logical_and(
            _jets_["index"] != dataset[f'TARGETS/SRqqt{i+1}/b'],
            np.logical_and(
                _jets_.deltaR(
                    ak.fill_none(
                        ak.firsts(_fjets_[_fjets_["index"] == dataset[f'TARGETS/SRqqt{i+1}/qq']], axis=1),
                        ak.zip({'pt': -999, 'eta': -999, 'phi': -999, 'mass': -999}, with_name="Momentum4D")
                    )
                ) > AK8_SIZE,
                _jets_.deltaR(
                    ak.fill_none(
                        ak.firsts(_jets_[_jets_["index"] == dataset[f'TARGETS/SRqqt{i+1}/b']], axis=1),
                        ak.zip({'pt': -999, 'eta': -999, 'phi': -999, 'mass': -999}, with_name="Momentum4D")
                    )
                ) > AK5_SIZE
            )
        )
    )

################################################
# Fill Fully-Resolved events
jets = ak.mask(_jets_, postSR_j_mask)
bjets = ak.drop_none(ak.mask(jets, jets['btag']), axis=1)
ljets = ak.drop_none(ak.mask(jets, ~jets['btag']), axis=1)

w = ak.combinations(ljets, 2, axis=1, fields=["j1", "j2"])
w = ak.with_field(w, (w.j1 + w.j2).mass, "mass")

t = ak.cartesian({'w': w, 'b': bjets}, axis=1)
t = ak.with_field(t, (t.w.j1 + t.w.j2 + t.b).mass, "mass")
t = ak.with_field(t, t.w.j1.deltaR(t.w.j2) + t.w.j1.deltaR(t.b) + t.w.j2.deltaR(t.b), "sumdeltaR")
t = ak.with_field(t, ((t.w.mass - W_MASS) / W_SIGMA )**2 + ((t.mass - TOP_MASS) / TOP_SIGMA)**2, "chi2")

t_mask = (t['sumdeltaR'] > 3*AK5_SIZE)

selected_b, selected_q1, selected_q2, selected_chi2 = [], [], [], []
for i in range(N_TOPS):
    chi2_FR = ak.where(t_mask, t["chi2"], FILL_VALUE)
    best_idx = ak.argmin(chi2_FR, axis=1)
    best_chi2 = ak.firsts(chi2_FR[ak.local_index(chi2_FR) == best_idx], axis=1)
    best_t = ak.firsts(t[ak.local_index(t) == best_idx], axis=1)

    good_chi2 = ((N_TOPS - n_selected_tops) > i) & (best_chi2 != FILL_VALUE) & (best_chi2 < CHI2_FR_CUT)
    selected_b.append(ak.mask(best_t.b, good_chi2))
    selected_q1.append(ak.mask(best_t.w.j1, good_chi2)); selected_q2.append(ak.mask(best_t.w.j2, good_chi2))
    selected_chi2.append(ak.mask(best_chi2, good_chi2))

    t_mask = t_mask & (
        ((t.w.j1["index"] != best_t.w.j1["index"]) 
            & (t.w.j1["index"] != best_t.w.j2["index"]) 
            & (t.w.j2["index"] != best_t.w.j1["index"]) 
            & (t.w.j2["index"] != best_t.w.j2["index"]) 
            & (t.b["index"] != best_t.b["index"]))
        | ~good_chi2
    )
    t_mask = ak.fill_none(t_mask, [], axis=0)

selected_b = ak.concatenate([selection[:, np.newaxis] for selection in selected_b], axis=1)
selected_q1 = ak.concatenate([selection[:, np.newaxis] for selection in selected_q1], axis=1)
selected_q2 = ak.concatenate([selection[:, np.newaxis] for selection in selected_q2], axis=1)
fr_selected_chi2 = ak.concatenate([selection[:, np.newaxis] for selection in selected_chi2], axis=1)

n_selected_tops = n_selected_tops + ak.sum(~ak.is_none(selected_q1, axis=1), axis=1)
print(f"n_selected after Fully-Resolved = {np.unique(n_selected_tops, return_counts=True)}")
for i in range(N_TOPS):
    dataset[f'TARGETS/FRt{i+1}/detection_probability'] = (ak.sum(~ak.is_none(selected_b, axis=1), axis=1) > i)
    dataset[f'TARGETS/FRt{i+1}/b'] = ak.fill_none(selected_b["index"][:, i], -1)
    dataset[f'TARGETS/FRt{i+1}/q1'] = ak.fill_none(selected_q1["index"][:, i], -1)
    dataset[f'TARGETS/FRt{i+1}/q2'] = ak.fill_none(selected_q2["index"][:, i], -1)
    dataset[f'TARGETS/FRt{i+1}/assignment_probability'] = dataset[f'TARGETS/FRt{i+1}/detection_probability']

################################################
## Outputs ##
################################################

################################################
# Plots χ² distributions
def chi2_figure(hists: list, labels: list, range_: tuple[float, float], bins_: int, title: str, savepath: str):
    plt.figure(figsize=(12, 10))
    plt.hist(hists, range=range_, bins=bins_, label=labels, stacked=True)
    plt.xlabel(r'$\chi^2$')
    plt.ylabel("N. evts")
    plt.yscale('log')
    plt.title(title)
    plt.grid(True)
    plt.legend()
    os.makedirs(PLOT_DIRPATH, exist_ok=True)
    plt.savefig(os.path.join(PLOT_DIRPATH, savepath))
def plot_chi2(chi2, mode: str, cut: float=FILL_VALUE, range_: tuple[float, float]=(0, 200), bins_: int=50):
    if cut != FILL_VALUE: range_ = (range_[0], cut)
    all_chi2, all_corr, all_valid = [], [], []
    for i in range(N_TOPS):
        padded_chi2 = ak.fill_none(chi2[:, i], -1)
        padded_chi2 = ak.where(padded_chi2 < cut, padded_chi2, FILL_VALUE)
        correct_t = ak.any([correct_mask(dataset, i+1, topidx+1, mode=mode) for topidx in range(N_TOPS)], axis=0)
        valid_t = ak.any([valid_mask(dataset, topidx+1, mode=mode) for topidx in range(N_TOPS)], axis=0)
        chi2_figure(
            # [padded_chi2[(correct_t & valid_t)], padded_chi2[(correct_t & ~valid_t)], padded_chi2[~correct_t]], 
            # ["Valid & Correct", "Invalid & Correct", "Wrong"],
            [padded_chi2[(correct_t & valid_t)], padded_chi2[~correct_t]], 
            ["Correct", "Wrong"],
            range_, bins_,
            r'$\chi^2$'+f" Distributions for Top{i+1} {mode} Candidates", f"{mode}_chisq{('_lt'+str(cut).replace('.', 'p')) if cut != FILL_VALUE else ''}_top{i+1}.png"
        )
        all_chi2.append(padded_chi2); all_corr.append(correct_t), all_valid.append(valid_t)
    padded_chi2 = ak.flatten(ak.Array(all_chi2)); correct_t = ak.flatten(ak.Array(all_corr)); valid_t = ak.flatten(ak.Array(all_valid))
    chi2_figure(
        [padded_chi2[(correct_t & valid_t)], padded_chi2[~correct_t]], 
        ["Correct", "Wrong"],
        range_, bins_,
        r'$\chi^2$'+f" Distributions for All {mode} Top Candidates", 
        f"{mode}_chisq{('_lt'+str(cut).replace('.', 'p')) if cut != FILL_VALUE else ''}_alltops.png"
    )

################################################
# Computes if χ² method found correct tops
def correct_mask(dataset, pred_idx, top_idx, mode: str='all'):
    if mode == 'all':
        return (
            (dataset[f'TARGETS/FBt{pred_idx}/bqq'] == tgt_FB_dict[f'FBt{top_idx}/bqq'])
            | (
                (dataset[f'TARGETS/SRqqt{pred_idx}/b'] == tgt_SRqq_dict[f'SRqqt{top_idx}/b'])
                & (dataset[f'TARGETS/SRqqt{pred_idx}/qq'] == tgt_SRqq_dict[f'SRqqt{top_idx}/qq'])
            ) | (
                (dataset[f'TARGETS/FRt{pred_idx}/b'] == tgt_FR_dict[f'FRt{top_idx}/b'])
                & (dataset[f'TARGETS/FRt{pred_idx}/q1'] == tgt_FR_dict[f'FRt{top_idx}/q1'])
                & (dataset[f'TARGETS/FRt{pred_idx}/q2'] == tgt_FR_dict[f'FRt{top_idx}/q2'])
            )
        )
    elif mode == 'FB':
        return (dataset[f'TARGETS/FBt{pred_idx}/bqq'] == tgt_FB_dict[f'FBt{top_idx}/bqq'])
    elif mode == 'SR':
        return (
            (dataset[f'TARGETS/SRqqt{pred_idx}/b'] == tgt_SRqq_dict[f'SRqqt{top_idx}/b'])
            & (dataset[f'TARGETS/SRqqt{pred_idx}/qq'] == tgt_SRqq_dict[f'SRqqt{top_idx}/qq'])
        )
    elif mode == 'FR':
        return (
            (dataset[f'TARGETS/FRt{pred_idx}/b'] == tgt_FR_dict[f'FRt{top_idx}/b'])
            & (
                (
                    (dataset[f'TARGETS/FRt{pred_idx}/q1'] == tgt_FR_dict[f'FRt{top_idx}/q1'])
                    & (dataset[f'TARGETS/FRt{pred_idx}/q2'] == tgt_FR_dict[f'FRt{top_idx}/q2'])
                ) | (
                    (dataset[f'TARGETS/FRt{pred_idx}/q1'] == tgt_FR_dict[f'FRt{top_idx}/q2'])
                    & (dataset[f'TARGETS/FRt{pred_idx}/q2'] == tgt_FR_dict[f'FRt{top_idx}/q1'])
                )
            )
        )

################################################
# Computes if event has valid tops
def valid_mask(dataset, top_idx, mode: str='all'):
    if mode == 'all':
        return (
            (tgt_FB_dict[f'FBt{top_idx}/mask'])
            | (tgt_SRqq_dict[f'SRqqt{top_idx}/mask'])
            | (tgt_FR_dict[f'FRt{top_idx}/mask'])
        )
    elif mode == 'FB':
        return (tgt_FB_dict[f'FBt{top_idx}/mask'])
    elif mode == 'SR':
        return (tgt_SRqq_dict[f'SRqqt{top_idx}/mask'])
    elif mode == 'FR':
        return (tgt_FR_dict[f'FRt{top_idx}/mask'])

################################################
# Save out new h5 file
if MAKEOUT:
    if os.path.exists(OUT_FILEPATH): os.remove(OUT_FILEPATH)
    with h5py.File(OUT_FILEPATH, 'a') as f:
        with h5py.File(IN_FILEPATH, 'r') as test_f:
            for jet_class in test_f['INPUTS'].keys():
                for variable in test_f['INPUTS'][jet_class].keys():
                    if f'INPUTS/{jet_class}/{variable}' not in f:
                        f[f'INPUTS/{jet_class}/{variable}'] = test_f[f'INPUTS/{jet_class}/{variable}'][:]
    
        for label, column in dataset.items():
            # print(f"{label}, {ak.type(column)} - \n  {column}")
            f[label] = ak.to_numpy(column, allow_missing=False)

################################################
# Plot FR and SR Top χ² histograms
if PLOTCHI2: 
    plot_chi2(fr_selected_chi2, 'FR', cut=CHI2_FR_CUT, bins_=50)
    plot_chi2(fr_selected_chi2, 'FR', cut=20.0, bins_=50)
    plot_chi2(sr_selected_chi2, 'SR', cut=CHI2_SR_CUT, bins_=50)
    plot_chi2(sr_selected_chi2, 'SR', cut=15.0, bins_=50)