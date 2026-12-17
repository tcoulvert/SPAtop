import json
import os
import sys

import numpy as np
import vector
vector.register_awkward()

from src.analysis.plot import plot_pur_eff_w_dict

if len(sys.argv) < 2: raise Exception('You need to provide path to config.')

for filepath in sys.argv[1:]:
    with open(filepath, 'r') as f:
        config = json.load(f)
    
    if not os.path.exists(config['save_path']):
        os.makedirs(config['save_path'])
    
    plot_pur_eff_w_dict(config['files'], config['save_path'], proj_name='SPAtop', bins_dict=config["bins"])
