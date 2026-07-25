#%%

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import PathCollection
import os
import sys
import seaborn as sns
# import pandas as pd

# Add the parent-parent directory to the system path
grandparent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.append(grandparent_dir)

# Set the file's directory as the working directory
working_dir = os.path.abspath(os.path.dirname(__file__))
os.chdir(working_dir)

from fun_Compare import fun_suc_rat

#%% Set the parameters for the plot

plot_type=3 #1:suc rat 2:energy 3:violin plot 

tolent_ratio=10e-3

itemnum=6

name='dat_T=20_N=35_n_a=10_sd=10_dijtype=0_anl=4_eta_tau=1000_rp=200_Ndij=100_rtol=-3_atol=-6_bfN=100_RK4_82h.npz'

# Define the file name
file_name = os.path.join(working_dir, name)

_, ext = os.path.splitext(file_name)


if ext == '.npy':
    loaded_data = np.load(file_name, allow_pickle=True).item()
elif ext == '.npz':
    loaded_data = np.load(file_name, allow_pickle=True)



eng_dy_noanneal_storage = loaded_data['eng_dy_noanneal_storage']
eng_dy_storage = loaded_data['eng_dy_storage']
eng_gd_storage = loaded_data['eng_gd_storage']
eng_Rd_const_d_storage = loaded_data['eng_Rd_const_d_storage']
eng_Rd_anneal_d_storage = loaded_data['eng_Rd_anneal_d_storage']
eng_Rd_anneal_chaos_d_storage = loaded_data['eng_Rd_anneal_chaos_d_storage']
eng_Rd_global_d_storage = loaded_data['eng_Rd_global_d_storage']
eng_Rd_global_chaos_d_storage = loaded_data['eng_Rd_global_chaos_d_storage']


eng_ground_storage=loaded_data['eng_ground_storage']

title_string=name #loaded_data['title_string']
title_string=title_string.replace('.npy', '_')

annealing_flag=loaded_data['annealing_flag']


Nloopdij, Nloop = eng_dy_storage.shape

success_rates_dy_noanneal = np.full(Nloopdij, -1.0)  # Initialize as an array of -1 with length Nloopdij
success_rates_dy = np.full(Nloopdij, -1.0)  # Initialize as an array of -1 with length Nloopdij
success_rates_gd = np.full(Nloopdij, -1.0)
success_rates_Rd_const_d = np.full(Nloopdij, -1.0)
success_rates_Rd_anneal_d = np.full(Nloopdij, -1.0)
success_rates_Rd_anneal_chaos_d = np.full(Nloopdij, -1.0)
success_rates_Rd_global_d = np.full(Nloopdij, -1.0)
success_rates_Rd_global_chaos_d = np.full(Nloopdij, -1.0)


print(f'tolent_ratio={tolent_ratio}')


for k in range(Nloopdij):
    eng_dy_noanneal = eng_dy_noanneal_storage[k, :]
    eng_dy = eng_dy_storage[k, :]
    eng_gd = eng_gd_storage[k, :]
    eng_Rd_const_d = eng_Rd_const_d_storage[k, :]
    eng_Rd_anneal_d = eng_Rd_anneal_d_storage[k, :]
    eng_Rd_anneal_chaos_d = eng_Rd_anneal_chaos_d_storage[k, :]
    eng_Rd_global_d = eng_Rd_global_d_storage[k, :]
    eng_Rd_global_chaos_d = eng_Rd_global_chaos_d_storage[k, :]

    eg=eng_ground_storage[k]

    success_rates_dy_noanneal[k] = fun_suc_rat(eng_dy_noanneal, eg, tolent_ratio)
    success_rates_dy[k] = fun_suc_rat(eng_dy, eg, tolent_ratio)
    success_rates_gd[k] = fun_suc_rat(eng_gd, eg, tolent_ratio)
    success_rates_Rd_const_d[k] = fun_suc_rat(eng_Rd_const_d, eg, tolent_ratio)
    success_rates_Rd_anneal_d[k] = fun_suc_rat(eng_Rd_anneal_d, eg, tolent_ratio)
    success_rates_Rd_anneal_chaos_d[k] = fun_suc_rat(eng_Rd_anneal_chaos_d, eg, tolent_ratio)
    success_rates_Rd_global_d[k] = fun_suc_rat(eng_Rd_global_d, eg, tolent_ratio)
    success_rates_Rd_global_chaos_d[k] = fun_suc_rat(eng_Rd_global_chaos_d, eg, tolent_ratio)



# Specify current working directory (cwd) as the save path
script_dir = os.path.dirname(os.path.abspath(__file__))
filename = f"{title_string.replace(' ', '_')}"



#%%violin plot
if plot_type==3:
    # Combine the data into a list for easy plotting
    data = [success_rates_dy, success_rates_Rd_const_d, success_rates_gd, success_rates_Rd_anneal_d, success_rates_Rd_global_d]

    label_fontsize = 16

    # Set font size for all labels globally
    plt.rcParams.update({'font.size': label_fontsize})

    

    # Set up the figure and violin plot
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.violinplot(data=data, cut=0, ax=ax, inner='box', linewidth=1)  # Use ax for better control

    # Replace Seaborn's circular median markers with small white boxes.
    for collection in ax.collections:
        if isinstance(collection, PathCollection):
            collection.set_visible(False)

    medians = np.array([np.median(values) for values in data])
    ax.scatter(
        np.arange(len(data)),
        medians,
        marker='s',
        s=38,
        facecolor='white',
        edgecolor='#3d3d3d',
        linewidth=0.9,
        zorder=8,
        clip_on=False,
    )

    # Customize plot labels and titles
    ax.set_xticks(range(len(data)))
    ax.set_xticklabels(['CT GA', 'GD', 'L-BFGS-B', 'GBB EA', 'GBB GA'], rotation=15)

    # Apply font size settings directly to ticks
    ax.tick_params(axis='both', which='major', labelsize=label_fontsize)

    ax.set_ylabel('Success Rate',fontsize=label_fontsize)
    ax.set_ylim(0, 1.0005)




    # %% Save the plot
    fig.tight_layout()
    fig.savefig('suc_rate_compare.png', dpi=300)
    fig.savefig('suc_rate_compare.eps', bbox_inches='tight')
    fig.savefig('suc_rate_compare.pdf', bbox_inches='tight')
    
    # plt.show()


# %%
