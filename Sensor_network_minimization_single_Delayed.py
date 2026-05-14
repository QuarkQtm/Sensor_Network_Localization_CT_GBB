
#%% preamble
import time
start_time = time.time()
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
# plt.rcParams['font.family'] = 'Times New Roman'
from matplotlib.ticker import ScalarFormatter

from scipy.optimize import differential_evolution,minimize

import tracemalloc

from numba import njit

# Add the parent-parent directory to the system path
grandparent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.append(grandparent_dir)

# Set the file's directory as the working directory
working_dir = os.path.abspath(os.path.dirname(__file__))
os.chdir(working_dir)


from fun_common import gen_random_real_symmetric_matrix,animation_point, gen_dij_imcompat_selected, gen_dij_imcompat, gen_dij_from_ran_points, gen_dij_with_anchor_ram, gen_symme_matrix_with_anchor,generate_symmetric_binary_matrix,decaying_steps,gen_eng
from fun_GBB import fun_Rd

from fun_Compare import fun_ct_explicit, gen_Phi, fun_ct


#%% program parameters
N=50 #total number of vertex
n_ancho=5

T = 10


annealing_flag=0 #0: no anneal; 1: linear; 2: tanh; 3: sin
repeat_flag=0 # non-zero: repreat with psi0 tauij0; 
full_confidence_flag=1 # 0: random wij; 1: all ones wij

d_scale=1
dij_type=0 # 0: random; 1: from points; 2: fully incompatible 3: fractional incompatible
dij_imcompat_fraction = 1
dij_digit=6 #round dij to digit decimal places

dt= 0.01 # time step
nt = round(T/dt)+1 # number of time steps

delay_flag = 2 # 0: no delay; 1: delay tau; 2: delay psi
delay_time = 20 * dt
store_selective_flag = 0 # store selective steps, 0: no; 1: yes

learning_rate_tau = 1
learning_rate_psi = 1

scipy_global=0 #debug set to 0, generate figure set to 1
scipy_local=1
brute_force_n=100

plot_evo_point_flag=0

#sin annealing control parameters
#fct=1+amp*sin(ct*time+pi/2)*exp(-decay*time/T)
annel_sin_amp=1.2
annel_sin_ct=2
annel_sin_decay=6


#define parameter class to pass onto the funtion
class Parameters:
    def __init__(self, annealing_flag, eta_tau, eta_psi, T, nt, dt, rtol=1e-4, atol=1e-6, annel_sin_amp=1.2, annel_sin_ct=2, annel_sin_decay=6,
                 delay_flag=0, delay_time=0, repeat_flag=0, psi_ancho0=None, psiv0=None, tauij0=None, store_selective_flag=False):
        self.annealing_flag = annealing_flag
        self.eta_tau = eta_tau
        self.eta_psi = eta_psi
        self.T = T
        self.annel_sin_amp = annel_sin_amp
        self.annel_sin_ct = annel_sin_ct
        self.annel_sin_decay = annel_sin_decay
        self.delay_flag = delay_flag
        self.delay_time = delay_time
        self.nt = nt
        self.dt = dt
        self.rtol = rtol
        self.atol = atol
        #control parameters
        self.repeat_flag = repeat_flag
        self.psi_ancho0 = psi_ancho0
        self.psiv0 = psiv0
        self.tauij0 = tauij0
        #storage control
        self.store_selective_flag = store_selective_flag
        

n_free = N-n_ancho  # Number of variables to optimize

# seed_ran=45124598987
# rng=np.random.default_rng(seed_ran)
rng=np.random.default_rng()

if repeat_flag==0: 
    
    psi_ancho = (rng.uniform(0, d_scale, n_ancho) + 1j * rng.uniform(0, d_scale, n_ancho))
    psi_ancho0=psi_ancho.copy()
    
    #generate distance matrix by different methods
    if dij_type==0:
        print('gen dij randomly')
        dij=np.round(gen_dij_with_anchor_ram(N,psi_ancho,d_scale,rng),dij_digit)
    elif dij_type==1:
        print('gen dij from points')
        dij=np.round(gen_dij_from_ran_points(N, psi_ancho, d_scale, rng, dij_digit),dij_digit)
    elif dij_type==2:
        print('gen dij incompatible')
        dij=np.round(gen_dij_imcompat(N, psi_ancho, d_scale, rng), dij_digit)
    elif dij_type==3:
        print('gen dij fractional incompatible')
        print(f'incompatible fraction={dij_imcompat_fraction}')
        dij=np.round(gen_dij_imcompat_selected(N, psi_ancho, d_scale, rng, dij_imcompat_fraction), dij_digit)

    dij0=dij.copy()
    
    if full_confidence_flag==0:
        wij=generate_symmetric_binary_matrix(N, n_ancho,rng)
    elif full_confidence_flag==1:
        wij=np.ones((N,N))
        print('full confidence wij')
    else:
        print('wrong wij type')
        sys.exit(1)
    

    wij0=wij.copy()
    
    A = np.max(dij) if psi_ancho.size == 0 else np.max(np.abs(psi_ancho)) + np.max(dij)
    psitemp = rng.uniform(0, A, n_free) + 1j * rng.uniform(0, A, n_free)
    
    psi_combine0=np.concatenate((psi_ancho, psitemp))
    
    tauij=tauij=gen_random_real_symmetric_matrix(N, rng)
    tauij[:n_ancho, :n_ancho] = 0
    tauij0=tauij.copy()


    #store dij and wij into a file
    np.savez(f'dat_N={N}_dijtype={dij_type}.npz', dij0=dij0, wij0=wij0,psi_ancho0=psi_ancho0,psiv0=psitemp,tauij0=tauij0)
    
    
else:
    with np.load(f'dat_N={N}_dijtype={dij_type}.npz') as loaded_data:
        print("\nrepeat on\n")

        dij0=loaded_data['dij0']
        wij0=loaded_data['wij0']
        psi_ancho0=loaded_data['psi_ancho0']

        dij=dij0
        wij=wij0
        psi_ancho=psi_ancho0
        psitemp=loaded_data['psiv0']
        tauij=loaded_data['tauij0']

        loaded_data.close()

        if len(dij)!=N:
            print('dij length not equal to N')
            sys.exit(1)
    
    
    
print(f"Distance matrix = \n{dij}")


print(f"\nconfidant matrix = \n{np.round(wij,1)}")




#%% dynamic evolution section

ct_dynamic_start_time=time.time()

#initilize parameter class
par = Parameters(annealing_flag=annealing_flag, eta_tau=learning_rate_tau, eta_psi=learning_rate_psi, T=T, nt=nt, dt=dt, delay_flag=delay_flag, delay_time=delay_time, 
                 repeat_flag=repeat_flag, psi_ancho0=psi_ancho, psiv0=psitemp, tauij0=tauij, store_selective_flag= store_selective_flag)
if delay_flag!=0:
    print(f'\ndelay tau equations with delay time={delay_time}' if delay_flag==1 else f'\ndelay psi equations with delay time={delay_time}')


print('\nRK4 delay\n')

tracemalloc.start()

# result = fun_ct(psi_ancho, dij0, wij0, par, rng)
result = fun_ct_explicit(psi_ancho, dij0, wij0, par, rng, delay_flag=delay_flag)

current, peak = tracemalloc.get_traced_memory()
print(f"ct Current memory usage: {current / 1024**2:.2f} MiB")
print(f"ct Peak memory usage: {peak / 1024**2:.2f} MiB")
tracemalloc.stop()

# Unpack result
_, engs_ct, ts_ct, psis, tauijs, _ = result


# plt.plot(ts_ct,engs_ct)

ct_dynamic_end_time=time.time()

print(f"ct_dynamic_end_time={ct_dynamic_end_time-ct_dynamic_start_time}")

#end of dynamics
#==============================================================================

#%% Richard's method

Rd_start_time=time.time()

if n_ancho!=0:
    eng_Rd=fun_Rd(psi_ancho,dij0,wij0)

Rd_end_time = time.time()

# print(f'eng_rd={eng_Rd}')
#end of Richard's method
#==============================================================================

#%% scipy with Numba
#==============================================================================

#%%
# Numba scipy
@njit
def gen_eng_numba(psi, dij, wij):
    N = len(psi)
    energy = 0.0
    for i in range(N):
        for j in range(i + 1, N):  # Only loop over upper triangle (excluding diagonal)
            diff = psi[i] - psi[j]
            dist2 = (diff.real)**2 + (diff.imag)**2
            energy += wij[i, j] * (dist2 - dij[i, j]**2)**2
    return energy

#warm up Numba
_ = gen_eng_numba(np.zeros(N, dtype=np.complex128), dij, wij)

def objective_function_ancho(x):
    complex_vars = x[:n_free] + 1j * x[n_free:]
    combined_array = np.concatenate((psi_ancho, complex_vars))
    return gen_eng_numba(combined_array, dij, wij)

#============================================
#vectorized version 
@njit
def gen_eng_numba_vectorized(psi_batch, dij, wij):
    n_candidates = psi_batch.shape[0]
    N_psi = psi_batch.shape[1]

    energies = np.zeros(n_candidates, dtype=np.float64)

    for k in range(n_candidates):
        current_psi = psi_batch[k]
        for i in range(N_psi):
            for j in range(i + 1, N_psi):
                diff = current_psi[i] - current_psi[j]
                dist2 = diff.real * diff.real + diff.imag * diff.imag
                d_diff = dist2 - dij[i, j] * dij[i, j]
                energies[k] += wij[i, j] * d_diff * d_diff
    return energies

# Warm up the Numba function
dummy_psi_batch = np.zeros((1, N), dtype=np.complex128)
_ = gen_eng_numba_vectorized(dummy_psi_batch, dij, wij)


@njit
def gen_eng_numba_vectorized(psi_batch, dij, wij):
    n_candidates = psi_batch.shape[0]
    N_psi = psi_batch.shape[1]

    energies = np.empty(n_candidates, dtype=np.float64)

    for k in range(n_candidates):
        current_psi = psi_batch[k, :]
        energy = 0.0
        for i in range(N_psi):
            for j in range(i + 1, N_psi):
                diff = current_psi[i] - current_psi[j]
                dist2 = (diff.real)**2 + (diff.imag)**2
                energy += wij[i, j] * (dist2 - dij[i, j]**2)**2
        energies[k] = energy
    return energies

# Warm up the Numba function
dummy_psi_batch = np.zeros((1, N), dtype=np.complex128)
_ = gen_eng_numba_vectorized(dummy_psi_batch, dij, wij)


# --- CORRECTED Vectorized Objective Function ---
# This function must accept `x` as its first argument, followed by `*args`
def objective_function_ancho_vectorized(x, n_free_arg, psi_ancho_arg, dij_arg, wij_arg):
    
    x_correct_shape = x.T # Shape: (n_candidates, 2 * n_free_arg)

    n_candidates = x_correct_shape.shape[0]

    # These slices should now correctly extract the parts
    real_parts_batch = x_correct_shape[:, :n_free_arg]  # Shape: (n_candidates, n_free_arg)
    imag_parts_batch = x_correct_shape[:, n_free_arg:]  # Shape: (n_candidates, n_free_arg)

    complex_vars_batch = real_parts_batch + 1j * imag_parts_batch

    psi_ancho_tiled = np.tile(psi_ancho_arg, (n_candidates, 1))

    combined_array_batch = np.concatenate((psi_ancho_tiled, complex_vars_batch), axis=1)

    results = gen_eng_numba_vectorized(combined_array_batch, dij_arg, wij_arg)

    return results

# definition of vectorized objective function end
#===========================================================


scipy_numba_start_time=time.time()

scale_factor = np.max(dij) if psi_ancho.size == 0 else np.max(np.abs(psi_ancho)) + np.max(dij)  # Adjust this scale factor as needed
real_bounds = (-scale_factor * d_scale, scale_factor * d_scale)
imag_bounds = (-scale_factor * d_scale, scale_factor * d_scale)
bounds = [real_bounds] * n_free + [imag_bounds] * n_free

if scipy_global != 0:
    print('Scipy global minimum enabled with vectorized Numba.')
    tracemalloc.start()

    # Pass the extra arguments using the 'args' parameter
    result_gm = differential_evolution(
        objective_function_ancho_vectorized,
        bounds,
        args=(n_free, psi_ancho, dij, wij), # <--- CORRECT WAY TO PASS ARGS
        strategy='best1bin',
        rng=rng,
        maxiter=1000,
        popsize=35,
        tol=1e-5,
        init='sobol',
        vectorized=True,
        polish=True
    )

    current, peak = tracemalloc.get_traced_memory()
    print(f"scipy global current memory usage: {current / 1024**2:.2f} MiB")
    print(f"scipy global peak memory usage: {peak / 1024**2:.2f} MiB")
    tracemalloc.stop()

    psitemp_sci_gm = result_gm.x[:n_free] + 1j * result_gm.x[n_free:]
    eng_sci_gm = gen_eng_numba(np.concatenate((psi_ancho, psitemp_sci_gm)), dij, wij)


    scipy_numba_end_time = time.time()

    print(f"scipy_global_time={scipy_numba_end_time-scipy_numba_start_time}")


#%% 
# brute force local search
def multi_start_local_search(objective_function, bounds, n_starts=100, method='L-BFGS-B', rng=None, maxfun=50000):
    if rng is None:
        rng = np.random.default_rng()
    
    best_result = None
    best_value = np.inf

    for i in range(n_starts):
        x0 = np.array([rng.uniform(low, high) for (low, high) in bounds])
        
        result = minimize(
            objective_function,
            x0,
            method=method,
            options={'maxfun': maxfun, 'maxiter': maxfun}  # You can adjust maxiter if needed
        )

        if result.fun < best_value:
            best_value = result.fun
            best_result = result

    return best_result

time_brute_start_time = time.time()

result = multi_start_local_search(objective_function_ancho, bounds, n_starts=brute_force_n, rng=rng)

time_brute_end_time = time.time()

# Get complex result
psitemp_sci_gd = result.x[:n_free] + 1j * result.x[n_free:]
psi_gd = np.concatenate((psi_ancho, psitemp_sci_gd))
eng_brute_force_gd = gen_eng_numba(psi_gd, dij, wij)

print(f"brute force gd: n_bf= {brute_force_n}, eng_bf = {eng_brute_force_gd:.6f}, time taken: {time_brute_end_time - time_brute_start_time:.2f} seconds")


#end of scipy

#=============================================
#%% plot energy evolution

label_fontsize=16

if scipy_global!=0:
    clip_threshold = 3.5*eng_sci_gm
    clip_ylim=np.min( [np.max(engs_ct) , clip_threshold ])
else:
    clip_ylim = 3.5* np.min(engs_ct)
    clip_threshold = clip_ylim

clipped_eng_s=engs_ct.copy()
clipped_eng_s[engs_ct > clip_threshold] = np.nan # Clip eng_s values

lwith=2.2


fig, ax = plt.subplots(1, 3, figsize=(8, 5))

#plot global energy
if scipy_global!=0:
    ax[0].plot(ts_ct,[eng_sci_gm] * len(ts_ct),label='scipy gm', color='orange', linestyle='--', linewidth=lwith)

#plot dynamic energy evolution
ax[0].plot(ts_ct,clipped_eng_s, linewidth=lwith)
ax[0].set_ylim([0, clip_ylim])
# Set the y-axis label and use scientific notation
ax[0].yaxis.set_major_formatter(ScalarFormatter())
ax[0].ticklabel_format(style='sci', axis='y', scilimits=(0,0))
# ax[0].set_xticks(range(0, T, 2))
ax[0].set_xlabel('Time', fontsize=label_fontsize)
ax[0].set_ylabel('Energy', fontsize=label_fontsize)

ax[0].plot(ts_ct,[eng_brute_force_gd] * len(ts_ct),label='brute force', color='brown', linestyle='-', linewidth=lwith)


#line color definition
bc=(123/255,104/255,238/255)
gc=(34/255,139/255,34/255)


ax[1].plot(ts_ct, np.abs(psis[n_ancho + 0,:]), label="1", color=gc, linestyle='-', linewidth=lwith)       # Solid line
ax[1].plot(ts_ct, np.abs(psis[n_ancho + 1,:]), label="2", color='brown', linestyle='--', linewidth=lwith)    # Dashed line
ax[1].plot(ts_ct, np.abs(psis[n_ancho + 2,:]), label="3", color=bc, linestyle='-.', linewidth=lwith)     # Dash-dotted line

# ax[1].set_xticks(range(0, T, 2))
ax[1].set_xlabel('Time', fontsize=label_fontsize)
ax[1].set_ylabel('Amplitude', fontsize=label_fontsize)
ax[1].set_title(rf'$\eta_\tau = {learning_rate_tau}$', fontsize=label_fontsize)


ax[2].plot(ts_ct, np.angle(psis[n_ancho + 0,:]), label="1", color=gc, linestyle='-', linewidth=lwith)       # Solid line
ax[2].plot(ts_ct, np.angle(psis[n_ancho + 1,:]), label="2", color='brown', linestyle='--', linewidth=lwith)    # Dashed line
ax[2].plot(ts_ct, np.angle(psis[n_ancho + 2,:]), label="3", color=bc, linestyle='-.', linewidth=lwith)     # Dash-dotted line
# ax[2].set_xticks(range(0, T, 2))
ax[2].set_xlabel('Time', fontsize=label_fontsize)
ax[2].set_ylabel('Phase', fontsize=label_fontsize)


# Add labels "(a)", "(b)", "(c)" to the top right corners
abc_fontsize = 18
ax[0].text(0.95, 0.95, '(a)', transform=ax[0].transAxes, ha='right', va='top', fontsize=abc_fontsize)
ax[1].text(0.95, 0.95, '(b)', transform=ax[1].transAxes, ha='right', va='top', fontsize=abc_fontsize)
ax[2].text(0.95, 0.95, '(c)', transform=ax[2].transAxes, ha='right', va='top', fontsize=abc_fontsize)

ax[0].tick_params(axis='both', which='major', labelsize=label_fontsize)
ax[0].yaxis.get_offset_text().set_fontsize(label_fontsize)  # Exponent (offset text)
ax[1].tick_params(axis='both', which='major', labelsize=label_fontsize)
ax[2].tick_params(axis='both', which='major', labelsize=label_fontsize)

plt.tight_layout()

file_name = f'eng_N={N},dijtype={dij_type}_etatau={learning_rate_tau}.png'
# plt.savefig(os.path.join('./SNL_Single_figures', file_name), dpi=300)
# plt.savefig(os.path.join('./SNL_Single_figures', file_name), dpi=300)

plt.show()

#=================================================================


#==============================================================================
#%% plot full energy evolution

plot_eng_flag=1

if plot_eng_flag!=0:

    # plt.figure(figsize=(8, 6))
    plt.plot(ts_ct,[eng_brute_force_gd] * len(ts_ct),label='bf', color='green', linestyle='--', linewidth=lwith)

    plt.plot(ts_ct, engs_ct, label='Energy', linewidth=2.2)

    plt.xlabel('Time', fontsize=label_fontsize)
    plt.ylabel('Energy', fontsize=label_fontsize)

    # Set tick label sizes for both axes
    plt.xticks(fontsize=label_fontsize)
    plt.yticks(fontsize=label_fontsize)

    if delay_flag ==0:
        title_str = rf'dt={dt} no delay, $\eta_\tau$={learning_rate_tau}'
    elif delay_flag == 1:
        title_str = f'dt={dt}, delay tau, delay time={delay_time}'
    elif delay_flag == 2:
        title_str = rf'dt={dt}, $\Delta t_{{\psi}}$={delay_time}, $\eta_\tau$={learning_rate_tau}'

    plt.title(title_str, fontsize=label_fontsize)
    plt.grid(True, linestyle='--', alpha=0.6)  # light dashed grid for readability

    plt.legend(fontsize=label_fontsize)  # legend with matching font size

    plt.tight_layout()  # nicely adjust layout

    # Make sure the folder exists
    os.makedirs('temp_figs', exist_ok=True)

    # Save the figure in the folder
    # plt.savefig(os.path.join('temp_figs', title_str + '.png'), dpi=300)



#===================================================
#%% end matter


end_time = time.time()
excution_time = end_time - start_time


if scipy_global!=0:
    # eng_sci_gm=np.round(eng_sci_gm, 6)
    print(f'\neng_dy={engs_ct[-1]:.4f}, eng_bruteforce={eng_brute_force_gd:.4f}, eng_gm={eng_sci_gm:.4f}')
    # print(f'scipy run time:{np.round(scipy_end_time-scipy_start_time,2)}')
else:
    print(f'\neng_dy={engs_ct[-1]:.4f}, eng_bruteforce={eng_brute_force_gd:.4f}, ratio={(engs_ct[-1]-eng_brute_force_gd)/eng_brute_force_gd:.5f}')



print(f'ct dynamic run time:{ct_dynamic_end_time-ct_dynamic_start_time:.2f}')
print(f'Rd run time:{Rd_end_time-Rd_start_time:.2f}')
print(f'brute force run time:{time_brute_end_time-time_brute_start_time:.2f}')
if scipy_global!=0:
    print(f'scipy global run time:{scipy_numba_end_time-scipy_numba_start_time:.2f}')


#%%write to file
# Construct the log line
# log_line = f"N={N}, ancho={n_ancho}, T={T}, dt={dt}, delay time={delay_time}, ct time={ct_dynamic_end_time-ct_dynamic_start_time:.2f}, bf n={brute_force_n}, bf time={time_brute_end_time-time_brute_start_time:.2f}, eng_ct={engs_ct[-1]:.4f} eng_bf={eng_brute_force_gd:.4f}\n"

# # Write or append to the file
# with open("delay_record.txt", "a") as file:
#     file.write(log_line)


#plot evolution of points
# if plot_evo_point_flag!=0:
#     animation_point(psis,psi_gd)



print('\nprogram finished')
