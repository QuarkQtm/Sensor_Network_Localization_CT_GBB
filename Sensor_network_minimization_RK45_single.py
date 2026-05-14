
#%% preamble

import time
start_time = time.time()
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
# plt.rcParams['font.family'] = 'Times New Roman'
from matplotlib.ticker import ScalarFormatter

from scipy.optimize import curve_fit

from scipy.optimize import differential_evolution,minimize

from numba import njit
from dataclasses import dataclass
from typing import Optional

import tracemalloc

from fun_Compare import eq_ct, gen_Phi

# Add the parent-parent directory to the system path
grandparent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.append(grandparent_dir)

# Set the file's directory as the working directory
working_dir = os.path.abspath(os.path.dirname(__file__))
os.chdir(working_dir)


from fun_common import gen_random_real_symmetric_matrix, animation_point, gen_dij_imcompat_selected, gen_dij_imcompat, gen_dij_from_ran_points, gen_dij_with_anchor_ram, gen_symme_matrix_with_anchor,generate_symmetric_binary_matrix, generate_symmetric_float_matrix, decaying_steps,gen_eng
from fun_GBB import fun_Rd

from fun_Compare import fun_ct, gen_Phi


#%% program parameters
N=50 #total number of vertex
anchor_ratio=0.2 #ratio of anchor nodes
n_ancho=int(N * anchor_ratio)  # Number of anchor nodes

T = 10


annealing_flag=4 #0: no anneal; 3: sin 4: sin no T dependence
repeat_flag=0 # non-zero: repreat with psi0 tauij0; 
full_confidence_flag=0 # 0: wij in {0, 1}; 1: all ones wij; 2: wij in [0,1]

d_scale=10
dij_type=0 # 0: random; 1: from points; 2: fully incompatible 3: fractional incompatible
dij_imcompat_fraction = 3
dij_digit=15

learning_rate_tau = 800
learning_rate_psi = 1

n_free = N-n_ancho  # Number of variables to optimize

scipy_global=0 #debug set to 0, generate figure set to 1
brute_force_n=100

plot_evo_point_flag=0


#annealing_flag=3: fct=1+amp*sin(ct*time+pi/2)*exp(-decay*time/T)
#annealing_flag=4: fct=1+amp*sin(ct*time+pi/2)*exp(-decay*time)   no T dependence

annel_sin_amp=1.2
annel_sin_ct=2
annel_sin_decay=6
if annealing_flag == 4:
    print('annealing_flag=4, no T dependence')
    annel_sin_decay=0.75



#define parameter class to pass onto the funtion
@dataclass(frozen=True)
class Parameters:
    annealing_flag: int
    eta_tau: float
    eta_psi: float
    T: float
    rtol: float
    atol: float
    annel_sin_amp: float
    annel_sin_ct: float
    annel_sin_decay: float
    repeat_flag: int = 0
    psi_ancho0: Optional[np.ndarray] = None
    psiv0: Optional[np.ndarray] = None
    tauij0: Optional[np.ndarray] = None



# seed_ran=45124598987
# rng=np.random.default_rng(seed_ran)
rng=np.random.default_rng()

if repeat_flag==0: 
    
    psi_ancho=(rng.random(n_ancho)+1j*rng.random(n_ancho) )*d_scale  #random rng version
    # psi_ancho=(np.random.rand(n_ancho)+1j*np.random.rand(n_ancho) )*d_scale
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
        dij=np.round(gen_dij_imcompat_selected(N, psi_ancho, d_scale, rng, dij_imcompat_fraction), digit)

    dij0=dij.copy()
    
    if full_confidence_flag==0:
        wij=generate_symmetric_binary_matrix(N, n_ancho,rng)
    elif full_confidence_flag==1:
        wij=np.ones((N,N))
        print('full confidence wij')
    elif full_confidence_flag==2:
        wij=generate_symmetric_float_matrix(N, n_ancho, rng)
        print('wij is in [0,1]')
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
    
    
    
# print(f"Distance matrix = \n{dij}")


# print(f"\nconfidant matrix = \n{np.round(wij,1)}")




#%% dynamic evolution section

ct_dynamic_start_time=time.time()

rtol=1e-4
atol=1e-6

#initilize parameter class
par = Parameters(annealing_flag=annealing_flag, eta_tau=learning_rate_tau, eta_psi=learning_rate_psi, T=T, rtol=rtol, atol=atol, annel_sin_amp=annel_sin_amp, annel_sin_ct=annel_sin_ct, annel_sin_decay=annel_sin_decay, repeat_flag=repeat_flag, psi_ancho0=psi_ancho0, psiv0=psitemp, tauij0=tauij)

method_lst = ['RK45', 'DOP853', 'BDF', 'RK23']

ivp_method = method_lst[0]  # Choose the method for ivp solver

print(f'\nivp solver method={ivp_method}\n')

teval=None
# teval=np.linspace(1, T, 10000)  # Time points to evaluate the solution

# run the RK45 IVP solver
# _, engs_ct, ts_ct, psis, tauijs=fun_ct(psi_ancho, dij0, wij0, par, rng, ivp_method, teval)

tracemalloc.start()

result = fun_ct(psi_ancho, dij0, wij0, par, rng, ivp_method, teval)

current, peak = tracemalloc.get_traced_memory()
print(f"ct Current memory usage: {current / 1024**2:.2f} MiB")
print(f"ct Peak memory usage: {peak / 1024**2:.2f} MiB")
tracemalloc.stop()

# Unpack result
_, engs_ct, ts_ct, psis, tauijs = result


# plt.plot(ts_ct,engs_ct)

ct_dynamic_end_time=time.time()

print(f"ct_dynamic_end_time={ct_dynamic_end_time-ct_dynamic_start_time}")

#end of dynamics
#==============================================================================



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
real_bounds = (0, scale_factor)
imag_bounds = (0, scale_factor)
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
#==============================================================================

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

ax[0].plot(ts_ct,[eng_brute_force_gd] * len(ts_ct),label='scipy gm', color='green', linestyle='--', linewidth=lwith)
#plot dynamic energy evolution
ax[0].plot(ts_ct,clipped_eng_s, linewidth=lwith)
ax[0].set_ylim([0, clip_ylim])
# Set the y-axis label and use scientific notation
ax[0].yaxis.set_major_formatter(ScalarFormatter())
ax[0].ticklabel_format(style='sci', axis='y', scilimits=(0,0))
# ax[0].set_xticks(range(0, T, 2))
ax[0].set_xlabel('Time', fontsize=label_fontsize)
ax[0].set_ylabel('Energy', fontsize=label_fontsize)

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
ax[2].set_title(f'solver = {ivp_method}', fontsize=label_fontsize)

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
#%% plot Frobenius norm

plot_norms_flag=0

if plot_norms_flag!=0:

    fro_norms_tau = np.linalg.norm(tauijs, axis=(0, 1)) 

    fro_norms_psi = np.linalg.norm(psis, axis=0)

    # shift the scale
    sdif = np.abs(fro_norms_tau[-1] - fro_norms_psi[-1])
    fro_norms_tau = fro_norms_tau - sdif


    plt.figure(figsize=(8, 4))
    plt.plot(ts_ct, fro_norms_tau, label='‖tauij‖ shifted')
    plt.plot(ts_ct, fro_norms_psi, label='‖psis‖')
    plt.ylim(-sdif, sdif)
    plt.xlabel('Time')
    plt.ylabel('Frobenius Norm')
    plt.legend()

#====================================================================
#%% plot derivative

plot_derivative_flag=0

if plot_derivative_flag!=0:
    N, Nt = psis.shape

    dy1_norms = np.empty(Nt)
    dy2_norms = np.empty(Nt)

    dy1_all = np.empty((N, Nt), dtype=complex)       # Each column is dy1 at time t
    dy2_all = np.empty((N, N, Nt))    # Each slice [:, :, i] is dy2 at time t

    fun_const = lambda t: 1

    for i in range(Nt):
        t = ts_ct[i]
        y1 = psis[:, i]              # shape (N,)
        y2 = tauijs[:, :, i]         # shape (N, N)

        # Flatten into state vector
        y_flat = np.concatenate([y2.flatten(), y1])

        # Call the system function
        dydt = eq_ct(t, y_flat, dij0, wij, n_ancho, (learning_rate_tau, learning_rate_psi), fun_const)

        # Extract derivatives
        dy2 = dydt[:N*N].reshape(N, N)
        dy1 = dydt[N*N:]

        # Store full derivatives
        dy1_all[:, i] = dy1
        dy2_all[:, :, i] = np.real(dy2)

        # Store norms
        dy1_norms[i] = np.linalg.norm(dy1)
        dy2_norms[i] = np.linalg.norm(dy2)


    tb=19
    te=20

    tb_idx = np.searchsorted(ts_ct, tb, side='left')
    te_idx = np.searchsorted(ts_ct, te, side='right')

    taupos=(0,1)

    #plot dy1 dy2 specific point
    plt.plot(ts_ct[tb_idx:te_idx],dy2_all[taupos[0],taupos[1],tb_idx:te_idx], label='dtau/dt')
    plt.plot(ts_ct[tb_idx:te_idx],np.abs(dy1_all[taupos[0],tb_idx:te_idx]),label='dpsi/dt')
    plt.xlabel('Time', fontsize=label_fontsize)
    plt.title('derivative against time', fontsize=label_fontsize)
    plt.legend()
    plt.title('derivative against time', fontsize=label_fontsize)
    # plt.tight_layout()
    file_name = f'derivative_N={N},dijtype={dij_type}_etatau={learning_rate_tau}.png'
    plt.savefig(os.path.join('./SNL_Single_figures', file_name), dpi=300)
    plt.show()
    



    #plot tau psi specific point
    plt.plot(ts_ct[tb_idx:tb_idx+200],tauijs[taupos[0],taupos[1],tb_idx:tb_idx+200], label='tau')
    plt.plot(ts_ct[tb_idx:tb_idx+200],np.abs(psis[taupos[0],tb_idx:tb_idx+200]),label='|psi|')
    plt.xlabel('Time', fontsize=label_fontsize)
    plt.legend()
    # plt.tight_layout()
    plt.title('tau and |psi|', fontsize=label_fontsize)
    file_name = f'psitau_N={N},dijtype={dij_type}_etatau={learning_rate_tau}.png'
    plt.savefig(os.path.join('./SNL_Single_figures', file_name), dpi=300)

    plt.show()


    #plot dtauij dt
    # dts = np.diff(ts_ct, prepend=ts_ct[0])
    # plt.plot(ts_ct, dts * dy2_all[taupos[0],taupos[1],:], label='dtau dt')
    # plt.plot(ts_ct, tauijs[taupos[0],taupos[1],:], label='tau')
    # plt.xlabel('Time', fontsize=label_fontsize)
    # plt.title(rf'$\eta dt dtau$', fontsize=label_fontsize)
    # plt.legend()
    # plt.tight_layout()
    # file_name = f'dtdtau_N={N},dijtype={dij_type}_etatau={learning_rate_tau}.png'
    # plt.savefig(os.path.join('./SNL_Single_figures', file_name), dpi=300)
    # plt.show()

    #plot distance
    plt.plot(ts_ct[tb_idx:te_idx], np.abs(psis[taupos[0],tb_idx:te_idx]-psis[taupos[1],tb_idx:te_idx])**2, label='|i-j|^2')
    plt.plot(ts_ct[tb_idx:te_idx], np.abs(psis[taupos[0],tb_idx:te_idx]-psis[taupos[1],tb_idx:te_idx])**2 - dij[taupos[0],taupos[1]]**2, label='|i-j|^2-dij^2')
    plt.plot(ts_ct[tb_idx:te_idx],tauijs[taupos[0],taupos[1],tb_idx:te_idx], label='tauij')
    plt.legend()
    # plt.tight_layout()
    file_name = f'difference_N={N},dijtype={dij_type}_etatau={learning_rate_tau}.png'
    plt.savefig(os.path.join('./SNL_Single_figures', file_name), dpi=300)
    plt.show()




    plt.figure(figsize=(10, 5))
    plt.plot(ts_ct[tb_idx:te_idx], dy1_norms[tb_idx:te_idx], label="‖dy1/dt‖ (psis)")
    plt.plot(ts_ct[tb_idx:te_idx], dy2_norms[tb_idx:te_idx], label="‖dy2/dt‖ (tauijs)")
    # plt.ylim([0, 20 * np.min(dy2_norms)])
    # plt.ylim([0, 500])
    plt.xlabel("Time")
    plt.ylabel("Norm of derivative")
    plt.title("Derivative norms over time")
    plt.legend()
    plt.grid(True)
    plt.show()

#==============================================================================

#%% end matter


end_time = time.time()
excution_time = end_time - start_time

eng_dy=engs_ct[-1]

precision = "0.5f"


print(f'bfn={brute_force_n}, T={T}')
if scipy_global!=0:
    eng_sci_gm=np.round(eng_sci_gm, 6)
    print(f'eng_dy={eng_dy:{precision}},  eng_gm={eng_sci_gm}, eng_bf={eng_brute_force_gd:{precision}}     ')
    # print(f'scipy run time:{np.round(scipy_end_time-scipy_start_time,2)}')
else:
    print(f'eng_dy={eng_dy:{precision}}, eng_bf={eng_brute_force_gd:{precision}}, ratio={(eng_dy-eng_brute_force_gd)/eng_brute_force_gd:{precision}}     ')





print(f'total elapsed time: {np.round(excution_time,2)}')




#plot evolution of points
# if plot_evo_point_flag!=0:
#     animation_point(psis,psi_gd)



# %%
