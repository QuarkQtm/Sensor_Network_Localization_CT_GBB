# -*- coding: utf-8 -*-
import time
start_time = time.time()
import numpy as np
import os
import sys
import secrets

# Add the parent directory to the system path
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(parent_dir)

# Add the parent-parent directory to the system path
grandparent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.append(grandparent_dir)

# Set the file's directory as the working directory
working_dir = os.path.abspath(os.path.dirname(__file__))
os.chdir(working_dir)

from joblib import Parallel, delayed

from fun_common import generate_symmetric_binary_matrix, gen_dij_with_anchor_ram, gen_dij_from_ran_points, gen_dij_imcompat, gen_dij_imcompat_selected

from fun_Compare import fun_ct, fun_gd, gen_eng_numba, multi_start_local_search
from fun_GBB import fun_Rd_const_d_mat, fun_Rd_anneal_d_mat, fun_Rd_anneal_chaos_d_mat, fun_Rd_global_d_mat, fun_Rd_global_chaos_d_mat


#define parameter class to pass onto the funtion
class Parameters:
    def __init__(self, annealing_flag, eta_tau, eta_psi, T, rtol, atol, annel_sin_amp, annel_sin_ct, annel_sin_decay, repeat_flag=0, psi_ancho0=None, psiv0=None, tauij0=None):
        self.annealing_flag = annealing_flag
        self.eta_tau = eta_tau
        self.eta_psi = eta_psi
        self.T = T
        self.annel_sin_amp = annel_sin_amp
        self.annel_sin_ct = annel_sin_ct
        self.annel_sin_decay = annel_sin_decay
        self.rtol = rtol
        self.atol = atol
        #control parameters
        self.repeat_flag = repeat_flag
        self.psi_ancho0 = psi_ancho0
        self.psiv0 = psiv0
        self.tauij0 = tauij0




#%% main function

def main():

    N=35 #total number of vertex
    n_ancho=10

    T = 20

    Nloop=200 #number of ini state for each dij

    Nloopdij=100 #number of dij to be generated

    brute_force_n = 100

    learning_rate_tau=1000

    annealing_flag=4 #1: linear; 2: tanh; 3: sin

    repeat_flag=0

    full_confidence_flag=0 # 0: random wij; 1: all ones wij
    print('\nwij is all ones\n' if full_confidence_flag==1 else '\nwij is random\n', flush=True)


    d_scale=10
    dij_type=0 # 0: random; 1: from points; 2: fully incompatible 3: fractional incompatible
    dij_imcompat_fraction = 10
    print(f"\ndij type: {dij_type}" + (f", dij imcompat fraction: {dij_imcompat_fraction}" if dij_type == 3 else "") + "\n")

    #sin annealing control parameters
    annel_sin_amp=1.2 #fct=1+amp*sin(ct*time+pi/2)*exp(-decay*time/T)
    annel_sin_ct=2
    annel_sin_decay=6
    if annealing_flag == 4:
        print('annealing_flag=4, no T dependence')
        annel_sin_decay=0.75


    # Seeded random number generator
    initial_seed = 68776633896254
    rng = np.random.default_rng(initial_seed)

    print(f"Random seed = {initial_seed}\n")

    kernal_umber=-1

    #warm up Numba
    N_test = N
    _ = gen_eng_numba(np.zeros(N_test, dtype=np.complex128), gen_dij_with_anchor_ram(N_test,np.array([]),1), np.ones((N_test,N_test)))



    eng_ground_storage = np.full(Nloopdij, -1.0)

    eng_dy_noanneal_storage = np.full((Nloopdij, Nloop), -1.0)
    eng_dy_storage = np.full((Nloopdij, Nloop), -1.0)
    eng_gd_storage = np.full((Nloopdij, Nloop), -1.0)
    eng_Rd_const_d_storage = np.full((Nloopdij, Nloop), -1.0)
    eng_Rd_anneal_d_storage = np.full((Nloopdij, Nloop), -1.0)
    eng_Rd_anneal_chaos_d_storage = np.full((Nloopdij, Nloop), -1.0)
    eng_Rd_global_d_storage = np.full((Nloopdij, Nloop), -1.0)
    eng_Rd_global_chaos_d_storage = np.full((Nloopdij, Nloop), -1.0)


    dij_series_storage = np.full((Nloopdij, N, N), -1.0)
    wij_series_storage = np.full((Nloopdij, N, N), -1.0)
    psi_ancho_series_storage = np.full((Nloopdij, n_ancho), -1.0 + 0j, dtype=complex)
    seed_offset_storage = np.full(Nloopdij, -1, dtype=np.int64)


    rtol=1e-3
    atol=1e-6
    print(f"rtol={rtol}, atol={atol}\n")

    #initilize parameter class
    #manually setting eta_psi = 1
    par = Parameters(annealing_flag=annealing_flag, annel_sin_amp=annel_sin_amp, annel_sin_ct=annel_sin_ct, annel_sin_decay=annel_sin_decay, eta_tau=learning_rate_tau, eta_psi = 1, T=T, rtol=rtol, atol=atol)

    par_noanneal = Parameters(annealing_flag=0, annel_sin_amp=0, annel_sin_ct=0, annel_sin_decay=0, eta_tau=learning_rate_tau, eta_psi = 1, T=T, rtol=rtol, atol=atol)

    if repeat_flag!=0:
        print("\nrepeat on")
        loaded_data = np.load(f'dat_dij0_{N}_{n_ancho}_{Nloopdij}.npz')

    for k in range(Nloopdij):

        print(f"dij loop number: {k} of {Nloopdij-1}", flush=True)

        #%%initilize dij, wij and ancho 

        if repeat_flag==0: 

            psi_ancho = psi_ancho = (rng.uniform(0, d_scale, n_ancho) + 1j * rng.uniform(0, d_scale, n_ancho))
            psi_ancho0=psi_ancho

            #generate distance matrix by different methods
            digit=16
            if dij_type==0:
                dij=np.round(gen_dij_with_anchor_ram(N,psi_ancho,d_scale,rng),digit)
            elif dij_type==1:
                dij=gen_dij_from_ran_points(N, psi_ancho, d_scale, rng, digit)
            
            dij0=dij.copy()

            #generate wij
            if full_confidence_flag==0:
                wij=generate_symmetric_binary_matrix(N, n_ancho,rng)
            elif full_confidence_flag==1:
                wij=np.ones((N,N))
            else:
                print('wrong wij type')
                sys.exit(1)

            wij0=wij

            dij_series_storage[k, :, :] = dij
            wij_series_storage[k, :, :] = wij
            psi_ancho_series_storage[k, :] = psi_ancho
        else:
            
            dij0=loaded_data['dij_series_storage'][k]
            wij0=loaded_data['wij_series_storage'][k]
            psi_ancho0=loaded_data['psi_ancho_series_storage'][k]

            dij=dij0.copy()
            wij=wij0.copy()
            psi_ancho=psi_ancho0.copy()


        # evaluate global minimum
        n_free = N - n_ancho
        def objective_function_ancho(x):
            complex_vars = x[:n_free] + 1j * x[n_free:]
            combined_array = np.concatenate((psi_ancho, complex_vars))
            return gen_eng_numba(combined_array, dij, wij)
        
        scale_factor = np.max(dij) if psi_ancho.size == 0 else np.max(np.abs(psi_ancho)) + np.max(dij)  # Adjust this scale factor as needed
        real_bounds = (0, scale_factor)
        imag_bounds = (0, scale_factor)
        bounds = [real_bounds] * n_free + [imag_bounds] * n_free

        result = multi_start_local_search(objective_function_ancho, bounds, n_starts=brute_force_n)

        psi_free = result.x[:n_free] + 1j * result.x[n_free:]
        psi_full = np.concatenate((psi_ancho, psi_free))

        
        E_ground = gen_eng_numba(psi_full, dij, wij)

        eng_ground_storage[k]=E_ground
            
        #%%run the dynamic function parallely
        eng_dy_noanneal = np.empty(Nloop)
        eng_dy = np.empty(Nloop)
        eng_gd = np.empty(Nloop)
        eng_Rd_const_d = np.empty(Nloop)
        eng_Rd_anneal_d = np.empty(Nloop)
        eng_Rd_anneal_chaos_d = np.empty(Nloop)
        eng_Rd_global_d = np.empty(Nloop)
        eng_Rd_global_chaos_d = np.empty(Nloop)
        
        
        def compute_eng(i, seed_offset):
            rng2 = np.random.default_rng(seed_offset + i)  # Use a unique seed for each worker
            # Compute all energy values using the new rng
            eng_dy_noanneal_val, *_ = fun_ct(psi_ancho0, dij, wij, par_noanneal, rng2)
            eng_dy_val, *_ = fun_ct(psi_ancho, dij, wij, par, rng2)
            eng_gd_val = fun_gd(psi_ancho, dij, wij, rng2)
            eng_Rd_const_d_val = fun_Rd_const_d_mat(psi_ancho, dij, wij, rng2, end_time=T)
            eng_Rd_anneal_d_val = fun_Rd_anneal_d_mat(psi_ancho, dij, wij, rng2, end_time=T)
            eng_Rd_anneal_chaos_d_val = fun_Rd_anneal_chaos_d_mat(psi_ancho, dij, wij, rng2, end_time=T)
            eng_Rd_global_d_val = fun_Rd_global_d_mat(psi_ancho, dij, wij, rng2, end_time=T)
            eng_Rd_global_chaos_d_val = fun_Rd_global_chaos_d_mat(psi_ancho, dij, wij, rng2, end_time=T)

            return eng_dy_noanneal_val, eng_dy_val, eng_gd_val, eng_Rd_const_d_val, eng_Rd_anneal_d_val, eng_Rd_anneal_chaos_d_val, eng_Rd_global_d_val, eng_Rd_global_chaos_d_val

        # Seed for RNG (modified by k)
        seed_offset = int(rng.integers(low=1, high=1_000_000)) * (k+1)
        seed_offset_storage[k] = seed_offset

        # Use Parallel to run the loop in parallel
        results = Parallel(n_jobs=kernal_umber, backend='loky')(delayed(compute_eng)(i, seed_offset) for i in range(Nloop))

        for i, (eng_dy_noanneal_val, eng_dy_val, eng_gd_val, eng_Rd_const_d_val, eng_Rd_anneal_d_val,eng_Rd_anneal_chaos_d_val,eng_Rd_global_d_val,eng_Rd_global_chaos_d_val) in enumerate(results):
            eng_dy_noanneal[i] = eng_dy_noanneal_val
            eng_dy[i] = eng_dy_val
            eng_gd[i] = eng_gd_val
            eng_Rd_const_d[i] = eng_Rd_const_d_val
            eng_Rd_anneal_d[i] = eng_Rd_anneal_d_val
            eng_Rd_anneal_chaos_d[i] = eng_Rd_anneal_chaos_d_val
            eng_Rd_global_d[i] = eng_Rd_global_d_val
            eng_Rd_global_chaos_d[i] = eng_Rd_global_chaos_d_val



        # store data
        eng_dy_noanneal_storage[k, :] = eng_dy_noanneal
        eng_dy_storage[k, :] = eng_dy
        eng_gd_storage[k, :] = eng_gd
        eng_Rd_const_d_storage[k, :] = eng_Rd_const_d
        eng_Rd_anneal_d_storage[k, :] = eng_Rd_anneal_d
        eng_Rd_anneal_chaos_d_storage[k, :] = eng_Rd_anneal_chaos_d
        eng_Rd_global_d_storage[k, :] = eng_Rd_global_d
        eng_Rd_global_chaos_d_storage[k, :] = eng_Rd_global_chaos_d
        

        

        #forloop Loopdij finish




    #%% save data

    # get the exponent of rtol and atol
    rtol_exp = int(np.floor(np.log10(rtol)))
    atol_exp = int(np.floor(np.log10(atol)))

    file_suffix_chars = [secrets.choice('abcdefghijklmnopqrstuvwxyz'), secrets.choice('0123456789'), secrets.choice('abcdefghijklmnopqrstuvwxyz0123456789')]
    secrets.SystemRandom().shuffle(file_suffix_chars)
    file_suffix = ''.join(file_suffix_chars)

    # Generate the file name
    file_name = f"dat_T={T}_N={N}_n_a={n_ancho}_sd={d_scale}_dijtype={dij_type}_"
    if dij_type==3:
        file_name += f"dijfrac={dij_imcompat_fraction}_"
    if full_confidence_flag==1:
        file_name += f"wij=1_"
    
    file_name += f"anl={annealing_flag}_eta_tau={learning_rate_tau}_rp={Nloop}_Ndij={Nloopdij}_rtol={rtol_exp}_atol={atol_exp}_bfN={brute_force_n}_RK4_{file_suffix}"
    dij_file_name = f'dat_dij0_{N}_dijtype={dij_type}_wijtype={full_confidence_flag}_{n_ancho}_{Nloopdij}_{file_suffix}.npz'

  
    # Bundle all the variables into a dictionary
    data_to_save = {
        'eng_dy_noanneal_storage': eng_dy_noanneal_storage,
        'eng_dy_storage': eng_dy_storage,
        'eng_gd_storage': eng_gd_storage,
        'eng_Rd_const_d_storage': eng_Rd_const_d_storage,
        'eng_Rd_anneal_d_storage': eng_Rd_anneal_d_storage,
        'eng_Rd_anneal_chaos_d_storage': eng_Rd_anneal_chaos_d_storage,
        'eng_Rd_global_d_storage': eng_Rd_global_d_storage,
        'eng_Rd_global_chaos_d_storage': eng_Rd_global_chaos_d_storage,
        'eng_ground_storage': eng_ground_storage, 
        'N': N,
        'n_ancho': n_ancho,
        'd_scale': d_scale,
        'dij_type': dij_type,
        'dij_imcompat_fraction': dij_imcompat_fraction,
        'annealing_flag': annealing_flag,
        'annel_sin_amp': annel_sin_amp,
        'annel_sin_ct': annel_sin_ct,
        'annel_sin_decay': annel_sin_decay,
        'Nloop': Nloop,
        'Nloopdij': Nloopdij,
        'learning_rate_tau': learning_rate_tau,
        'file_name': file_name,
        'dij_file_name': dij_file_name,
        'file_suffix': file_suffix,
        'seed': initial_seed,
        'seed_offset_storage': seed_offset_storage,
        'worker_seed_rule': 'seed_offset_storage[k] + i',
        'dij_series_storage': dij_series_storage,
        'wij_series_storage': wij_series_storage,
        'psi_ancho_series_storage': psi_ancho_series_storage,
        'rtol': rtol,
        'atol': atol,
        'brute_force_n': brute_force_n,
    }


    np.savez_compressed(file_name, **data_to_save)

    #store dij and wij into a file
    if repeat_flag==0:
        np.savez(dij_file_name, dij_series_storage=dij_series_storage, wij_series_storage=wij_series_storage, psi_ancho_series_storage=psi_ancho_series_storage, seed=initial_seed, seed_offset_storage=seed_offset_storage, file_suffix=file_suffix)
    

    # End timing
    end_time = time.time()
    execution_time = end_time - start_time
    print(f'Elapsed time: {execution_time}')

    #end of main()
    

# Ensures this block runs only if the script is executed directly
if __name__ == '__main__':
    main()



