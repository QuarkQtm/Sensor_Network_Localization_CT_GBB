# -*- coding: utf-8 -*-
"""
Created on Tue Sep 17 10:49:09 2024

@author: Gyaol
"""

import time
import numpy as np
import matplotlib.pyplot as plt

from scipy.optimize import differential_evolution, minimize, minimize_scalar
from scipy.integrate import solve_ivp
from joblib import Parallel, delayed

from numba import njit

import os

from functools import partial

from fun_common import gen_symme_matrix_with_anchor, gen_eng, generate_symmetric_binary_matrix, gen_dij_with_anchor_ram, gen_random_real_symmetric_matrix, RICHARD_DEFAULT_ANNEAL_TIME, RICHARD_DEFAULT_ANGULAR_FREQ

# Richard defaults are defined in fun_common.py: t_anneal=15.0 and omega=pi/9.

def fun_dy(psi_ancho,dij,wij, Par, rng=None):


    annealing=Par.annealing
    eta_tau=Par.eta_tau
    T=Par.T
    nt=Par.nt
    annel_lin_ct=Par.annel_lin_ct
    annel_tanh_ct=Par.annel_tanh_ct
    annel_sin_amp=Par.annel_sin_amp
    annel_sin_ct=Par.annel_sin_ct
    annel_sin_decay=Par.annel_sin_decay
    
    N=len(dij)
    n_ancho=len(psi_ancho)
    
    n=N-n_ancho
    
    ts=np.linspace(0, T, nt)
    dt=ts[1]-ts[0]
    
    dij0=dij
    
    A = np.max(dij) if psi_ancho.size == 0 else np.max(np.abs(psi_ancho)) + np.max(dij)

    if rng is None:
        rng = np.random.default_rng()  # Create a new generator if not provided


    psitemp= A*rng.random(n) *np.exp(1j*rng.random(n)*2*np.pi)    
    
    tauij=gen_symme_matrix_with_anchor(N, psi_ancho)
    tauij[:n_ancho, :n_ancho] = 0
    
    
    for it , time_tmp in enumerate(ts): #update in time
    
        if annealing ==1:
            #linear
            fct=annel_lin_ct*time_tmp/T
            if fct>1:
                fct=1
        elif annealing ==2:
            fct=np.tanh(time_tmp*annel_tanh_ct/T)#5.3 99% T/2; 2.67 (3/4)T; 7.94 (1/3)T; 10.58 (1/4)T; 13.23 (1/5)T
            if fct>0.995:
                fct=1
        elif annealing ==3:
            fct=1 + annel_sin_amp*np.sin(annel_sin_ct*time_tmp+np.pi/2)*np.exp(-(annel_sin_decay / T)*time_tmp)
            if np.exp(-(annel_sin_decay / T)*time_tmp)<0.01 and np.abs(fct-1)<0.005:
                fct=1
            
        if annealing!=0:
            dij=dij0*fct 
                
        psi_combine=np.concatenate((psi_ancho, psitemp)) # length N
        
        difference_matrix = psi_combine[:, np.newaxis] - psi_combine[np.newaxis, :]
        difference_modulus_square=np.abs(difference_matrix)**2
        
        
        #update tauij   #different step size
        tauij=tauij+eta_tau*dt*( np.sqrt(wij)* (difference_modulus_square  - dij**2) -0.5*(tauij) ) #element-wise operation
        tauij[:n_ancho, :n_ancho] = 0 #set anchor tau as zeros
        
        
        
        #update psi
        psi_combine=psi_combine+dt* ( -np.sum(tauij, axis=0)*psi_combine  + tauij @ psi_combine )
        
        psitemp=psi_combine[-n:].copy()
        
        
        #save energy for the last step
        if it==nt-1:
            psi_combine=np.concatenate((psi_ancho, psitemp))
            
            eng_s_dy=gen_eng(psi_combine,dij0,wij) #always use dij0 to calculate energy
            
            return eng_s_dy
        

def fun_dy_size(N, T, nt, n_ancho, Par):



    annealing=Par.annealing
    eta_tau=Par.eta_tau
    annel_lin_ct=Par.annel_lin_ct
    annel_tanh_ct=Par.annel_tanh_ct
    annel_sin_amp=Par.annel_sin_amp
    annel_sin_ct=Par.annel_sin_ct
    annel_sin_decay=Par.annel_sin_decay
    dscale=Par.dscale


    n=N-n_ancho
    
    ts=np.linspace(0, T, nt)
    dt=ts[1]-ts[0]


    #initilize psi_ancho, dij, wij

    psi_ancho=(np.random.rand(n_ancho)+1j*np.random.rand(n_ancho) )*dscale
    
    
    dij=np.round(gen_dij_with_anchor_ram(N,psi_ancho,dscale),2)
    

    # Find the largest eigenvalue
    # largest_dij_eigenvalue = np.max(np.abs(np.linalg.eigvals(dij)))

    # normalize dij and psi_ancho by the largest eigenvalue
    # dij=dij/largest_dij_eigenvalue
    dij0=dij.copy()

    # psi_ancho=psi_ancho/largest_dij_eigenvalue
    psi_ancho0=psi_ancho.copy()

    
    wij=generate_symmetric_binary_matrix(N, n_ancho)
    wij0=wij.copy()
    
    A = np.max(dij) #if psi_ancho.size == 0 else np.max(np.abs(psi_ancho)) + np.max(dij)
    psitemp= A*np.random.rand(n) *np.exp(1j*np.random.rand(n)*2*np.pi)    
    psiv0=psitemp.copy()
    
    psi_combine0=np.concatenate((psi_ancho, psitemp))
    # tauij=gen_tauij(psi_combine0,dij,wij)
    tauij=gen_symme_matrix_with_anchor(N, psi_ancho)
    tauij[:n_ancho, :n_ancho] = 0
    tauij0=tauij.copy()





    #dynamic preparation
    
    
    
    dij0=dij
    
    A = np.max(dij) if psi_ancho.size == 0 else np.max(np.abs(psi_ancho)) + np.max(dij)
    psitemp= A*np.random.rand(n) *np.exp(1j*np.random.rand(n)*2*np.pi)    
    
    tauij=gen_symme_matrix_with_anchor(N, psi_ancho)
    tauij[:n_ancho, :n_ancho] = 0
    
    eng_s=np.zeros(nt)
    
    for it , time_tmp in enumerate(ts): #update in time
    
        if annealing ==1:
            #linear
            fct=annel_lin_ct*time_tmp/T
            if fct>1:
                fct=1
        elif annealing ==2:
            fct=np.tanh(time_tmp*annel_tanh_ct/T)#5.3 99% T/2; 2.67 (3/4)T; 7.94 (1/3)T; 10.58 (1/4)T; 13.23 (1/5)T
            if fct>0.995:
                fct=1
        elif annealing ==3:
            fct=1 + annel_sin_amp*np.sin(annel_sin_ct*time_tmp+np.pi/2)*np.exp(-(annel_sin_decay / T)*time_tmp)
            if np.exp(-(annel_sin_decay / T)*time_tmp)<0.01 and np.abs(fct-1)<0.005:
                fct=1
            
        if annealing!=0:
            dij=dij0*fct 
                
        psi_combine=np.concatenate((psi_ancho, psitemp)) # length N
        
        difference_matrix = psi_combine[:, np.newaxis] - psi_combine[np.newaxis, :]
        difference_modulus_square=np.abs(difference_matrix)**2
        
        eng_s[it]=gen_eng(psi_combine,dij0,wij)

        #update tauij   #different step size
        tauij=tauij+eta_tau*dt*( np.sqrt(wij)* (difference_modulus_square  - dij**2) -0.5*(tauij) ) #element-wise operation
        tauij[:n_ancho, :n_ancho] = 0 #set anchor tau as zeros
        
       
        
        #update psi
        psi_combine=psi_combine+dt* ( -np.sum(tauij, axis=0)*psi_combine  + tauij @ psi_combine )
        
        psitemp=psi_combine[-n:].copy()
        
        
        #save energy for the last step
        if it==nt-1:
            psi_combine=np.concatenate((psi_ancho, psitemp))
            
            eng_s[it]=gen_eng(psi_combine,dij0,wij) #always use dij0 to calculate energy


    return eng_s


def _complex_to_xy(psi_input):
    psi_input = np.asarray(psi_input, dtype=np.complex128)
    if psi_input.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    return np.column_stack((psi_input.real, psi_input.imag))


def _xy_to_complex(xy_input):
    xy_input = np.asarray(xy_input, dtype=np.float64)
    if xy_input.size == 0:
        return np.empty(0, dtype=np.complex128)
    return xy_input[:, 0] + 1j * xy_input[:, 1]


def _pairwise_distance_xy(xy_input):
    diff = xy_input[:, np.newaxis, :] - xy_input[np.newaxis, :, :]
    return np.sqrt(np.sum(diff * diff, axis=2))


def _random_free_xy(n_free, psi_ancho, dij, rng):
    if n_free == 0:
        return np.empty((0, 2), dtype=np.float64)

    max_dij = float(np.max(dij)) if np.size(dij) > 0 else 1.0
    max_dij = max(max_dij, 1.0)

    if len(psi_ancho) > 0:
        anchor_xy = _complex_to_xy(psi_ancho)
        lower = anchor_xy.min(axis=0) - max_dij
        upper = anchor_xy.max(axis=0) + max_dij
    else:
        lower = np.array([0.0, 0.0], dtype=np.float64)
        upper = np.array([max_dij, max_dij], dtype=np.float64)

    span = np.maximum(upper - lower, max_dij)
    return lower + rng.random((n_free, 2)) * span


def _prepare_weight_matrix(wij):
    weights = np.array(wij, dtype=np.float64, copy=True)
    weights = 0.5 * (weights + weights.T)
    np.fill_diagonal(weights, 0.0)
    return weights


def gen_raw_stress(psi_input, dij_input, wij_input):
    """
    Weighted raw stress used by metric SMACOF:
        sum_ij w_ij (||x_i-x_j|| - d_ij)^2 / 2
    """
    xy_input = _complex_to_xy(psi_input)
    distances = _pairwise_distance_xy(xy_input)
    weights = _prepare_weight_matrix(wij_input)
    return 0.5 * np.sum(weights * (distances - dij_input) ** 2)


def _fun_smacof_single(psi_ancho, dij, wij, rng, max_iter=300, tol=1e-6):
    """
    Weighted SMACOF with fixed anchors.

    This routine minimizes the weighted raw stress
        sum_ij w_ij (||x_i-x_j|| - d_ij)^2
    while keeping the anchor coordinates fixed.
    """
    psi_ancho = np.asarray(psi_ancho, dtype=np.complex128)
    dij = np.asarray(dij, dtype=np.float64)

    n_total = len(dij)
    n_ancho = len(psi_ancho)
    n_free = n_total - n_ancho

    if n_free == 0:
        return psi_ancho.copy(), gen_raw_stress(psi_ancho, dij, wij), 0

    weights = _prepare_weight_matrix(wij)
    anchor_xy = _complex_to_xy(psi_ancho)
    free_xy = _random_free_xy(n_free, psi_ancho, dij, rng)

    xy = np.vstack((anchor_xy, free_xy))

    laplacian = -weights.copy()
    np.fill_diagonal(laplacian, weights.sum(axis=1))

    lap_ff = laplacian[n_ancho:, n_ancho:]
    lap_fa = laplacian[n_ancho:, :n_ancho]

    ridge_scale = np.max(np.diag(lap_ff)) if lap_ff.size > 0 else 1.0
    ridge = max(1e-10 * max(ridge_scale, 1.0), 1e-12)
    lap_ff_reg = lap_ff + ridge * np.eye(n_free)

    old_stress = np.inf

    for it in range(max_iter):
        dist = _pairwise_distance_xy(xy)
        dist_safe = np.maximum(dist, 1e-12)

        ratio = np.zeros_like(weights)
        mask = weights > 0
        ratio[mask] = weights[mask] * dij[mask] / dist_safe[mask]

        bmat = -ratio
        np.fill_diagonal(bmat, -bmat.sum(axis=1))

        rhs = (bmat @ xy)[n_ancho:, :]
        if n_ancho > 0:
            rhs = rhs - lap_fa @ anchor_xy

        try:
            xy[n_ancho:, :] = np.linalg.solve(lap_ff_reg, rhs)
        except np.linalg.LinAlgError:
            xy[n_ancho:, :] = np.linalg.lstsq(lap_ff_reg, rhs, rcond=None)[0]

        dist = _pairwise_distance_xy(xy)
        stress = 0.5 * np.sum(weights * (dist - dij) ** 2)

        if old_stress < np.inf and np.abs(old_stress - stress) <= tol * max(old_stress, 1.0):
            break

        old_stress = stress

    psi_out = _xy_to_complex(xy)
    return psi_out, stress, it + 1


def fun_smacof(psi_ancho, dij, wij, rng=None, n_init=1, max_iter=300, tol=1e-6, return_psi=False):
    """
    Anchored weighted SMACOF baseline.

    The optimization target and returned score are both weighted raw stress.
    """
    if rng is None:
        rng = np.random.default_rng()

    n_init = max(1, int(n_init))
    best_psi = None
    best_stress = np.inf

    for _ in range(n_init):
        psi_tmp, stress_tmp, _ = _fun_smacof_single(psi_ancho, dij, wij, rng, max_iter=max_iter, tol=tol)

        if stress_tmp < best_stress:
            best_stress = stress_tmp
            best_psi = psi_tmp.copy()

    if return_psi:
        return best_stress, best_psi
    return best_stress


def fun_gd_rawstress(psi_ancho, dij, wij, rng=None, method='L-BFGS-B', maxiter=5000, return_psi=False, return_raw_stress=False):
    """
    Gradient descent baseline for the weighted raw stress optimized by SMACOF.

    The return value defaults to raw stress.
    """
    psi_ancho = np.asarray(psi_ancho, dtype=np.complex128)
    dij = np.asarray(dij, dtype=np.float64)

    n_total = len(dij)
    n_ancho = len(psi_ancho)
    n_free = n_total - n_ancho

    if rng is None:
        rng = np.random.default_rng()

    if n_free == 0:
        psi_full = psi_ancho.copy()
        raw_stress_val = gen_raw_stress(psi_full, dij, wij)
        outputs = [raw_stress_val]
        if return_psi:
            outputs.append(psi_full)
        if return_raw_stress:
            outputs.append(raw_stress_val)
        return tuple(outputs) if len(outputs) > 1 else outputs[0]

    xy0 = _random_free_xy(n_free, psi_ancho, dij, rng)
    x0 = xy0.ravel()

    def objective_function_rawstress(x):
        free_xy = x.reshape(n_free, 2)
        psi_full = np.concatenate((psi_ancho, _xy_to_complex(free_xy)))
        return gen_raw_stress(psi_full, dij, wij)

    result = minimize(
        objective_function_rawstress,
        x0,
        method=method,
        options={'maxiter': maxiter, 'maxfun': maxiter}
    )

    free_xy = result.x.reshape(n_free, 2)
    psi_full = np.concatenate((psi_ancho, _xy_to_complex(free_xy)))
    raw_stress_val = gen_raw_stress(psi_full, dij, wij)

    outputs = [raw_stress_val]
    if return_psi:
        outputs.append(psi_full)
    if return_raw_stress:
        outputs.append(raw_stress_val)

    return tuple(outputs) if len(outputs) > 1 else outputs[0]


def _minimize_single_coordinate_sstress(current_value, centers, offsets, weights):
    """
    Minimize
        sum_j w_j * (((x - a_j)^2 + c_j)^2)
    exactly by solving the cubic first-order condition.
    """
    weight_sum = np.sum(weights)
    if weight_sum <= 0:
        return current_value

    coef3 = weight_sum
    coef2 = -3.0 * np.sum(weights * centers)
    coef1 = np.sum(weights * (3.0 * centers ** 2 + offsets))
    coef0 = -np.sum(weights * (centers ** 3 + offsets * centers))

    roots = np.roots([coef3, coef2, coef1, coef0])

    candidates = [float(current_value)]
    for root in roots:
        if np.abs(root.imag) <= 1e-10 * max(1.0, np.abs(root.real)):
            candidates.append(float(root.real))

    def one_dim_objective(x_value):
        return np.sum(weights * (((x_value - centers) ** 2 + offsets) ** 2))

    values = np.array(candidates, dtype=np.float64)
    scores = np.array([one_dim_objective(val) for val in values], dtype=np.float64)

    return values[np.argmin(scores)]


def _minimize_single_coordinate_rawstress(current_value, centers, other_coord_diffs, target_distances, weights):
    """
    Minimize the one-coordinate raw-stress contribution for one point.
    """
    if np.sum(weights) <= 0:
        return current_value

    max_target = max(float(np.max(target_distances)), 1.0)
    low = min(float(np.min(centers)), float(current_value)) - 2.0 * max_target
    high = max(float(np.max(centers)), float(current_value)) + 2.0 * max_target

    def one_dim_objective(x_value):
        distances = np.sqrt((x_value - centers) ** 2 + other_coord_diffs ** 2)
        return np.sum(weights * (distances - target_distances) ** 2)

    current_score = one_dim_objective(current_value)
    result = minimize_scalar(
        one_dim_objective,
        bounds=(low, high),
        method='bounded',
        options={'xatol': 1e-10}
    )

    if result.success and result.fun <= current_score:
        return float(result.x)

    return current_value


def _fun_alt_descent_single(psi_ancho, dij, wij, rng, max_sweeps=200, tol=1e-9):
    """
    Alternating descent on the weighted raw-stress objective.

    Each step updates one coordinate of one free point while keeping all other
    coordinates fixed, so this baseline optimizes the same objective as SMACOF.
    """
    psi_ancho = np.asarray(psi_ancho, dtype=np.complex128)
    dij = np.asarray(dij, dtype=np.float64)

    n_total = len(dij)
    n_ancho = len(psi_ancho)
    n_free = n_total - n_ancho

    if n_free == 0:
        return psi_ancho.copy(), gen_raw_stress(psi_ancho, dij, wij), 0

    weights = _prepare_weight_matrix(wij)
    anchor_xy = _complex_to_xy(psi_ancho)
    free_xy = _random_free_xy(n_free, psi_ancho, dij, rng)
    xy = np.vstack((anchor_xy, free_xy))

    psi_now = _xy_to_complex(xy)
    stress_old = gen_raw_stress(psi_now, dij, wij)

    for sweep in range(max_sweeps):
        for i_free in range(n_free):
            i_global = n_ancho + i_free

            neighbor_mask = weights[i_global] > 0
            neighbor_mask[i_global] = False

            if not np.any(neighbor_mask):
                continue

            neighbor_idx = np.where(neighbor_mask)[0]
            local_weights = weights[i_global, neighbor_idx]

            for dim in range(2):
                other_dim = 1 - dim
                centers = xy[neighbor_idx, dim]
                other_coord_diffs = xy[i_global, other_dim] - xy[neighbor_idx, other_dim]
                target_distances = dij[i_global, neighbor_idx]

                xy[i_global, dim] = _minimize_single_coordinate_rawstress(
                    xy[i_global, dim],
                    centers,
                    other_coord_diffs,
                    target_distances,
                    local_weights
                )

        psi_now = _xy_to_complex(xy)
        stress_new = gen_raw_stress(psi_now, dij, wij)

        if np.abs(stress_old - stress_new) <= tol * max(stress_old, 1.0):
            stress_old = stress_new
            break

        stress_old = stress_new

    return psi_now, stress_old, sweep + 1


def fun_alt_descent(psi_ancho, dij, wij, rng=None, n_init=1, max_sweeps=200, tol=1e-9, return_psi=False):
    """
    Alternating descent baseline for weighted raw stress.
    """
    if rng is None:
        rng = np.random.default_rng()

    n_init = max(1, int(n_init))
    best_psi = None
    best_stress = np.inf

    for _ in range(n_init):
        psi_tmp, stress_tmp, _ = _fun_alt_descent_single(
            psi_ancho,
            dij,
            wij,
            rng,
            max_sweeps=max_sweeps,
            tol=tol
        )

        if stress_tmp < best_stress:
            best_stress = stress_tmp
            best_psi = psi_tmp.copy()

    if return_psi:
        return best_stress, best_psi
    return best_stress


def fun_gd(psi_ancho,dij,wij, rng=None):

    N=len(dij)
    n_ancho=len(psi_ancho)
    
    n=N-n_ancho

    # Define the objective function
    def objective_function_ancho(x):
        #complex_vars = x[:n] *np.exp( 1j * x[n:])  # First n for real, last n for phase
        complex_vars = x[:n] +1j*x[n:]
        
        combined_array = np.concatenate((psi_ancho, complex_vars))
        eng_tmp=gen_eng(combined_array,dij,wij)
            
        return eng_tmp
    
    if rng is None:
        rng = np.random.default_rng(12345)
    
    initial_guess = rng.uniform(-10,10,2 * n)  # Example initial guess
    # Choose an optimization method that supports bounds
    method = 'L-BFGS-B'  # or 'TNC' or 'SLSQP'
    
    result = minimize(objective_function_ancho, initial_guess, method=method) # local minimum
    # print('scipy local minimum enabled')
    psitemp_sci_gd = result.x[:n] +1j*result.x[n:]
    eng_sci_gd=gen_eng(np.concatenate((psi_ancho, psitemp_sci_gd)),dij,wij)
    
    return eng_sci_gd


#===================================
# objective energy function for gourbi optimizer
# def fun_eng_obj(psi_free, psi_ancho, dij, wij):
        
#     combined_array = np.concatenate((psi_ancho, psi_free))
#     eng_tmp=gen_eng(combined_array,dij,wij)
            
#     return eng_tmp

#========================

#============================================================
# find the global minimum energy using differential evolution
#============================================================
def fun_gm(psi_ancho,dij,wij):
    N=len(dij)
    n_ancho=len(psi_ancho)
    
    n=N-n_ancho

    # Define the objective function
    def objective_function_ancho(x):
        #complex_vars = x[:n] *np.exp( 1j * x[n:])  # First n for real, last n for phase
        complex_vars = x[:n] +1j*x[n:]
        
        combined_array = np.concatenate((psi_ancho, complex_vars))
        eng_tmp=gen_eng(combined_array,dij,wij)
            
        return eng_tmp
    
    # Define separate bounds for real and imaginary parts
    real_bounds = (-100, 100)  # Bounds for the real part
    imag_bounds = (-100, 100)  # Bounds for the imaginary part

    # Construct the bounds for the entire variable set
    bounds = [real_bounds] * n + [imag_bounds] * n

    def cal_global_eng(strategy_input):
        result_gm = differential_evolution(objective_function_ancho,bounds,strategy=strategy_input) # global minimum
        psitemp_sci_gm = result_gm.x[:n] +1j*result_gm.x[n:]
        eng_sci_gm=gen_eng(np.concatenate((psi_ancho, psitemp_sci_gm)),dij,wij)
        return eng_sci_gm
    
    
    eng_best1bin = cal_global_eng('best1bin') 
    eng_best1exp = cal_global_eng('best1exp')
    eng_rand1exp = cal_global_eng('rand1exp')
    eng_rand2bin = cal_global_eng('rand2bin')

    min_energy = np.min([eng_best1bin, eng_best1exp, eng_rand1exp, eng_rand2bin])
    
    return min_energy


def fun_gm_one_strategy(psi_ancho, dij, wij, strategy_name, rng=None):
    N = len(dij)
    n_ancho = len(psi_ancho)
    n = N - n_ancho
    
    # If rng is None, generate a new one
    if rng is None:
        rng = np.random.default_rng()
    
    # Define the objective function
    def objective_function_ancho(x):
        complex_vars = x[:n] + 1j * x[n:]
        
        combined_array = np.concatenate((psi_ancho, complex_vars))
        eng_tmp = gen_eng(combined_array, dij, wij)
        
        return eng_tmp
    
    # Define separate bounds for real and imaginary parts
    A = np.max(dij) if psi_ancho.size == 0 else np.max(np.abs(psi_ancho)) + np.max(dij)
    range_val = 50 * A  # Adjust this factor as needed
    real_bounds = (-range_val, range_val)  # Bounds for the real part
    imag_bounds = (-range_val, range_val)  # Bounds for the imaginary part

    # Construct the bounds for the entire variable set
    bounds = [real_bounds] * n + [imag_bounds] * n

    def cal_global_eng(strategy_input):
        result_gm = differential_evolution(objective_function_ancho, bounds, strategy=strategy_input, rng=rng)  # global minimum
        psitemp_sci_gm = result_gm.x[:n] + 1j * result_gm.x[n:]
        eng_sci_gm = gen_eng(np.concatenate((psi_ancho, psitemp_sci_gm)), dij, wij)
        return eng_sci_gm
    
    eng_glo = cal_global_eng(strategy_name)
    
    return eng_glo


#========================================
# This function is used to compute the global minimum energy parallely
# each cpu trying different strategy.
# Define the strategies list
strategies = [
    'best1bin', 'best1exp', 'rand1bin', 'rand1exp', 'rand2bin',
    'rand2exp', 'randtobest1bin', 'randtobest1exp', 'currenttobest1bin', 
    'currenttobest1exp', 'best2exp', 'best2bin'
]

def fun_comp_glo_min(psi_ancho, dij, wij, cpu_number, rng=None):
    """
    Function to evaluate the global minimum energy using parallelization and return the minimum energy.

    Each parallel task receives an independent RNG.
    
    Returns:
    - The minimum energy found across the different strategies.
    """
    # If rng is None, generate a new random number generator
    if rng is None:
        rng = np.random.default_rng()

    # Function to compute global minimum for each strategy with independent RNG
    def compute_gm(strategy_input, independent_rng):
        """ Wrapper for calling fun_gm_one_strategy with a strategy and its own RNG. """
        return fun_gm_one_strategy(psi_ancho, dij, wij, strategy_input, independent_rng)

    # If there are more CPUs than strategies, use all strategies, otherwise select a few
    if cpu_number >= len(strategies):
        chosen_strategies = strategies
    else:
        # Always include 'best1bin' and pick other strategies randomly
        chosen_strategies = ['best1bin'] + rng.choice(
            [s for s in strategies if s != 'best1bin'], cpu_number - 1, replace=False).tolist()

    # Generate independent RNGs for each strategy
    # Using integer seeds derived from the master RNG
    seeds = rng.integers(0, 2**32 - 1, size=len(chosen_strategies), dtype=np.uint32)
    rng_list = [np.random.default_rng(seed) for seed in seeds]

    # Parallel execution of the strategies with their own RNGs
    eng_gm_single = min(Parallel(n_jobs=cpu_number, backend="loky")(
        delayed(compute_gm)(strategy, strategy_rng)
        for strategy, strategy_rng in zip(chosen_strategies, rng_list)
    ))

    return eng_gm_single

#========================================

#calculate success rate
# def fun_suc_rat(eng_dat, eng_ground, tolent_ratio):
#     totalN = len(eng_dat)
#     diff = np.abs(eng_dat - eng_ground)
#     tolent = np.abs(tolent_ratio * eng_ground)  # Scale tolerance relative to |eng_ground|
#     suc = np.sum(diff <= tolent)
#     suc_rate = suc / totalN
#     return suc_rate


def fun_suc_rat(eng_dat, eng_ground, tolent_ratio):
    totalN = len(eng_dat)
    tolent = np.abs(tolent_ratio * eng_ground)  # Tolerance relative to |ground|
    
    # Success if data is less than or equal to ground,
    # or if overshoot is within tolerance
    suc = np.sum((eng_dat <= eng_ground) | ((eng_dat > eng_ground) & ((eng_dat - eng_ground) <= tolent)))
    
    suc_rate = suc / totalN
    return suc_rate


#==========================================================
# generate the energy and brute force ground state by Numba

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


# brute force local search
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



#=========================================================
# using scipy IVP solver to solve the ODE
#=========================================================


def pairwise_difference(psi):
    return psi[:, np.newaxis] - psi[np.newaxis, :]


def pair_diff_mod_square(psi):
    difference_matrix = pairwise_difference(psi)
    return np.abs(difference_matrix)**2


def combine_to_1D(tauij_ini, psi_ini):
    # Flatten tauij_ini (N x N matrix) into a 1D array
    tauij_flat = tauij_ini.flatten()
    
    # Concatenate the flattened tauij_ini with psi_ini (already 1D)
    combined_array = np.concatenate([tauij_flat, psi_ini])
    
    return combined_array


def gen_Phi(psi_input, tauij_input, dij_input, wij_input):

    difference_modulus_square=pair_diff_mod_square(psi_input)

    return 0.5*np.sum(np.sqrt(wij_input) *tauij_input * (difference_modulus_square  - dij_input**2))-(1/8)*np.sum(tauij_input**2)



#==========================================
# define the annealing function
def fun_anneal_sin_global(t, T, annel_sin_amp, annel_sin_ct, annel_sin_decay):
    
    fct=1 + annel_sin_amp*np.sin(annel_sin_ct*t+np.pi/2)*np.exp(-(annel_sin_decay / T)*t)

    if np.exp(-(annel_sin_decay / T)*t)<0.01 and np.abs(fct-1)<0.005:
        fct=1
    
    return fct


def fun_anneal_sin_global_no_T(t, annel_sin_amp, annel_sin_ct, annel_sin_decay):
    
    fct=1 + annel_sin_amp*np.sin(annel_sin_ct*t+np.pi/2)*np.exp(-(annel_sin_decay)*t)

    if np.exp(-(annel_sin_decay)*t)<0.01 and np.abs(fct-1)<0.005:
        fct=1
    
    return fct




#=========================================================
# dynamic equations
def eq_ct(t, y, dij0, wij, n_ancho, eta_vec, fun_anneal):
    # y is flattened tau (N x N matrix) and psi (N vector)

    dij = dij0 * fun_anneal(t)
     
    N=len(dij)

    res=np.zeros_like(y, dtype=np.complex128)

    tau_flat = y[:N*N]
    psi_combine = y[N*N:]
    
    tauij = tau_flat.reshape((N, N))

    eta_tau=eta_vec[0]
    eta_psi=eta_vec[1]

    difference_modulus_square=pair_diff_mod_square(psi_combine)

    f1 = eta_tau * ( np.sqrt(wij)* (difference_modulus_square  - dij**2) - 0.5*(tauij) )
    
    f2 = eta_psi * (  -np.sum(np.sqrt(wij) * tauij, axis=1)*psi_combine  + (np.sqrt(wij) * tauij) @ psi_combine  )

    # set the anchor derivative to zero
    f2[:n_ancho] = 0

    res[:N*N] = f1.flatten()
    res[N*N:] = f2

    return res

#===

def eq_ct_delay(t, y, dij0, wij, n_ancho, eta_vec, fun_anneal, delay_flag, delay_time, dt=None):
    # y is flattened tau (N x N matrix) and psi (N vector)

    dij = dij0 * fun_anneal(t)
     
    N=len(dij)

    res=np.zeros_like(y)

    tau_flat = y[:N*N]
    psi_combine = y[N*N:]
    
    tauij = tau_flat.reshape((N, N))

    eta_tau=eta_vec[0]
    eta_psi=eta_vec[1]

    difference_modulus_square=pair_diff_mod_square(psi_combine)

    # set delay update for tauij
    modulus_tol=1e-6

    if delay_flag == 1:

        if abs((t % delay_time)) < modulus_tol:
            f1 = eta_tau * ( np.sqrt(wij)* (difference_modulus_square  - dij**2) - 0.5*(tauij) )
        else:
            f1 = np.zeros_like(wij)
       
        f2 = eta_psi * (  -np.sum(np.sqrt(wij) * tauij, axis=1)*psi_combine  + (np.sqrt(wij) * tauij) @ psi_combine  )
    
    elif delay_flag == 2:
        f1 = eta_tau * ( np.sqrt(wij)* (difference_modulus_square  - dij**2) - 0.5*(tauij) )

        if abs((t % delay_time)) < modulus_tol:
            f2 = eta_psi * (  -np.sum(np.sqrt(wij) * tauij, axis=1)*psi_combine  + (np.sqrt(wij) * tauij) @ psi_combine  )
        else:  
            f2 = np.zeros_like(psi_combine)
    
    else:
        print('delay_flag should be 1 or 2')
        exit(0)


    # set the anchor derivative to zero
    f2[:n_ancho] = 0

    res[:N*N] = f1.flatten()
    res[N*N:] = f2

    return res


#=========================================================
#solving function
def fun_ct(psi_ancho, dij, wij, par, rng=None, solver_method = 'RK45', teval=None, delay_flag=False):

    annealing_flag=par.annealing_flag
    eta_tau = par.eta_tau    
    eta_psi = getattr(par, 'eta_psi', 1)

    T=par.T
    
    annel_sin_amp=par.annel_sin_amp
    annel_sin_ct=par.annel_sin_ct
    annel_sin_decay=par.annel_sin_decay

    rtol = par.rtol
    atol = par.atol

    eta_vec = np.array([eta_tau, eta_psi])


    N=len(dij)
    n_ancho=len(psi_ancho)
    n=N-n_ancho

    if rng is None:
        rng = np.random.default_rng()
        print('rng in fun_ct_explicit is None, generating default_rng')


    if not par.repeat_flag: # run if repeat_flag==0 or None, means no repeat    
        A = np.max(dij) if psi_ancho.size == 0 else np.max(np.abs(psi_ancho)) + np.max(dij) # A set the scale of the initial state as farest distance from the anchor
        # psitemp = rng.uniform(0, A, n) * np.exp(1j * rng.uniform(0, 2 * np.pi, n))  # Random initialization
        psitemp = rng.uniform(0, A, n) + 1j* rng.uniform(0, A, n)
        psi_ini = np.concatenate((psi_ancho, psitemp))

        tauij_ini=gen_random_real_symmetric_matrix(N, rng)
        tauij_ini[:n_ancho, :n_ancho] = 0

    else:   # retrive initial state from data
        psi_ini = np.concatenate((par.psi_ancho0, par.psiv0))
        tauij_ini = par.tauij0

    # long array for combined initial state
    y_ini = combine_to_1D(tauij_ini, psi_ini)

    # define annealing function
    if annealing_flag == 3:
        fun_anneal = partial(fun_anneal_sin_global, T=T, annel_sin_amp=annel_sin_amp, annel_sin_ct=annel_sin_ct, annel_sin_decay=annel_sin_decay)
    elif annealing_flag == 4:
        fun_anneal = partial(fun_anneal_sin_global_no_T, annel_sin_amp=annel_sin_amp, annel_sin_ct=annel_sin_ct, annel_sin_decay=annel_sin_decay)
    elif annealing_flag == 0:
        fun_anneal = lambda t: 1


    # define pure ODE function for ct 
    if delay_flag == 0:
        fun_eq_ct = partial(eq_ct, dij0=dij, wij=wij, n_ancho=len(psi_ancho), eta_vec=eta_vec, fun_anneal=fun_anneal)
    else:
        delay_time = par.delay_time
        fun_eq_ct = partial(eq_ct_delay, dij0=dij, wij=wij, n_ancho=len(psi_ancho), eta_vec=eta_vec, fun_anneal=fun_anneal, delay_flag=delay_flag, delay_time=delay_time)


    # solve the ODE
    t_span = (0, T)
    
    #testing code
    # dt = 0.01
    #

    sol = solve_ivp(fun_eq_ct, t_span, y_ini, method=solver_method, rtol=rtol, atol=atol, t_eval=teval)

    time = sol.t

    Y = sol.y

    # Split the first N² and last N rows
    tauij_flat = Y[:N*N, :]   # shape = (N², num_times)
    psis = Y[N*N:, :]          # shape = (N, num_times)

    # Reshape tauij_flat to (N, N, num_times)
    tauijs = tauij_flat.reshape(N, N, -1)

    
    # gemerate energy evolution

    eng_s = np.zeros_like(time)

    for it, _ in enumerate(time):
        eng_s[it] = gen_eng(psis[:, it], dij, wij)

    # return energy evolution

    return eng_s[-1] ,eng_s, time, psis, tauijs










#=========================================================
#explicit RK4 solver

def rk4_gen(fs,a,b,n,yinits):
    h = (b-a)/(n-1)
    xs = a + np.arange(n)*h
    ys = np.zeros((n, yinits.size), dtype=np.complex128)

    # yvals = np.copy(yinits)
    yvals = np.array(yinits, dtype=np.complex128)
    for j,x in enumerate(xs):
        ys[j,:] = yvals
        k0 = h*fs(x, yvals)
        k1 = h*fs(x+h/2, yvals+k0/2)
        k2 = h*fs(x+h/2, yvals+k1/2)
        k3 = h*fs(x+h, yvals+k2)
        yvals += (k0 + 2*k1 + 2*k2 + k3)/6
    return xs, ys

#equation only update for tauij
def eq_ct_tauij(t, y, dij0, wij, eta_vec, fun_anneal):
    # y is flattened tau (N x N matrix) and psi (N vector)
    eta_tau = eta_vec[0]

    dij = dij0 * fun_anneal(t)
     
    N=len(dij)

    res=np.zeros_like(y, dtype=np.complex128)

    tau_flat = y[:N*N]
    psi_combine = y[N*N:]
    
    tauij = tau_flat.reshape((N, N))

    difference_modulus_square=pair_diff_mod_square(psi_combine)

    f1 = eta_tau * ( np.sqrt(wij)* (difference_modulus_square  - dij**2) - 0.5*(tauij) )
    
    f2 = np.zeros_like(psi_combine)

    res[:N*N] = f1.flatten()
    res[N*N:] = f2

    return res

#only update for psi
def eq_ct_psi(t, y, dij0, wij, n_ancho, eta_vec, fun_anneal):
    # y is flattened tau (N x N matrix) and psi (N vector)

    eta_psi = eta_vec[1]

    dij = dij0 * fun_anneal(t)
     
    N=len(dij)

    res=np.zeros_like(y, dtype=np.complex128)

    tau_flat = y[:N*N]
    psi_combine = y[N*N:]
    
    tauij = tau_flat.reshape((N, N))


    f1 = np.zeros_like(tauij)
    
    f2 = eta_psi * (  -np.sum(np.sqrt(wij) * tauij, axis=1)*psi_combine  + (np.sqrt(wij) * tauij) @ psi_combine  )

    # set the anchor derivative to zero
    f2[:n_ancho] = 0

    res[:N*N] = f1.flatten()
    res[N*N:] = f2

    return res




def rk4_step(f, x, y, h):
    k0 = h * f(x, y)
    k1 = h * f(x + h/2, y + k0/2)
    k2 = h * f(x + h/2, y + k1/2)
    k3 = h * f(x + h, y + k2)
    return (k0 + 2*k1 + 2*k2 + k3) / 6

def rk4_gen_delay(eq_ct_full, eq_tau, eq_psi, a, b, n, yinits, N, 
                  delay_flag, delay_time, store_every_delay_step_only=False):
    import numpy as np

    h = (b - a) / (n - 1)
    xs_all = a + np.arange(n) * h  # full time steps

    # Determine number of storage steps
    delay_steps = int(round(delay_time / h)) if delay_time > 0 else 1
    if delay_flag == 0 or not store_every_delay_step_only:
        n_store = n
    else:
        n_store = (n + delay_steps - 1) // delay_steps  # ceil(n / delay_steps)

    # Preallocate storage arrays
    xs_stored = np.zeros(n_store)
    ys_stored = np.zeros((n_store, yinits.size), dtype=np.complex128)

    # Initialize variables
    yvals_tau = np.array(yinits, dtype=np.complex128)
    yvals_psi = np.array(yinits, dtype=np.complex128)
    s = 0  # index for stored points

    for j, x in enumerate(xs_all):

        if np.isnan(yvals_tau).any() or np.isinf(yvals_tau).any():
            print(f"NaN or inf at step {j}, time={x}")
            #set last value to NaN
            ys_stored[-1, :] = np.full_like(np.concatenate((yvals_tau[:N*N], yvals_psi[N*N:])), np.nan, dtype=np.float64)
            break

        if delay_flag == 0:  # no delay
            yvals_tau += rk4_step(eq_ct_full, x, yvals_tau, h)

        elif delay_flag == 1:  # delay tau
            if j % delay_steps == 0:
                yvals_tau += rk4_step(eq_tau, x, np.concatenate((yvals_tau[:N*N], yvals_psi[N*N:])), h)
            yvals_psi += rk4_step(eq_psi, x, np.concatenate((yvals_tau[:N*N], yvals_psi[N*N:])), h)

        elif delay_flag == 2:  # delay psi
            yvals_tau += rk4_step(eq_tau, x, np.concatenate((yvals_tau[:N*N], yvals_psi[N*N:])), h)
            if j % delay_steps == 0:
                yvals_psi += rk4_step(eq_psi, x, np.concatenate((yvals_tau[:N*N], yvals_psi[N*N:])), h)

        # Decide whether to store the current step
        if delay_flag == 0 or not store_every_delay_step_only or (j % delay_steps == 0):
            xs_stored[s] = x
            ys_stored[s, :] = np.concatenate((yvals_tau[:N*N], yvals_psi[N*N:]))
            s += 1

    return xs_stored, ys_stored




# solving the equation
def fun_ct_explicit(psi_ancho, dij, wij, par, rng=None, delay_flag=False):

    annealing_flag=par.annealing_flag
    eta_tau = par.eta_tau    
    eta_psi = getattr(par, 'eta_psi', 1) #get value of eta_psi, default to 1 if not set

    T=par.T
    nt=par.nt
    
    annel_sin_amp=par.annel_sin_amp
    annel_sin_ct=par.annel_sin_ct
    annel_sin_decay=par.annel_sin_decay

    store_selective_flag = par.store_selective_flag

    eta_vec = np.array([eta_tau, eta_psi])


    N=len(dij)
    n_ancho=len(psi_ancho)
    n=N-n_ancho #number of free points

    if rng is None:
        rng = np.random.default_rng()
        print('rng in fun_ct_explicit is None, generating default_rng')


    if not par.repeat_flag: # run if repeat_flag==0 or None, means no repeat    
        A = np.max(dij) if psi_ancho.size == 0 else np.max(np.abs(psi_ancho)) + np.max(dij) # A set the scale of the initial state as farest distance from the anchor
        # psitemp = rng.uniform(0, A, n) * np.exp(1j * rng.uniform(0, 2 * np.pi, n))  # Random initialization
        psitemp = rng.uniform(0, A, n) + 1j* rng.uniform(0, A, n)
        psi_ini = np.concatenate((psi_ancho, psitemp))

        tauij_ini=gen_random_real_symmetric_matrix(N, rng)
        tauij_ini[:n_ancho, :n_ancho] = 0

    else:   # retrive initial state from data
        psi_ini = np.concatenate((par.psi_ancho0, par.psiv0))
        tauij_ini = par.tauij0

    # long array for combined initial state
    y_ini = combine_to_1D(tauij_ini, psi_ini)

    # define annealing function
    if annealing_flag == 3:
        fun_anneal = partial(fun_anneal_sin_global, T=T, annel_sin_amp=annel_sin_amp, annel_sin_ct=annel_sin_ct, annel_sin_decay=annel_sin_decay)
    elif annealing_flag == 0:
        fun_anneal = lambda t: 1


    eng_s0 = gen_eng(psi_ini, dij, wij)  # initial energy


    #debug code
    # print(y_ini, flush=True)

    delay_time = par.delay_time
    fun_eq_ct_full = partial(eq_ct, dij0=dij, wij=wij, n_ancho=len(psi_ancho), eta_vec=eta_vec, fun_anneal=fun_anneal)
    fun_eq_ct_tau = partial(eq_ct_tauij, dij0=dij, wij=wij, eta_vec=eta_vec, fun_anneal=fun_anneal)
    fun_eq_ct_psi = partial(eq_ct_psi, dij0=dij, wij=wij, n_ancho=len(psi_ancho), eta_vec=eta_vec, fun_anneal=fun_anneal)

    
    if delay_flag == 0: # no delay
        xs, ys = rk4_gen(fun_eq_ct_full, 0, T, nt, y_ini)

    else: # delay
        xs, ys = rk4_gen_delay(fun_eq_ct_full, fun_eq_ct_tau, fun_eq_ct_psi, 0, T, nt, y_ini, N, delay_flag, delay_time, store_selective_flag)


    time = xs               
    Y = ys.T                # transpose to match shape (len(y_ini), num_times)

    tauij_flat = Y[:N*N, :]   # shape = (N², num_times)
    psis = Y[N*N:, :]         # shape = (N, num_times)

    tauijs = tauij_flat.reshape(N, N, -1)  # shape = (N, N, num_times)

    
    # gemerate energy evolution

    eng_s = np.zeros_like(time)

    for it, _ in enumerate(time):
        eng_s[it] = gen_eng(psis[:, it], dij, wij)

    # return energy evolution

    return eng_s[-1] , eng_s, time, psis, tauijs, eng_s0








#old version
# def rk4_gen_delay(eq_tau, eq_psi,a,b,n,yinits, N, delay_flag, delay_time):
#     h = (b-a)/(n-1)
#     xs = a + np.arange(n)*h

#     ys = np.zeros((n, yinits.size))

#     ys_tau = np.zeros_like(ys)
#     yvals_tau = np.copy(yinits) 

#     ys_psi = np.copy(ys_tau)
#     yvals_psi = np.copy(yvals_tau)

    
#     for j,x in enumerate(xs):
#         ys_tau[j,:] = yvals_tau
#         k0 = h*eq_tau(x, np.concatenate((yvals_tau[:N*N], yvals_psi[N*N:])))
#         k1 = h*eq_tau(x+h/2, yvals_tau+k0/2)
#         k2 = h*eq_tau(x+h/2, yvals_tau+k1/2)
#         k3 = h*eq_tau(x+h, yvals_tau+k2)
#         yvals_tau += (k0 + 2*k1 + 2*k2 + k3)/6

#         ys_psi[j,:] = yvals_psi
#         k0 = h*eq_psi(x, np.concatenate((yvals_tau[:N*N], yvals_psi[N*N:])))
#         k1 = h*eq_psi(x+h/2, yvals_psi+k0/2)
#         k2 = h*eq_psi(x+h/2, yvals_psi+k1/2)
#         k3 = h*eq_psi(x+h, yvals_psi+k2)
#         yvals_psi += (k0 + 2*k1 + 2*k2 + k3)/6


#         ys[j,:]= np.concatenate((yvals_tau[:N*N], yvals_psi[N*N:]))

#     return xs, ys
