# -*- coding: utf-8 -*-


import numpy as np
from scipy.integrate import solve_ivp
from fun_common import gen_eng, RICHARD_DEFAULT_ANNEAL_TIME, RICHARD_DEFAULT_ANGULAR_FREQ


#%% anchor_dynamics.py

def get_anchor_psi_time_derivative(anchor_polar_pt_ls, d_mat_function, w_mat, annealed_d_mat_function = None):
    def anchor_psi_time_derivative(t, psi):
        non_anchor_psi_len = len(psi)
        psi = np.concatenate((psi, anchor_polar_pt_ls))
        factor_mat = (np.square(d_mat_function(t, psi)) - np.square(get_psi_distance(psi))) * w_mat
        return 2 * (np.sum(factor_mat, axis=-1) * psi - np.matmul(factor_mat, psi))[:non_anchor_psi_len]

    def annealed_anchor_psi_time_derivative(t, psi):
        non_anchor_psi_len = len(psi)
        psi = np.concatenate((psi, anchor_polar_pt_ls))
        factor_mat = (np.square(d_mat_function(t, psi)) - np.square(get_psi_distance(psi))) * w_mat
        annealed_factor_mat = (np.square(annealed_d_mat_function(t, psi)) - np.square(get_psi_distance(psi))) * w_mat
        return 2 * (np.sum(annealed_factor_mat, axis=-1) * psi - np.matmul(factor_mat, psi))[:non_anchor_psi_len]

    if annealed_d_mat_function is not None:
        return annealed_anchor_psi_time_derivative
    else:
        return anchor_psi_time_derivative


def simulate_with_anchor_with_history(d_mat_function, w_mat, psi_0, anchor_polar_pt_ls, end_time, num_steps = None, annealed_d_mat_function = None):
    psi_time_derivative = get_anchor_psi_time_derivative(anchor_polar_pt_ls, d_mat_function, w_mat, annealed_d_mat_function)
    result = solve_ivp(psi_time_derivative, (0, end_time), psi_0, t_eval=None if num_steps is None else np.linspace(0, end_time, num_steps))
    return result.t, np.transpose(result.y)


def get_energy_function_with_anchor(d_mat, w_mat, anchor_polar_pts):
    def energy_function(psi):
        if len(np.shape(psi)) > 1:
            expanded_anchor_polar_pts = np.tile(anchor_polar_pts, np.concatenate((np.shape(psi)[:-1], [1])))
        else:
            expanded_anchor_polar_pts = anchor_polar_pts
        psi = np.concatenate((psi, expanded_anchor_polar_pts), axis=-1)
        if psi.shape[-1] != d_mat.shape[-1]:
            raise ValueError(f"psi shape {psi.shape[-1]} does not match d_mat shape {d_mat.shape[-1]}")
        factor_mat = (np.square(d_mat) - np.square(get_psi_distance(psi)))
        return 0.5 * np.sum(np.square(factor_mat) * w_mat, axis=(-1, -2))
    return energy_function


def get_cartesian_energy_function_with_anchor(d_mat, w_mat, anchor_pts):
    def cartesian_energy_function(point_list):
        point_list = np.concatenate((point_list, anchor_pts), axis=0)
        pt_dist = get_point_distance_mat(point_list)
        return 0.5 * np.sum(w_mat * np.square(np.square(pt_dist) - np.square(d_mat)))
    return cartesian_energy_function


#%% anchor_problems.py

def get_random_distance_mat_with_anchor(rng: np.random.Generator, num_free_pts: int, anchor_pts, anchor_dist_mat, min_val: float, max_val: float):
    num_anchor_pts = np.shape(anchor_pts)[0]
    d_mat = rng.uniform(min_val, max_val, (num_free_pts + num_anchor_pts, num_free_pts + num_anchor_pts))
    d_mat = np.triu(d_mat, 1)
    d_mat = d_mat + d_mat.T
    d_mat[num_free_pts:, num_free_pts:] = anchor_dist_mat
    return d_mat


def add_gaussian_noise_to_distance_mat_with_anchor(rng: np.random.Generator, distance_mat: np.ndarray, noise_std: float, anchor_num: int):
    noise_mat = rng.normal(0, noise_std, distance_mat.shape) * distance_mat
    noise_mat[-anchor_num:, -anchor_num:] = 0
    noisy_d_mat = distance_mat + noise_mat
    upper_half = np.triu(noisy_d_mat, 1)
    return upper_half + upper_half.T


def get_random_unweighted_confidence_mat_with_anchor(rng: np.random.Generator, exist_prob: float, num_free_pts: int, anchor_num: int):
    w_mat = rng.uniform(0, 1, (num_free_pts + anchor_num, num_free_pts + anchor_num))
    w_mat = np.triu(w_mat, 1)
    w_mat = w_mat + w_mat.T
    w_mat = np.array(w_mat < exist_prob, dtype=float)
    w_mat[-anchor_num:, -anchor_num:] = 1
    return np.array(w_mat, dtype=float)


#%% dynamics.py

def get_psi_distance(psi):
    psi_i_minus_j = np.expand_dims(psi, -1) - np.expand_dims(psi, -2)
    return np.abs(psi_i_minus_j)


def get_energy_function(d_mat, w_mat):
    def energy_function(psi):
        if psi.shape[-1] != d_mat.shape[-1]:
            raise ValueError("psi_i_minus_j shape does not match d_mat shape")
        factor_mat = (np.square(d_mat) - np.square(get_psi_distance(psi)))
        return 0.5 * np.sum(np.square(factor_mat) * w_mat, axis=(-1, -2))
    return energy_function


def get_psi_time_derivative(d_mat_function, w_mat):
    def psi_time_derivative(t, psi):
        factor_mat = (np.square(d_mat_function(t, psi)) - np.square(get_psi_distance(psi))) * w_mat
        return 2 * (np.sum(factor_mat, axis=-1) * psi - np.matmul(factor_mat, psi))
    return psi_time_derivative

def get_linear_d_mat_function(d_mat, end_time):
    def linear_d_mat_function(t, psi):
        if t >= end_time:
            return d_mat
        else:
            return d_mat * (1 - t / end_time)
    return linear_d_mat_function

def get_const_d_mat_function(d_mat):
    def const_d_mat_function(t, psi):
        return d_mat
    return const_d_mat_function

def get_linear_annealed_d_mat_function(d_mat, end_time):
    def linear_annealed_d_mat_function(t, psi):
        if t >= end_time:
            return d_mat
        else:
            return d_mat * t / end_time
    return linear_annealed_d_mat_function

def get_decreasing_annealed_d_mat_function(initial_multiple, d_mat, end_time):
    def decreasing_annealed_d_mat_function(t, psi):
        if t >= end_time:
            return d_mat
        else:
            return d_mat * (initial_multiple - (initial_multiple - 1) * t / end_time)
    return decreasing_annealed_d_mat_function

def get_scattered_annealed_d_mat_function(initial_ratio_mat, d_mat, end_time):
    final_ratio_mat = np.ones_like(initial_ratio_mat)
    grad_mat = (final_ratio_mat - initial_ratio_mat) / end_time
    def scattered_annealed_d_mat_function(t, psi):
        if t >= end_time:
            return d_mat
        else:
            return d_mat * (initial_ratio_mat + grad_mat * t)
    return scattered_annealed_d_mat_function

def get_oscillating_annealed_d_mat_function(initial_ratio_mat, angular_frequency, profile_func, d_mat, end_time):
    def oscillating_annealed_d_mat_function(t, psi):
        if t >= end_time:
            return d_mat
        else:
            return d_mat * initial_ratio_mat * profile_func(t) * np.cos(angular_frequency * t) + d_mat
    return oscillating_annealed_d_mat_function


def simulate_with_history(d_mat_function, w_mat, psi_0, end_time, num_steps = None):
    psi_time_derivative = get_psi_time_derivative(d_mat_function, w_mat)
    result = solve_ivp(psi_time_derivative, (0, end_time), psi_0, t_eval=None if num_steps is None else np.linspace(0, end_time, num_steps))
    return result.t, np.transpose(result.y)

def simulate(d_mat_function, w_mat, psi_0, end_time):
    time_history, state_history = simulate_with_history(d_mat_function, w_mat, psi_0, end_time)
    return time_history[-1], state_history[-1, :]



#%% helper_functions.py
def count_close_to_min(bf_energy_ls, threshold):
    min_energy = np.min(bf_energy_ls)
    return np.sum(np.isclose(bf_energy_ls, min_energy, rtol=threshold))



#%% problems.py
def get_random_distance_mat(rng: np.random.Generator, num_points: int, min_val: float, max_val: float):
    d_mat = rng.uniform(min_val, max_val, (num_points, num_points))
    d_mat = np.triu(d_mat, 1)
    return d_mat + d_mat.T

def get_point_distance_mat(point_list):
    point_x_diff = np.abs(point_list[:, 0][:, None] - point_list[:, 0][None, :])
    point_y_diff = np.abs(point_list[:, 1][:, None] - point_list[:, 1][None, :])
    point_distance = np.sqrt(np.square(point_x_diff) + np.square(point_y_diff))
    return point_distance


def get_cartesian_energy_function(d_mat, w_mat):
    def energy_function(point_list):
        pt_dist = get_point_distance_mat(point_list)
        return 0.5 * np.sum(w_mat * np.square(np.square(pt_dist) - np.square(d_mat)))
    return energy_function


def generate_random_points(rng: np.random.Generator, min_val: float, max_val: float, num_points: int):
    point_list = rng.uniform(min_val, max_val, (num_points, 2))
    return point_list, get_point_distance_mat(point_list)


def add_gaussian_noise_to_distance_mat(rng: np.random.Generator, distance_mat: np.ndarray, noise_std: float):
    noisy_d_mat = distance_mat + rng.normal(0, noise_std, distance_mat.shape) * distance_mat
    upper_half = np.triu(noisy_d_mat, 1)
    return upper_half + upper_half.T


def get_uniform_confidence_mat(num_points: int):
    return np.ones((num_points, num_points)) - np.eye(num_points)


def get_random_unweighted_confidence_mat(rng: np.random.Generator, exist_prob: float, num_points: int):
    w_mat = rng.uniform(0, 1, (num_points, num_points))
    w_mat = np.triu(w_mat, 1)
    w_mat = w_mat + w_mat.T
    w_mat = w_mat < exist_prob
    return np.array(w_mat, dtype=float)


def point_list_to_complex_polar(point_list):
    mod = np.sqrt(np.square(point_list[:, 0]) + np.square(point_list[:, 1]))
    arg = np.arctan2(point_list[:, 1], point_list[:, 0])
    return mod * np.exp(1j * arg)


def complex_polar_to_point_list(complex_polar):
    return np.column_stack((np.real(complex_polar), np.imag(complex_polar)))


#%% main function of Richard's method

def relocate_anchor_submatrix(dij,n_anchor):
    N = dij.shape[0]

    # Step 1: Extract the n_anchor x n_anchor sub-matrix (upper-left corner)
    anchor_submatrix = dij[:n_anchor, :n_anchor]

    # Step 2: Extract the remaining part of the matrix (non-anchor nodes and connections)
    non_anchor_part = dij[n_anchor:, n_anchor:]

    # Step 3: Extract cross terms (anchor to non-anchor connections)
    anchor_to_non_anchor = dij[:n_anchor, n_anchor:]
    non_anchor_to_anchor = dij[n_anchor:, :n_anchor]

    # Step 4: Create the new reordered matrix
    # Initialize new matrix with zeros
    reordered_dij = np.zeros((N, N), dtype=float)

    # Place non-anchor part in the top-left corner of the new matrix
    reordered_dij[:N - n_anchor, :N - n_anchor] = non_anchor_part

    # Place anchor submatrix in the bottom-right corner of the new matrix
    reordered_dij[N - n_anchor:, N - n_anchor:] = anchor_submatrix

    # Place cross terms
    reordered_dij[:N - n_anchor, N - n_anchor:] = anchor_to_non_anchor.T
    reordered_dij[N - n_anchor:, :N - n_anchor] = anchor_to_non_anchor

    return reordered_dij

#anneal parameters
# end_time = 2
# anneal_time = RICHARD_DEFAULT_ANNEAL_TIME  # now 15.0; old: 10.0

#note that anchors are at the end of dij and wij
def fun_Rd_const_d_mat(psi_ancho, dij0, wij0, rng=None, end_time=2, anneal_time=RICHARD_DEFAULT_ANNEAL_TIME):
    N=dij0.shape[0]
    num_free_pts = dij0.shape[0] - psi_ancho.shape[0]
    num_anchors = psi_ancho.shape[0]

    n_ancho=psi_ancho.shape[0]

    dij_mat=relocate_anchor_submatrix(dij0, n_ancho)
    const_d_mat_function = get_const_d_mat_function(dij_mat)
    w_mat = relocate_anchor_submatrix(wij0, n_ancho)

    anchor_polar_pts=psi_ancho
    d_mat=dij_mat

    if rng is None:
        rng = np.random.default_rng()

    rho_0 = rng.uniform(0.1, 20.0, num_free_pts)
    phi_0 = rng.uniform(0, 2 * np.pi, num_free_pts)
    psi_0 = rho_0 * np.exp(1j * phi_0)
    _, const_psi_history = simulate_with_anchor_with_history(const_d_mat_function, w_mat, psi_0, anchor_polar_pts, end_time)

    final_energy = gen_eng(np.concatenate((const_psi_history[-1],anchor_polar_pts)), dij_mat, w_mat)

    return final_energy


def fun_Rd_anneal_d_mat(psi_ancho, dij0, wij0, rng=None, end_time=2, anneal_time=RICHARD_DEFAULT_ANNEAL_TIME):
    N=dij0.shape[0]
    num_free_pts = dij0.shape[0] - psi_ancho.shape[0]
    num_anchors = psi_ancho.shape[0]

    n_ancho=psi_ancho.shape[0]

    dij_mat=relocate_anchor_submatrix(dij0, n_ancho)
    const_d_mat_function = get_const_d_mat_function(dij_mat)
    w_mat = relocate_anchor_submatrix(wij0, n_ancho)

    anchor_polar_pts=psi_ancho
    d_mat=dij_mat

    if rng is None:
        rng = np.random.default_rng()

    rho_0 = rng.uniform(0.1, 20.0, num_free_pts)
    phi_0 = rng.uniform(0, 2 * np.pi, num_free_pts)
    psi_0 = rho_0 * np.exp(1j * phi_0)
    #const_time_history, const_psi_history = simulate_with_anchor_with_history(const_d_mat_function, w_mat, psi_0, anchor_polar_pts, end_time)

    initial_ratio_mat = rng.uniform(0.1, 2.0, d_mat.shape)
    initial_ratio_mat = (initial_ratio_mat + initial_ratio_mat.T) / 2
    for l in range(len(initial_ratio_mat)):
        initial_ratio_mat[l, l] = 1.0
    def profile_func(t):
        final_profile = 0
        init_profile = 1
        profile_anneal_time = anneal_time
        if t > profile_anneal_time:
            return final_profile
        else:
            return init_profile + (final_profile - init_profile) * t / profile_anneal_time
    angular_freq = RICHARD_DEFAULT_ANGULAR_FREQ  # now pi/9; old: 0.875 * 2 * np.pi / 10.0
    anneal_d_mat_function = get_oscillating_annealed_d_mat_function(initial_ratio_mat, angular_freq, profile_func, d_mat, end_time)
    # End of d_mat initialisation
    _, anneal_psi_history = simulate_with_anchor_with_history(const_d_mat_function, w_mat, psi_0, anchor_polar_pts, end_time, annealed_d_mat_function = anneal_d_mat_function)

    final_energy = gen_eng(np.concatenate((anneal_psi_history[-1],anchor_polar_pts)), dij_mat, w_mat)

    return final_energy


def fun_Rd_anneal_chaos_d_mat(psi_ancho, dij0, wij0, rng=None, end_time=2, anneal_time=RICHARD_DEFAULT_ANNEAL_TIME):
    N=dij0.shape[0]
    num_free_pts = dij0.shape[0] - psi_ancho.shape[0]
    num_anchors = psi_ancho.shape[0]

    n_ancho=psi_ancho.shape[0]

    dij_mat=relocate_anchor_submatrix(dij0, n_ancho)
    const_d_mat_function = get_const_d_mat_function(dij_mat)
    w_mat = relocate_anchor_submatrix(wij0, n_ancho)

    anchor_polar_pts=psi_ancho
    d_mat=dij_mat

    if rng is None:
        rng = np.random.default_rng()

    rho_0 = rng.uniform(0.1, 20.0, num_free_pts)
    phi_0 = rng.uniform(0, 2 * np.pi, num_free_pts)
    psi_0 = rho_0 * np.exp(1j * phi_0)
    #const_time_history, const_psi_history = simulate_with_anchor_with_history(const_d_mat_function, w_mat, psi_0, anchor_polar_pts, end_time)

    initial_ratio_mat = rng.uniform(0.1, 2.0, d_mat.shape)
    initial_ratio_mat = (initial_ratio_mat + initial_ratio_mat.T) / 2
    for l in range(len(initial_ratio_mat)):
        initial_ratio_mat[l, l] = 1.0
    def profile_func(t):
        final_profile = 0
        init_profile = 1
        profile_anneal_time = anneal_time
        if t > profile_anneal_time:
            return final_profile
        else:
            return init_profile + (final_profile - init_profile) * t / profile_anneal_time
    angular_freq = RICHARD_DEFAULT_ANGULAR_FREQ  # now pi/9; old: 0.875 * 2 * np.pi / 10.0
    anneal_d_mat_function = get_oscillating_annealed_d_mat_function(initial_ratio_mat, angular_freq, profile_func, d_mat, end_time)
    # End of d_mat initialisation
    
    angular_freq_ls = rng.uniform(1 * np.pi, 3 * np.pi, d_mat.shape)
    angular_freq_ls = (angular_freq_ls + angular_freq_ls.T) / 2
    anneal_chaos_d_mat_function = get_oscillating_annealed_d_mat_function(initial_ratio_mat, angular_freq_ls, profile_func, d_mat, end_time)
    _, anneal_chaos_psi_history = simulate_with_anchor_with_history(const_d_mat_function, w_mat, psi_0, anchor_polar_pts, end_time, annealed_d_mat_function = anneal_chaos_d_mat_function)

    final_energy = gen_eng(np.concatenate((anneal_chaos_psi_history[-1],anchor_polar_pts)), dij_mat, w_mat)

    return final_energy


def fun_Rd_global_d_mat(psi_ancho, dij0, wij0, rng=None, end_time=2, anneal_time=RICHARD_DEFAULT_ANNEAL_TIME):
    N=dij0.shape[0]
    num_free_pts = dij0.shape[0] - psi_ancho.shape[0]
    num_anchors = psi_ancho.shape[0]

    n_ancho=psi_ancho.shape[0]

    dij_mat=relocate_anchor_submatrix(dij0, n_ancho)
    const_d_mat_function = get_const_d_mat_function(dij_mat)
    w_mat = relocate_anchor_submatrix(wij0, n_ancho)

    anchor_polar_pts=psi_ancho
    d_mat=dij_mat

    if rng is None:
        rng = np.random.default_rng()

    rho_0 = rng.uniform(0.1, 20.0, num_free_pts)
    phi_0 = rng.uniform(0, 2 * np.pi, num_free_pts)
    psi_0 = rho_0 * np.exp(1j * phi_0)
    #const_time_history, const_psi_history = simulate_with_anchor_with_history(const_d_mat_function, w_mat, psi_0, anchor_polar_pts, end_time)

    initial_ratio_mat = rng.uniform(0.1, 2.0, d_mat.shape)
    initial_ratio_mat = (initial_ratio_mat + initial_ratio_mat.T) / 2
    for l in range(len(initial_ratio_mat)):
        initial_ratio_mat[l, l] = 1.0
    def profile_func(t):
        final_profile = 0
        init_profile = 1
        profile_anneal_time = anneal_time
        if t > profile_anneal_time:
            return final_profile
        else:
            return init_profile + (final_profile - init_profile) * t / profile_anneal_time
    angular_freq = RICHARD_DEFAULT_ANGULAR_FREQ  # now pi/9; old: 0.875 * 2 * np.pi / 10.0
    anneal_d_mat_function = get_oscillating_annealed_d_mat_function(initial_ratio_mat, angular_freq, profile_func, d_mat, end_time)
    # End of d_mat initialisation

    global_initial_ratio_mat = np.ones_like(d_mat)
    global_d_mat_function = get_oscillating_annealed_d_mat_function(global_initial_ratio_mat, angular_freq, profile_func, d_mat, end_time)
    _, global_psi_history = simulate_with_anchor_with_history(const_d_mat_function, w_mat, psi_0, anchor_polar_pts, end_time, annealed_d_mat_function = global_d_mat_function)

    final_energy = gen_eng(np.concatenate((global_psi_history[-1],anchor_polar_pts)), dij_mat, w_mat)

    return final_energy

def fun_Rd_global_chaos_d_mat(psi_ancho, dij0, wij0, rng=None, end_time=2, anneal_time=RICHARD_DEFAULT_ANNEAL_TIME):
    N=dij0.shape[0]
    num_free_pts = dij0.shape[0] - psi_ancho.shape[0]
    num_anchors = psi_ancho.shape[0]

    n_ancho=psi_ancho.shape[0]

    dij_mat=relocate_anchor_submatrix(dij0, n_ancho)
    const_d_mat_function = get_const_d_mat_function(dij_mat)
    w_mat = relocate_anchor_submatrix(wij0, n_ancho)

    anchor_polar_pts=psi_ancho
    d_mat=dij_mat

    if rng is None:
        rng = np.random.default_rng()
        
    rho_0 = rng.uniform(0.1, 20.0, num_free_pts)
    phi_0 = rng.uniform(0, 2 * np.pi, num_free_pts)
    psi_0 = rho_0 * np.exp(1j * phi_0)
    #const_time_history, const_psi_history = simulate_with_anchor_with_history(const_d_mat_function, w_mat, psi_0, anchor_polar_pts, end_time)

    initial_ratio_mat = rng.uniform(0.1, 2.0, d_mat.shape)
    initial_ratio_mat = (initial_ratio_mat + initial_ratio_mat.T) / 2
    for l in range(len(initial_ratio_mat)):
        initial_ratio_mat[l, l] = 1.0
    def profile_func(t):
        final_profile = 0
        init_profile = 1
        profile_anneal_time = anneal_time
        if t > profile_anneal_time:
            return final_profile
        else:
            return init_profile + (final_profile - init_profile) * t / profile_anneal_time
    angular_freq = RICHARD_DEFAULT_ANGULAR_FREQ  # now pi/9; old: 0.875 * 2 * np.pi / 10.0
    anneal_d_mat_function = get_oscillating_annealed_d_mat_function(initial_ratio_mat, angular_freq, profile_func, d_mat, end_time)
    # End of d_mat initialisation
    
    angular_freq_ls = rng.uniform(1 * np.pi, 3 * np.pi, d_mat.shape)
    angular_freq_ls = (angular_freq_ls + angular_freq_ls.T) / 2


    global_initial_ratio_mat = np.ones_like(d_mat)
    global_chaos_d_mat_function = get_oscillating_annealed_d_mat_function(global_initial_ratio_mat, angular_freq_ls, profile_func, d_mat, end_time)
    _, global_chaos_psi_history = simulate_with_anchor_with_history(const_d_mat_function, w_mat, psi_0, anchor_polar_pts, end_time, annealed_d_mat_function = global_chaos_d_mat_function)


    final_energy = gen_eng(np.concatenate((global_chaos_psi_history[-1],anchor_polar_pts)), dij_mat, w_mat)

    return final_energy



#old version of individual annealing
def fun_Rd(psi_ancho, dij0, wij0, end_time=2, anneal_time=RICHARD_DEFAULT_ANNEAL_TIME):
    N=dij0.shape[0]
    n_ancho=psi_ancho.shape[0]

    # 1. Specify control parameters. The algorithm needs to know how to anneal, and for long to run
    end_time = 2
    dij_mat=relocate_anchor_submatrix(dij0, n_ancho)
    const_d_mat_function = get_const_d_mat_function(dij_mat)
    w_mat = relocate_anchor_submatrix(wij0, n_ancho)

    # The following code generates an oscillating annealing schedule I previously showed, with an decaying amplitude of oscillation and eventually settles to the correct d_ij value
    # The annealing time defaults to 15.0 (old: 10.0). Initial amplitude can be as small as 0.1 * d_ij or as large as 2.0 * d_ij
    # d_ij is still always symmetric at any point in time.
    rng = np.random.default_rng()

    initial_ratio_mat = rng.uniform(0.1, 2.0, dij_mat.shape)
    initial_ratio_mat = (initial_ratio_mat + initial_ratio_mat.T) / 2
    for l in range(len(initial_ratio_mat)):
        initial_ratio_mat[l, l] = 1.0
   
    def profile_func(t):
        final_profile = 0
        init_profile = 1
        profile_anneal_time = anneal_time  # now defaults to 15.0; old: 10.0
        if t > profile_anneal_time:
            return final_profile
        else:
            return init_profile + (final_profile - init_profile) * t / profile_anneal_time
    angular_freq = RICHARD_DEFAULT_ANGULAR_FREQ  # now pi/9; old: 0.875 * 2 * np.pi / 10.0
    anneal_d_mat_function = get_oscillating_annealed_d_mat_function(initial_ratio_mat, angular_freq, profile_func, dij_mat, end_time)

    # 2. Generate an initial condition. This is done outside of the main solver function so that I can control, save, and reproduce whatever initial condition I gave to the solver function
    rho_0 = rng.uniform(0.1, 20, N-n_ancho) # to update
    phi_0 = rng.uniform(0, 2 * np.pi, N-n_ancho)
    psi_0 = rho_0 * np.exp(1j * phi_0)

    #turn anchor points to polar coordinates
    #anchor_polar_pts = list(zip(np.abs(psi_ancho), np.angle(psi_ancho))) # Display as pairs of (magnitude, angle)
    anchor_polar_pts = psi_ancho

    # 3. Call the solver function, and it returns a time history of psi. Note anchor_point list must be a list of polar coordinates of each anchor point. If you have N anchors, you must guarantee that the last NxN elements in d_ij are consistent with the provided anchor location. The function does not check that.
    anneal_time_history, anneal_psi_history = simulate_with_anchor_with_history(const_d_mat_function, w_mat, psi_0, anchor_polar_pts, end_time, annealed_d_mat_function = anneal_d_mat_function)

    # 4. This gives you an energy function to calculate energy based on final configuration
    polar_energy_function_with_anchor = get_energy_function_with_anchor(dij_mat, w_mat, anchor_polar_pts)  
    # 5. Calculate energy from the last psi. However, I recommend that you take the final point coordinates and use your own energy function to calculate energy, so that when you are comparing methods, the energy definition is consistent (there can be constant factor or offset between your and my code)
    # final_energy = polar_energy_function_with_anchor(anneal_psi_history[-1])

    # plot_eng(anneal_psi_history, anchor_polar_pts, dij_mat, w_mat)

    final_energy = gen_eng(np.concatenate((anneal_psi_history[-1],anchor_polar_pts)), dij_mat, w_mat)

    return final_energy










#debug code
def plot_eng(psi_s, anchor_polar_pts, dij, wij):
    import matplotlib.pyplot as plt
    eng_s_ls = [gen_eng(np.concatenate((psi, anchor_polar_pts)), dij, wij) for psi in psi_s]
    plt.plot(eng_s_ls)
    plt.show()









