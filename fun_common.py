# -*- coding: utf-8 -*-
"""
Created on Thu Aug 29 10:32:45 2024

@author: Gyaol
"""


import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation


RICHARD_DEFAULT_ANNEAL_TIME = 15.0  # old: 10.0
RICHARD_DEFAULT_ANGULAR_FREQ = np.pi / 9  # cycle_factor=5/6; old: 0.875 * 2 * np.pi / 10.0


def create_inconsistent_dij(N):
    # Initialize a zero distance matrix of size NxN
    distance_matrix = np.zeros((N, N))

    # Randomly assign distances ensuring symmetry and zero diagonal
    for i in range(N):
        for j in range(i + 1, N):
            distance_matrix[i, j] = distance_matrix[j, i] = np.random.uniform(1, 10)
    
    # Introduce inconsistency by violating the triangle inequality
    # Choose three points, say 0, 1, 2
    i, j, k = 0, 1, 2
    distance_matrix[i, j] = distance_matrix[i, k] + distance_matrix[k, j] + 1  # Violates triangle inequality

    return distance_matrix



def gen_dij_with_anchor(N_input, z_lst, dij_scale=1):

    n_anch = len(z_lst)
    
    if n_anch > N_input:
        raise ValueError("Number of fixed complex numbers cannot be greater than N.")
    
    # Generate (N-n) random complex numbers
    random_complex_numbers = np.random.uniform(-1, 1, N_input-n_anch)+1j*np.random.uniform(-1, 1, N_input-n_anch)
    
    random_complex_numbers=dij_scale*random_complex_numbers
    
    # Combine the fixed and random complex numbers
    all_complex_numbers = np.concatenate([z_lst, random_complex_numbers])
    
    # Initialize the distance matrix
    distance_matrix = np.zeros((N_input, N_input), dtype=float)
    
    # Calculate the distances
    for i in range(N_input):
        for j in range(N_input):
            distance_matrix[i, j] = np.abs(all_complex_numbers[i] - all_complex_numbers[j])

    return distance_matrix.copy()


def add_noise_with_anchor(matrix, n_ancho, noise_level=0.1):
    N = matrix.shape[0]
    # Create random noise with the same shape as the matrix
    noise = noise_level * np.random.randn(N, N)
    
    # Create a mask to exclude the upper left n_ancho by n_ancho submatrix and the diagonal
    mask = np.ones((N, N), dtype=bool)
    mask[:n_ancho, :n_ancho] = False  # Exclude upper left submatrix
    np.fill_diagonal(mask, False)     # Exclude diagonal
    
    # Apply the noise only to the elements not masked
    matrix[mask] += noise[mask]

    # Set negative values to zero
    matrix = np.maximum(matrix, 0)
    
    return matrix.copy()




def gen_dij_with_anchor_ram(N_input, z_lst, dij_scale=1, rng=None):

    if rng is None:
        rng = np.random.default_rng()  # Create a new generator if not provided
    
    n_anch = len(z_lst)
    
    if n_anch > N_input:
        raise ValueError("Number of fixed complex numbers cannot be greater than N.")
    
    # Calculate the distance matrix for the fixed points (anchors)
    anchor_distance_matrix = gen_dij_from_points(z_lst)
    
    # Initialize the full distance matrix
    distance_matrix = np.zeros((N_input, N_input), dtype=np.float64)
    
    # Fill the remaining elements with random positive numbers
    for i in range(N_input):
        for j in range(N_input):
            if j >= n_anch and j > i:
                # Assign random positive values, with random scaling
                distance_matrix[i, j] = rng.uniform(0, dij_scale)

    # Ensure the distance matrix is symmetric
    distance_matrix = (distance_matrix + distance_matrix.T)

    # Fill the upper-left block with the anchor distances
    distance_matrix[:n_anch, :n_anch] = anchor_distance_matrix
    
    return distance_matrix.copy()


# generate dij from points
def gen_dij_from_ran_points(N_input, z_lst=None, dij_scale=1, rng=None, digit=5):
    
    if rng is None:
        rng = np.random.default_rng()

    if z_lst is None:
        z_lst = []
    else:
        z_lst = list(z_lst)

    n_anch = len(z_lst)

    if n_anch > N_input:
        raise ValueError("Number of anchor points cannot exceed total number of points (N_input).")

    # Generate the remaining random complex points
    n_rand = N_input - n_anch
    
    random_points = np.round(rng.uniform(0, dij_scale, n_rand) +1j* rng.uniform(0, dij_scale, n_rand), digit)

    # Combine anchor and random points
    all_points = np.array(z_lst + list(random_points))

    # Compute pairwise distance matrix
    distance_matrix = np.abs(all_points[:, None] - all_points[None, :])

    return distance_matrix.copy()


# generate incompatible dij
def gen_dij_imcompat_selected(N_input, z_lst=None, dij_scale=1, rng=None, fraction=3):
    
    if rng is None:
        rng = np.random.default_rng()

    if z_lst is None:
        z_lst = []

    n_anch = len(z_lst)

    if n_anch > N_input:
        raise ValueError("Number of anchor points cannot exceed N_input.")

    # Generate anchor distance matrix
    anchors = np.array(z_lst)
    anchor_distance_matrix = np.abs(anchors[:, None] - anchors[None, :])

    # Initialize full distance matrix
    D = np.zeros((N_input, N_input), dtype=float)

    # Fill anchor-anchored block
    D[:n_anch, :n_anch] = anchor_distance_matrix

    # Fill distances for remaining points
    for i in range(N_input):
        for j in range(i+1, N_input):
            if i >= n_anch or j >= n_anch:
                D[i, j] = rng.uniform(0.1, dij_scale)
                D[j, i] = D[i, j]

    # Intentionally break triangle inequality for a subset of non-anchor triples
    non_anchor_indices = np.arange(n_anch, N_input)
    num_violations = max(1, len(non_anchor_indices) // fraction)  # adjust this number as desired

    for _ in range(num_violations):
        # Randomly choose 3 distinct non-anchor indices
        i, j, k = rng.choice(non_anchor_indices, size=3, replace=False)
        # Make D[i,k] > D[i,j] + D[j,k] + margin
        violation = D[i, j] + D[j, k] + rng.uniform(0.5, 1.5)
        D[i, k] = violation
        D[k, i] = violation


    # Scale the entire matrix so that the maximum value is dij_scale
    # D = D / np.max(D) * dij_scale

    return D.copy()

# full incompatible matrix
def gen_dij_imcompat(N_input, z_lst=None, dij_scale=1, rng=None):

    if rng is None:
        rng = np.random.default_rng()

    if z_lst is None:
        z_lst = []
    else:
        z_lst = list(z_lst)

    n_anch = len(z_lst)

    if n_anch > N_input:
        raise ValueError("Number of anchor points cannot exceed N_input.")

    # Generate anchor distance matrix
    anchors = np.array(z_lst)
    anchor_distance_matrix = np.abs(anchors[:, None] - anchors[None, :])

    # Initialize full distance matrix
    D = np.zeros((N_input, N_input), dtype=float)

    # Fill anchor-anchored block
    D[:n_anch, :n_anch] = anchor_distance_matrix

    # Fill distances for remaining points
    for i in range(N_input):
        for j in range(i+1, N_input):
            if i >= n_anch or j >= n_anch:
                D[i, j] = rng.uniform(0.1, dij_scale)
                D[j, i] = D[i, j]

    # Intentionally break triangle inequality for non-anchor triples
    for i in range(n_anch, N_input):
        for j in range(n_anch, N_input):
            for k in range(n_anch, N_input):
                if i != j and j != k and i != k:
                    # Make D[i,k] > D[i,j] + D[j,k] + extra_margin
                    violation = D[i, j] + D[j, k] + rng.uniform(0.5, 1.5)
                    D[i, k] = violation
                    D[k, i] = violation

    # Scale the entire matrix so that the maximum value is dij_scale
    # D = D / np.max(D) * dij_scale

    return D.copy()



#%%

#gives bad results
def generate_symmetric_matrix(N):
    # np.random.seed(0)  #"""fixed random number """

    A=np.random.randint(1, 10, size=(N, N)) # N x N integer with a given range
    A = (A + A.T) / 2 #Step 2: Make the matrix symmetric
    np.fill_diagonal(A, 0)# Step 3: Set the diagonal elements to 0
    return A.copy()

def gen_symme_matrix_with_anchor(N, z_lst, rng=None):
    if rng is None:
        rng = np.random.default_rng()  # Create a new generator if not provided

    n_anch = len(z_lst)
    
    if n_anch > N:
        raise ValueError("Number of fixed complex numbers cannot be greater than N.")
    
    # Generate random complex numbers for the remaining points
    random_complex_numbers = rng.uniform(-1, 1, N-n_anch) + 1j*rng.uniform(-1, 1, N-n_anch)
    
    # Combine the fixed and random complex numbers
    all_complex_numbers = np.concatenate([z_lst, random_complex_numbers])
    
    # Initialize the distance matrix (this will be the symmetric matrix)
    A = np.zeros((N, N), dtype=float)
    
    # Calculate the distances and make the matrix symmetric
    for i in range(N):
        for j in range(i + 1, N):
            A[i, j] = A[j, i] = np.abs(all_complex_numbers[i] - all_complex_numbers[j])
    
    # Set the diagonal elements to 0
    np.fill_diagonal(A, 0)
    
    return A.copy()


def gen_random_real_symmetric_matrix(N, rng=None):
    
    if rng is None:
        rng = np.random.default_rng()
    
    # Generate a random NxN matrix with real entries
    random_matrix = rng.uniform(-1, 1, (N, N))
    
    # Symmetrize it: (A + A.T) / 2
    A = (random_matrix + random_matrix.T) / 2
    
    return A



def generate_symmetric_wij(N):
    # Generate a random matrix of size N x N with values between 0 and 1
    random_matrix = np.random.rand(N, N)
    
    # Make the matrix symmetric
    symmetric_matrix = (random_matrix + random_matrix.T) / 2
    
    # Set the diagonal elements to 0
    np.fill_diagonal(symmetric_matrix, 1)
    
    return symmetric_matrix



#%%

def gen_distance_with_anchor(z_anchor,psi_input,dij,wij):
    psi_combineT=np.concatenate((z_anchor, psi_input))
    difference_matrixT =np.abs( psi_combineT[:, np.newaxis] - psi_combineT[np.newaxis, :] )
    return difference_matrixT.copy()

def gen_symm_mat_diag_one(N):
    A = np.random.rand(N, N) # Start by creating a random matrix with elements in [0, 1]
    A = (A + A.T) / 2 # Make the matrix symmetric
    np.fill_diagonal(A, 1) # Set the diagonal elements to 1
    
    return A


def generate_symmetric_binary_matrix(N, n_anchor=0, rng=None):

    if rng is None:
        rng = np.random.default_rng()  # Create a new generator if not provided


    matrix = np.zeros((N, N), dtype=int)  # Create a NxN zero matrix
    np.fill_diagonal(matrix, 1)  # Fill the diagonal with 1s
    
    # Fill the upper-left n_anchor x n_anchor submatrix with ones
    if n_anchor > 0:
        matrix[:n_anchor, :n_anchor] = 1
    
    # Fill the rest of the upper triangle with random 0s and 1s, ensuring symmetry
    for i in range(N):
        for j in range(i + 1, N):
            # Skip the n_anchor x n_anchor part
            if i >= n_anchor or j >= n_anchor:
                matrix[i, j] = rng.choice([0, 1])
                matrix[j, i] = matrix[i, j]  # Ensure symmetry
            
    return matrix


def generate_symmetric_float_matrix(N, n_anchor=0, rng=None):
    if rng is None:
        rng = np.random.default_rng()  # Create a new generator if not provided

    matrix = np.zeros((N, N), dtype=float)  # Create a NxN zero matrix
    np.fill_diagonal(matrix, 1.0)  # Fill the diagonal with 1s

    # Fill the upper-left n_anchor x n_anchor submatrix with ones
    if n_anchor > 0:
        matrix[:n_anchor, :n_anchor] = 1.0

    # Fill the rest of the upper triangle with random values in [0, 1], ensuring symmetry
    for i in range(N):
        for j in range(i + 1, N):
            if i >= n_anchor or j >= n_anchor:  # Skip anchor-anchor block
                val = rng.uniform(0.0, 1.0)
                matrix[i, j] = val
                matrix[j, i] = val  # Ensure symmetry

    return matrix





def decaying_steps(T, N):
    decayed = np.linspace(1, 0, N)[::-1]# Generate a linearly spaced array in reverse order (decaying steps)
    decayed = decayed ** 2  # Squaring for more decay; adjust as needed # Apply an exponential function to introduce non-linearity (optional)
    result = T * decayed # Scale to the range [0, T]
    return result

#%%
# generate energy from the input psi using the ordered-pair convention:
# 0.5 * full matrix sum, equivalent to an i < j sum for symmetric inputs.
def gen_eng(psi_input,dij_input, wij_input):
    difference_matrix_tt = psi_input[:, np.newaxis] - psi_input[np.newaxis, :]
    difference_modulus_square_tt=np.abs(difference_matrix_tt)**2
    eng_tt=0.5*np.sum( wij_input*( (difference_modulus_square_tt-dij_input**2)**2 ) )
    return eng_tt

def gen_dij_from_points(psi_input):
    difference_matrix_tt = np.abs(psi_input[:, np.newaxis] - psi_input[np.newaxis, :])
    return difference_matrix_tt.copy()

# generate tau_ij at the CT fixed point under the ordered-pair convention
def gen_tauij(psi_input,dij_input,wij_input):
    difference_matrix_tt = psi_input[:, np.newaxis] - psi_input[np.newaxis, :]
    difference_modulus_square_tt=np.abs(difference_matrix_tt)**2
    tauij_tt=2*np.sqrt(wij_input)*(difference_modulus_square_tt-dij_input**2)
    return tauij_tt


#%%
def project_onto_disk(z, center, R): #project a point to the closest point on a disk
    # Translate z relative to the center of the disk
    z_translated = z - center
    
    # Calculate the magnitude of the translated complex number
    abs_z_translated = abs(z_translated)
    
    # If the translated z is within or on the disk, return z as is
    if abs_z_translated <= R:
        return z
    else:
        # Project z onto the boundary of the disk and translate back to the original coordinates
        z_projected = z_translated / abs_z_translated * R
        return z_projected + center


#%%
#Creates a direct sum cartisian to chiral base transform
def direct_sum_blocks(n):

  block = np.array([[1, 1j], [1, -1j]])  # Replace with your desired block
  # Create a list of n copies of the block
  blocks = [block] * n
  # Concatenate the blocks along the diagonal using block_diag
  return np.block(np.diag(blocks))

def Jacobian_matrix(n_anchor, N):
    # Create a direct sum of the blocks
    B = direct_sum_blocks(N-n_anchor)
    
    # Create the identity matrix for anchor
    A = np.eye(n_anchor)

    # Sizes of A and B
    rows_A, cols_A = A.shape
    rows_B, cols_B = B.shape

    # Create a new matrix of zeros with the size of (rows_A + rows_B, cols_A + cols_B)
    direct_sum = np.zeros((rows_A + rows_B, cols_A + cols_B))

    # Place A in the top-left corner and B in the bottom-right corner
    direct_sum[:rows_A, :cols_A] = A
    direct_sum[rows_A:, cols_A:] = B

    Jm = np.linalg.inv(direct_sum)

    return Jm.copy()
    


#%% point animation
def animation_point(psis, psi_gd):

    N_step, N = psis.shape

    # Initialize the figure and axis
    fig, ax = plt.subplots()

    # Scatter plot for animated points
    scat = ax.scatter([], [], c='blue', s=50, label="dy")

    # Scatter plot for fixed points (green dots)
    scat_gd = ax.scatter(np.real(psi_gd), np.imag(psi_gd), c='green', s=30, label="gd")

    # Set limits for the plot based on the range of `psis` and `psi_gd`
    real_min = min(np.min(np.real(psis)), np.min(np.real(psi_gd))) * 1.1
    real_max = max(np.max(np.real(psis)), np.max(np.real(psi_gd))) * 1.1
    imag_min = min(np.min(np.imag(psis)), np.min(np.imag(psi_gd))) * 1.1
    imag_max = max(np.max(np.imag(psis)), np.max(np.imag(psi_gd))) * 1.1

    ax.set_xlim(real_min, real_max)
    ax.set_ylim(imag_min, imag_max)
    ax.axhline(0, color='gray', linewidth=0.5)
    ax.axvline(0, color='gray', linewidth=0.5)

    # Labels and legend
    plt.xlabel("Real Part")
    plt.ylabel("Imaginary Part")
    plt.legend()

    # Initialization function
    def init():
        scat.set_offsets(np.empty((0, 2)))  # Initialize with empty 2D array for animated points
        return scat, scat_gd

    # Update function for animation
    def update(frame):
        x = np.real(psis[frame])
        y = np.imag(psis[frame])
        scat.set_offsets(np.c_[x, y])
        ax.set_title(f"Step {frame + 1} / {N_step}")  # Update title with step number
        return scat, scat_gd
    

    # Create the animation
    ani = animation.FuncAnimation(fig, update, frames=N_step, init_func=init, blit=False, interval=0)

    plt.show()











