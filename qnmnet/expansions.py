import torch

# Useful shorthands
def c(x): return torch.conj(x)                                             # Conjugate
def t(x): return torch.transpose(x, dim0=-2, dim1=-1)                      # Transpose
def h(x): return torch.conj(torch.transpose(x, dim0=-2, dim1=-1))          # Hermitian conjugate



def S_Benzaouia(C, omega_qnm, gamma_r, gamma_nr, D, omega):
    """
    Calculate the scattering matrix expansion according to Eq. (15) in
    Benzaouia (2021)
    """

    # Add frequency dimension for broadcasting
    D = D.unsqueeze(-3)                                                         # (bs,N,M) -> (bs,1,N,M)

    # Combine frequencies and dampenings to complex numbers
    omega_tilde   = omega_qnm + 1j * (gamma_r + gamma_nr)                       # (bs,M)
    omega_tilde_r = omega_qnm + 1j * gamma_r                                    # (bs,M)

    # Construct a (bs, M, M) tensor containing the element
    # omega_r_j - omega_r_i* at index (None, i, j).
    # This is done by broadcasting together tensors of shape (vs, M, 1)
    # and (bs, 1, M) along the last two dimensions,
    omega_mat     = omega_tilde_r.unsqueeze(-1)                                 # (bs,M) -> (bs,M,1)
    delta_Omega_r = t(omega_mat) - c(omega_mat)                                 # (bs,M,M)
    delta_Omega_r = delta_Omega_r.unsqueeze(-3)                                 # (bs,1,M,M)

    # Calculate M with the non-radiative loss rates
    M     = (h(D) @ D) / (1j * delta_Omega_r)                                   # (bs,1,M,N) @ (bs,1,N,N) -> (bs,1,M,M)
    M_inv = torch.inverse(M)                                                    # (bs,1,M,M)

    # Construct tensors broadcastable to shape (bs, K, M)
    omega_KM        = omega.unsqueeze(-1)                                       # (bs,K) -> (bs,K,1)
    omega_tilde_KM  = omega_tilde.unsqueeze(-2)                                 # (bs,M) -> (bs,1,M)

    # Vector with the diagonal of omega - Omega
    omega_minus_omega_tilde = omega_KM - omega_tilde_KM                         # (bs,K,M)

    # inverse of (omega - Omega)
    omega_minus_Omega_inv = torch.diag_embed(1/omega_minus_omega_tilde)         # (bs,K,M,M)

    # Unit matrix
    I = torch.eye(C.shape[-2], dtype=torch.complex64, device=C.device)

    # Construct (bs, K,N,N) S matrix by multiplying over m:s
    S = (I - 1j * D @ omega_minus_Omega_inv @ M_inv @ h(D)) @ C

    return S


# EXPERIMENTAL
def qnm_derivatives_S_Benzaouia(C, omega_qnm, gamma_r, gamma_nr, D, omega):
    """
    Calculates the analytical derivative of Benzaouias expression for the
    scattering matrix with respect to the quasinormal mode frequencies and
    loss rates. The output will be three tensors with the derivatives
    with respect to frequency, radiative loss rate and non-radiative loss rate
    respectively.
    
    The tensors are the same shape as the outputs of S_Benzaouia, except an 
    added dimension (index 2) with size equal to the number of QNM:s in the 
    expansion.

    For example, element [n,k,m,i,j] of the second output is the derivative
    of S_{ij} with respect to the radiative loss rate of mode m at frequency
    point k for the n:th sample in the batch.
    """

    # Add frequency dimension for broadcasting
    D = D[:,None,:,:]                                                           # (bs,1,N,M)

    # Combine frequencies and dampenings to complex numbers
    omega_tilde   = omega_qnm + 1j * (gamma_r + gamma_nr)                       # (bs,M)
    omega_tilde_r = omega_qnm + 1j * gamma_r                                    # (bs,M)

    # Construct a (bs, M, M) tensor containing the element
    # omega_r_j - omega_r_i* at index (None, i, j).
    # This is done by broadcasting together tensors of shape (vs, M, 1)
    # and (bs, 1, M) along the last two dimensions,
    omega_mat     = omega_tilde_r[:,:,None]                                     # (bs,M) -> (bs,M,1)
    delta_Omega_r = t(omega_mat) - c(omega_mat)                                 # (bs,M,M)
    delta_Omega_r = delta_Omega_r[:,None,:,:]                                   # (bs,1,M,M)

    # Calculate M with the non-radiative loss rates
    M      = (h(D) @ D) / (1j * delta_Omega_r)                                  # (bs,1,M,N) @ (bs,1,N,N) -> (bs,1,M,M)
    M_inv = torch.inverse(M)                                                    # (bs,1,M,M)

    # Construct tensors broadcastable to shape (bs, K, M)
    omega_KM        = omega[:,:,None]                                           # (bs, K) -> (bs, K, 1)
    omega_tilde_KM  = omega_tilde[:,None,:]                                     # (bs, M) -> (bs, 1, M)

    # Vector with the diagonal of omega - Omega
    omega_minus_omega_tilde = omega_KM - omega_tilde_KM                         # (bs, K, M)

    # inverse of (omega - Omega)
    omega_minus_Omega_inv = torch.diag_embed(1 / omega_minus_omega_tilde)       # (bs,K,M,M)

    # Reshape for upcoming broadcast
    omega = omega[:,:,None,None,None]                                           # (bs,K) -> (bs,K,1,1,1)
    delta_Omega_r = delta_Omega_r[:,:,None,:,:]                                 # (bs,1,M,M) -> (bs,1,1,M,M)
    omega_tilde_j = omega_tilde[:,None,None,None,:]                             # (bs,M) -> (bs,1,1,1,M)

    # Kronecker deltas for different indices
    M_modes = omega_qnm.shape[1]
    delta_mj = torch.eye(M_modes, device=omega.device)[None,None,:,None,:]      # (1,1,M,1,M)
    delta_im = torch.eye(M_modes, device=omega.device)[None,None,:,:,None]      # (1,1,M,M,1)

    # Calculate derivatices (these expressions were derived analytically)
    left_matrix  = (1j * D @ omega_minus_Omega_inv @ M_inv)[:,:,None,:,:]       # (bs,K,1,N,M)
    right_matrix = (omega_minus_Omega_inv @ M_inv @ h(D) @ C)[:,:,None,:,:]     # (bs,K,1,M,N)

    A_omega_m     = -      (delta_mj - delta_im) * (omega - omega_tilde_j) / delta_Omega_r -      delta_mj
    A_gamma_r_m   = - 1j * (delta_mj + delta_im) * (omega - omega_tilde_j) / delta_Omega_r - 1j * delta_mj
    A_gammar_nr_m =                                                                        - 1j * delta_mj

    dS_domega    = left_matrix @ (M * A_omega_m)     @ right_matrix
    dS_dgamma_r  = left_matrix @ (M * A_gamma_r_m)   @ right_matrix
    dS_dgamma_nr = left_matrix @ (M * A_gammar_nr_m) @ right_matrix

    return dS_domega, dS_dgamma_r, dS_dgamma_nr



def S_Alpeggiani(C, omega_qnm, gamma_r, gamma_nr, D, omega):
    """
    Calculate the scattering matrix expansion according to Eq. (26) in
    Alpeggiani (2017)
    """
    
    # Combine frequencies and dampenings to complex numbers
    omega_tilde   = omega_qnm + 1j * (gamma_r + gamma_nr)
    omega_tilde_r = omega_qnm + 1j * gamma_r

    # Construct a (bs, M, M) tensor containing the element
    # omega_r_mprime - omega_r_m* at index (bs, m, mprime).
    # This is done by broadcasting together tensors of shape (bs, M, 1)
    # and (bs, 1, M) along the last two dimensions,
    omega_mat  = omega_tilde_r.unsqueeze(2)                                     # (bs,M) -> (bs,M,1)
    delta_Omega_r = t(omega_mat) - c(omega_mat)                                 # (bs,M,M)

    # # Compute coupling matrix
    Q = 1j * (h(D) @ D) / delta_Omega_r                                         # (bs,M,N) @ (bs,N,M) = (bs,M,M)

    # Compute M coefficients lambda_m according to Alpeggiani 2017
    X = C @ c(D).unsqueeze(1) @ torch.inverse(c(Q)).unsqueeze(1)                # (bs,K,N,N) @ (bs,1,N,M) @ (bs,1,M,M) = (bs,1,K,N,M)                        
    Lambda = (h(X) @ X) / (h(X) @ D.unsqueeze(1))                               # (bs,K,M,N) @ (bs,K,N,M) = (bs,K,M,M)

    # Extract only diagonal
    lam = torch.diagonal(Lambda, offset=0, dim1=-2, dim2=-1)                    # (bs,K,M,M) -> (bs,K,M)

    # Construct tensors broadcastable to shape (bs, K, M)
    omega_KM       = omega.unsqueeze(2)                                         # (bs, K) -> (bs, K, 1)
    omega_tilde_KM = omega_tilde.unsqueeze(1)                                   # (bs, M) -> (bs, 1, M)

    # Construct (bs,K,M,M) pole matrix by broadcasting together tensors
    # to shape (bs,K,M), then use this as diagonal part of final tensor
    pole_matrix = torch.diag_embed(lam / (omega_KM - omega_tilde_KM))           # (bs,K,M) -> (bs,K,M,M)

    # Add frequency dimension for broadcasting
    D = D.unsqueeze(1)                                                          # (bs,N,M) -> (bs,1,N,M)

    # Construct (bs, K,N,N) S matrix by multiplying over m:s        
    S = C + 1j * (D @ pole_matrix @ t(D))

    return S