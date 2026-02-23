import torch
from torch import nn


class FixedConstant(nn.Module):
    """
    Fixed constant matrix with no trainable parameters
    """

    def __init__(self, C):
        super().__init__()

        self.register_buffer("C_matrix",
            torch.tensor(C, dtype=torch.complex64)
        )

    def forward(self, design_features, omega):
        
        C = self.C_matrix.unsqueeze(0)           # (1, N, N)
        C = C.unsqueeze(0)                       # (1, 1, N, N)
        C = C.expand(-1, omega.shape[1], -1, -1) # (1, K, N, N)
        
        return C


class Constant2x2Symmetric(nn.Module):
    """
    Constant background model for a 2-port mirror symmetric and reciprocal device.

    C is given by C = [[r, t], [t, r]], where
    
    r = i sin(phi) * exp(i phi)

    t =   cos(phi) * exp(i phi)
    
    for a neural-network-predicted constant phi.

    """

    def __init__(self, input_size):
        super().__init__()

        self.input_size = input_size
        self.net = nn.Linear(self.input_size, 1)


    def forward(self, design_features, omega):
        
        phi = self.net(design_features) # (n_batch, 1)

        r   = 1j * torch.sin(phi) * torch.exp(1j*phi)   # (n_batch, 1)
        t   = torch.cos(phi)      * torch.exp(1j*phi)   # (n_batch, 1)
        
        C_row_1 = torch.stack((r, t), axis=-1)          # (n_batch, 2)
        C_row_2 = torch.stack((t, r), axis=-1)          # (n_batch, 2)
        C = torch.stack((C_row_1, C_row_2), axis=-1)    # (n_batch, 2, 2)

        C.unsqueeze(1)                                  # (n_batch, 1, 2, 2)
        C = C.repeat(1, omega.shape[1], 1, 1)           # (n_batch, K, 2, 2)

        return C
    

class Interpolated2x2Symmetric(nn.Module):
    """
    Background model for a 2-port mirror symmetric and reciprocal device.

    At each frequency, C is given by C = [[r, t], [t, r]], with
    
    r = i sin(alpha) * exp(i alpha)

    t =   cos(alpha) * exp(i alpha)

    where alpha is an linearly interpolated function of frequency, defined by
    learned values at predefined control frequencies.
    """

    def __init__(self, input_size, control_omega):
        super().__init__()

        self.input_size        = input_size
        self.register_buffer("control_omega",
            torch.tensor(control_omega)
        )
        self.register_buffer("control_omega_pad",
            torch.concat((self.control_omega[:1], self.control_omega, self.control_omega[-1:]))
        )
        self.n_control = len(self.control_omega)

        self.net = nn.Linear(self.input_size, self.n_control)


    def interpolate(self, control_alpha, omega):
        # Matrix containing the signed distances between the old and new x values
        # (...,Nprime,N)
        signed_dist = self.control_omega_pad[None,:] - omega[...,:,None]

        # Matrix with True where distance is negative and their right neighbors
        left_mask  = (signed_dist < 0)[...,:-2]
        left_mask[...,0] = True

        # Matrix with True where distance is positive and their left neighbors
        right_mask = (signed_dist > 0)[...,2:]
        right_mask[...,-1] = True

        # Matrix with True at pairs of distances where left one is negative
        # and right one is positive (selects x:s to the left and right of each xnew)
        mask = torch.logical_and(left_mask, right_mask)

        # Calculate distances to neighboring points
        signed_dist[signed_dist==0] = 1 # If x and xnew overlap
        neighbor_dist = torch.abs(signed_dist[...,1:-1] * mask)
        total_dist = torch.sum(neighbor_dist, axis=-1, keepdims=True) 

        # Weight of points based on their distances
        weights = (total_dist - neighbor_dist) / total_dist
        weights[weights==0] = 1
        weights = weights*mask

        alpha = weights @ control_alpha[...,:,None]

        return alpha[...,0]

    def forward(self, design_features, omega):

        control_alpha = self.net(design_features)           # (n_batch, n_control)
        alpha = self.interpolate(control_alpha, omega)      # (nbatch, K)

        r   = 1j * torch.sin(alpha) * torch.exp(1j*alpha)   # (n_batch, K)
        t   = torch.cos(alpha)      * torch.exp(1j*alpha)   # (n_batch, K)
        
        C_row_1 = torch.stack((r, t), axis=-1)              # (n_batch, K, 2)
        C_row_2 = torch.stack((t, r), axis=-1)              # (n_batch, K, 2)
        C = torch.stack((C_row_1, C_row_2), axis=-1)        # (n_batch, K, 2, 2)

        return C

    

class ConstantNxN(nn.Module):
    """
    General constant background matrix for reciprocal device with arbtrary 
    number of ports.

    C is a constant symmetric (C^T = C) matrix with each independent element
    predicted by a neural network
    """

    def __init__(self, input_size, n_ports):
        super().__init__()

        self.input_size = input_size
        self.n_ports = n_ports

        self.elements = n_ports * (1+n_ports) // 2 # Number of independent elements of symmetric matrix
        self.outputs  = self.elements * 2          # Each element has real and imaginary part


        self.net = nn.Linear(input_size, self.outputs)


    def forward(self, design_features, omega):

        x = self.net(design_features)

        # Convert array into a complex vector
        re_C, im_C = torch.split(x, [self.elements, self.elements], dim=-1)
        C_flat     = torch.complex(re_C, im_C)

        # Create a matrix of zeros to fill with elements
        batch_size = design_features.shape[0]
        C = torch.zeros((batch_size, self.n_ports, self.n_ports), dtype=torch.complex64, device=design_features.device)

        # Iterate over off diagonals and fill in elements
        used_element_count = 0
        for i_diag in range(0, self.n_ports):
            diag_length = self.n_ports - i_diag

            # Extract elements to put on this off-diagonal
            diag_elems  = C_flat[:,used_element_count:used_element_count+diag_length]
            used_element_count += diag_length

            # Insert upper off-diagonal
            C += torch.diag_embed(diag_elems, offset=i_diag)

            # Insert lower off-diagonal (if this is not the main diagonal)
            if (i_diag > 0): C += torch.diag_embed(diag_elems, offset=-i_diag)

        # Add frequency dimension
        C = C.unsqueeze(1)
        C = C.expand(-1, omega.shape[1], -1, -1)

        return C