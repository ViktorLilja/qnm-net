import torch
from torch import nn

class GeneralPortOverlap(nn.Module):
    """
    Port overlap model with all complex elements predicted by
    neural network.
    """

    def __init__(self,
            input_size,
            n_ports,
        ):
        super().__init__()

        self.input_size = input_size
        self.n_ports = n_ports
        self.n_outputs = 2 * self.n_ports

        self.net = nn.Linear(self.input_size, self.n_outputs)

    def forward(self, design_features):
        x = self.net(design_features)
        d_m = x[:,:self.n_ports] + 1j * x[:,self.n_ports:]

        return d_m
    

class FixedPortOverlap(nn.Module):
    """
    Port overlap model with no trainable weights. Always returns specified
    fixed port overlaps.
    """

    def __init__(self, d_m):
        super().__init__()
        if torch.is_tensor(d_m):
            if (d_m.dtype == torch.complex64): self.d_m = d_m
            else: self.d_m = d_m.to(torch.complex64) 
        else:
            self.d_m = torch.tensor(d_m, dtype=torch.complex64)

        assert(len(self.d_m.shape) == 1); "Port overlap vector must be one-dimensional"

    def forward(self, design_features):
        batched = self.d_m.repeat(design_features.shape[0], 1)
        return batched


class ModeModel(nn.Module):
    """
    Mode model for QNM-Net.

    Neural network module that predicts a background scattering matrix given
    design features and frequencies.
    """

    def __init__(self, 
            input_size,
            n_ports,
            nr_loss=True,
            omega_shift=0, omega_scale=1,
            gamma_r_scale=1,
            gamma_nr_scale=1,
            gamma_activation=torch.exp,
            port_overlap_model=None
        ):
        super().__init__()

        self.input_size = input_size
        self.n_ports = n_ports

        self.omega_shift      = omega_shift
        self.omega_scale      = omega_scale
        self.gamma_r_scale    = gamma_r_scale
        self.gamma_nr_scale   = gamma_nr_scale
        self.gamma_activation = gamma_activation

        if port_overlap_model == None: 
            self.port_overlap_model = GeneralPortOverlap(input_size, n_ports)
        else:
            self.port_overlap_model = port_overlap_model

        self.nr_loss = nr_loss
        if nr_loss: self.n_outputs = 3
        else:       self.n_outputs = 2

        self.mode_net = nn.Linear(self.input_size, self.n_outputs)
        

    def forward(self, design_features):
        
        x = self.mode_net(design_features)
        omega_m = self.omega_scale * x[:,0] + self.omega_shift
        gamma_r_m = self.gamma_r_scale * self.gamma_activation(x[:,1])
        if self.nr_loss: gamma_nr_m = self.gamma_nr_scale * self.gamma_activation(x[:,2])
        else:            gamma_nr_m = 0

        d_m = self.port_overlap_model(design_features)

        return omega_m, gamma_r_m, gamma_nr_m, d_m