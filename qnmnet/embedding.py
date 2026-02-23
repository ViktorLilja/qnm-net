import torch
from torch import nn

class PortShift(nn.Module):
    """
    Neural network module for port delays. Takes design features as input and
    returns the port delays tau.

    groups can be specified to use the same port shift across multiple
    ports. For example, if groups is [0, 0, 1, 1], ports 1 and 2 will have the
    same shifts, and 3 and 4 will have the same shifts.
    """

    def __init__(self, 
            input_size, 
            n_ports,
            delay_shifts=None, 
            delay_scales=None,
            groups=None
        ):
        super().__init__()

        self.input_size = input_size
        self.n_ports    = n_ports

        if groups == None: 
            self.index_tensor = None
            self.n_distinct_ports = n_ports
        else: 
            assert len(groups) == n_ports
            self.register_buffer("index_tensor", torch.tensor(groups, dtype=torch.long))
            self.n_distinct_ports = max(groups)+1
            assert self.n_distinct_ports <= n_ports


        if delay_shifts == None: 
            delay_shifts = torch.tensor((0.0,) * self.n_distinct_ports)
        else:
            assert len(delay_shifts) == self.n_distinct_ports
            delay_shifts = torch.tensor(delay_shifts)
        self.register_buffer("delay_shifts", delay_shifts)


        if delay_scales == None: 
            delay_scales = torch.tensor((1.0,) * self.n_distinct_ports)
        else:
            assert len(delay_scales) == self.n_distinct_ports
            delay_scales = torch.tensor(delay_scales)
        self.register_buffer("delay_scales", delay_scales)


        self.net = nn.Linear(self.input_size, self.n_distinct_ports)


    def forward(self, design_features):
        
        # Predicted port delays
        tau_raw = self.net(design_features) # (None, N_distinct)

        # Apply scaling and shift
        tau = self.delay_scales * tau_raw + self.delay_shifts # (None, N_distinct)

        if self.index_tensor != None:
            tau = torch.index_select(tau, 1, self.index_tensor)

        return tau
    

class FixedPortShift(nn.Module):

    def __init__(self, 
            delays
        ):
        super().__init__()

        self.n_ports = len(delays)
        self.register_buffer("tau", torch.tensor(delays).unsqueeze(0)) # (None,N)

    def forward(self, design_features):
        return self.tau
    