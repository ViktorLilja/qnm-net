import torch
from torch import nn
from qnmnet.expansions import S_Benzaouia, S_Alpeggiani


class QNMNet(nn.Module):
    def __init__(self, 
            n_ports,
            feature_extractor=None,
            background_model=None, 
            mode_models=None, 
            embedding_model=None,
            S_formula="Benzaouia"
        ):
        super().__init__()

        self.n_ports     = n_ports

        self.feature_extractor = feature_extractor
        self.background_model  = background_model
        self.mode_models       = nn.ModuleList(mode_models)
        self.embedding_model   = embedding_model
        self.S_formula         = S_formula

        if not self.S_formula in ["Benzaouia", "Alpeggiani"]:
            raise ValueError(f'Unknown S_formula "{self.S_formula}"')


    def get_mode_count(self):
        return len(self.mode_models)


    def remove_modes(self, m_list):
        new_mode_models = []
        M = self.get_mode_count()
        for m in range(M):
            if m not in m_list: new_mode_models.append(self.mode_models[m])
        self.mode_models = nn.ModuleList(new_mode_models)


    def add_modes(self, mode_list):
        self.mode_models = self.mode_models.extend(mode_list)


    def predict_background(self, design_features, omega):
        """
        Predict the background scattering matrix C using the background model
        """

        N = self.n_ports

        # If no background is specified, use -I as proposed by Benzaouia
        if self.background_model == None: 
            C = - torch.eye(self.n_ports, dtype=torch.complex64, device=design_features.device).reshape(1,1,N,N)

        # Otherwise get C from background model
        else: 
            C = self.background_model(design_features, omega)
            if len(C.shape)   == 2: C = C.reshape((1,1,N,N)) # Add batch and frequency dimension
            elif len(C.shape) == 3: C = C.unsqueeze(1)       # Add frequency dimension
        return C


    
    def apply_port_shift(self, S, omega, tau):
        """
        Takes scattering matrix S (None,K,N,N), frequency vector omega (None,K)
        and port delays tau (None,N) and returns embedded scattering matrix. 
        """

        tau_1N     = tau.unsqueeze(1)             # (None, 1, N)
        omega_KN   = omega.unsqueeze(2)           # (None, K, 1)

        # Phase shifts for each port and frequency
        phase_KN   = torch.exp(-1j * tau_1N * omega_KN)            # (None, K, N)
        
        # Construct (None,K,N,N) matrix where element k,n1,n2 is
        # exp(1j * omega_k * tau_n1) if n1==n2, otherwize zero
        embedding = torch.diag_embed(phase_KN)                    # (None, K, N, N)

        return embedding @ S @ embedding
    

    def predict_qnms(self, design_features, disabled_modes=None):
        """
        Predict QNM frequencies and port overlaps with all mode models and
        compile the result in tensors.

        Modes can be removed from the calculation by passing a list of mode
        indices to the "disabled" argument
        """

        if disabled_modes == None: disabled_modes = []

        bs = design_features.shape[0]
        N  = self.n_ports
        M  = len(self.mode_models) - len(disabled_modes)

        # Preallocate tensors
        omega_qnm = torch.zeros(size=(bs, M),    dtype=torch.float32,   device=design_features.device)
        gamma_r   = torch.zeros(size=(bs, M),    dtype=torch.float32,   device=design_features.device)
        gamma_nr  = torch.zeros(size=(bs, M),    dtype=torch.float32,   device=design_features.device)
        D         = torch.zeros(size=(bs, N, M), dtype=torch.complex64, device=design_features.device)

        # Fill tensors by predicting one mode at a time
        m = 0
        for i, mode_model in enumerate(self.mode_models):
            
            if i in disabled_modes: continue

            omega_m, gamma_r_m, gamma_nr_m, d_m = mode_model(design_features)

            omega_qnm[:,m] = omega_m
            gamma_r[:,m]   = gamma_r_m
            gamma_nr[:,m]  = gamma_nr_m
            D[:,:,m]       = d_m

            m += 1

        return omega_qnm, gamma_r, gamma_nr, D


    def forward(self, design, omega, disabled_modes=None):

        # Feature extraction
        if self.feature_extractor == None: design_features = design
        else: design_features = self.feature_extractor(design)
        
        # Background matrix
        C = self.predict_background(design_features, omega)

        # Calculate scattering matrix
        if (self.mode_models == None):   S = C
        elif len(self.mode_models) == 0: S = C
        else:

            # Quasinormal mode frequencies, damping rates and port overlaps
            omega_qnm, gamma_r, gamma_nr, D = self.predict_qnms(design_features, disabled_modes=disabled_modes)

            if (self.S_formula == "Alpeggiani"): 
                S = S_Alpeggiani(C, omega_qnm, gamma_r, gamma_nr, D, omega)

            elif (self.S_formula == "Benzaouia"):
                S = S_Benzaouia(C, omega_qnm, gamma_r, gamma_nr, D, omega)
                
            else:
                raise Exception('Unknown S_formula.')
            
        # Apply embedding
        if self.embedding_model != None:
            tau = self.embedding_model(design_features)
            S = self.apply_port_shift(S, omega, tau)

        return S