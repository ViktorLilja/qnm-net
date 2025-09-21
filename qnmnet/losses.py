import torch
from torch import nn

class Masked_S_loss(nn.Module):
    def __init__(self, loss_fn, n_port, row_mask=None, col_mask=None):
        super().__init__()

        self.n_port = n_port
        if row_mask == None: self.row_mask = torch.ones(size=(n_port,), dtype=torch.bool)
        else:                self.row_mask = torch.BoolTensor(row_mask)
        if col_mask == None: self.col_mask = torch.ones(size=(n_port,), dtype=torch.bool)
        else:                self.col_mask = torch.BoolTensor(col_mask)

        self.loss_fn = loss_fn

    def forward(self, S_pred_full, S_true_masked):
        return self.loss_fn(S_pred_full[:,:,self.row_mask,:][:,:,:,self.col_mask], S_true_masked)

class S_MSE(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, S_pred, S_true):
        loss = torch.mean(torch.square(torch.abs(S_pred - S_true)))

        return loss

class S_RMSE(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, S_pred, S_true):
        loss = torch.sqrt(torch.mean(torch.square(torch.abs(S_pred - S_true))))

        return loss


class S_MAE(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, S_pred, S_true):
        loss = torch.mean(torch.abs(S_pred - S_true))

        return loss