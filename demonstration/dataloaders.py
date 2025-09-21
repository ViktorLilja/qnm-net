import numpy as np
from torch.utils.data import Dataset
import os


def get_cv_splits(data_dict, cv_splits=5, cv_index=0, test_fraction=0.0):
    """
    Returns train, validation and test split of the combined dataset.
    """

    # Dictionaries after split
    train_dict = {}
    val_dict   = {}
    test_dict  = {}

    # Figure out number of datapoints
    n_data = None
    for key in data_dict:
        if key == "ndata": 
            if n_data == None: n_data = data_dict[key]
            else:       assert n_data == data_dict[key]; "Some entires in the dataset dictionary have more datapoints than others"
        else:
            if n_data == None: n_data = data_dict[key].shape[0]
            else:       assert n_data == data_dict[key].shape[0]; "Some entires in the dataset dictionary have more datapoints than others"
        
    # Determine the size of the validation set
    val_size = int(n_data * (1-test_fraction) / cv_splits)

    # Preform the split
    for key in data_dict:
        if key == "ndata": continue
        
        # Split the array
        train1, val, train2, test = np.split(data_dict[key], (
            cv_index*val_size,      
            (cv_index+1)*val_size, 
            cv_splits*val_size
        ), axis=0)
        
        # Fill in new dictionaries
        train_dict[key] = np.concatenate([train1, train2], axis=0)
        val_dict[key]   = val
        test_dict[key]  = test

    return train_dict, val_dict, test_dict


class PhC_C4_Dataset(Dataset):
    def __init__(self, data_dict):
        self.data  = data_dict
        self.size  = self.data["design"].shape[0]

    def __len__(self):
        return self.size

    def __getitem__(self, idx):

        design      = self.data["design"][idx].astype(np.float32)
        frequencies = self.data["frequencies"][idx].astype(np.float32)
        S           = self.data["S"][idx].astype(np.complex64)

        return design, frequencies, S
 
 
def get_datasets(cv_splits=5, cv_index=0, test_fraction=0.0):
    """
    Creates and returns DataLoader objects for training and validation
    """
    data_path = os.path.dirname(os.path.abspath(__file__)) + "/../data/phc_dataset.npz"
    data_dict = dict(np.load(data_path)) # Wrap in dict to force load everything into RAM

    data_train, data_val, data_test = get_cv_splits(data_dict, cv_splits=cv_splits, cv_index=cv_index, test_fraction=test_fraction)

    dataset_train    = PhC_C4_Dataset(data_train)
    dataset_val      = PhC_C4_Dataset(data_val)
    dataset_test     = PhC_C4_Dataset(data_test)

    return dataset_train, dataset_val, dataset_test
