import torch
from torch.utils.data import Dataset


class SequenceDataset(Dataset):

    def __init__(
        self,
        X,
        baseline,
        y
    ):

        self.X = torch.tensor(
            X,
            dtype=torch.float32
        )

        self.baseline = torch.tensor(
            baseline,
            dtype=torch.float32
        )

        self.y = torch.tensor(
            y,
            dtype=torch.float32
        )


    def __len__(self):

        return len(self.X)


    def __getitem__(self, idx):

        return (
            self.X[idx],
            self.baseline[idx],
            self.y[idx]
        )
