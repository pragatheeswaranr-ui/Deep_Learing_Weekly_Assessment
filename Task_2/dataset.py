
import pandas as pd
import torch
from torch.utils.data import Dataset


class CsvDataset(Dataset):

    def __init__(self, file_path):
        data = pd.read_csv(file_path)

        self.X = torch.tensor(
            data.drop("target", axis=1).values,
            dtype=torch.float32
        )

        self.y = torch.tensor(
            data["target"].values,
            dtype=torch.float32
        ).view(-1, 1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, index):
        return self.X[index], self.y[index]
