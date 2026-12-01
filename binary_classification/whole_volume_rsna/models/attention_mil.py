import json
import os

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np

class GatedAttentionMIL(nn.Module):
    def __init__(self, in_dim=512, M=128, L=128, dropout=0.3):
        super().__init__()
        self.project = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_dim, M), nn.ReLU())
        self.attention_V = nn.Sequential(nn.Linear(M, L), nn.Tanh())
        self.attention_U = nn.Sequential(nn.Linear(M, L), nn.Sigmoid())
        self.attention_w = nn.Linear(L, 1)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(M, 1))

    def forward(self, x):
        H = self.project(x.squeeze(0))
        A = self.attention_w(self.attention_V(H) * self.attention_U(H))
        A = F.softmax(A.transpose(1, 0), dim=1)
        Z = torch.mm(A, H)
        logit = self.classifier(Z).squeeze()
        return logit, A.squeeze(0)



class AttentionMILDataset(Dataset):
    def __init__(self, path_dir, file="embeddings.npy", split="train"):
        self.data = np.load(os.path.join(path_dir, file), allow_pickle=True).item()
        self.uids = [uid for uid, item in self.data.items() if item["split"] == split]

    def __len__(self):
        return len(self.uids)

    def __getitem__(self, idx):
        uid = self.uids[idx]
        embedding = torch.tensor(self.data[uid]["embedding"], dtype=torch.float32)
        label = torch.tensor(self.data[uid]["label"], dtype=torch.float32)
        return embedding, label, uid


def build_mil_loader(path_dir, file="embeddings.npy",split="train",batch_size=1,num_workers=0):
    dataset = AttentionMILDataset(path_dir=path_dir,file= file, split = split)

    if split == "train":
        return DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    else:
        return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)




def train_MIL():
    pass




