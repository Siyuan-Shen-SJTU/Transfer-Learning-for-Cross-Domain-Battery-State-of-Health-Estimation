"""Frozen CNN and token Transformer regressors used for battery SOH prediction."""

import torch
from torch import nn


class SourceRegressor(nn.Module):
    def __init__(self, tab_dim: int, cluster_emb_dim: int, num_clusters: int, hidden_sizes: list[int], dropout: float,
                 trans_n_layers: int = 3, trans_n_heads: int = 4, trans_d_model: int = 128, trans_dim_feedforward: int = 512, trans_dropout: float = 0.1):
        super().__init__()
        self.tab_dim = tab_dim
        self.trans_d_model = trans_d_model
        self.cnn = nn.Conv1d(in_channels=1, out_channels=trans_d_model, kernel_size=3, padding=1)
        self.pos_emb = nn.Parameter(torch.zeros(1, tab_dim, trans_d_model))
        self.cluster_emb = nn.Embedding(num_clusters, cluster_emb_dim)
        if trans_d_model % trans_n_heads != 0 or (trans_n_heads % 2 != 0):
            chosen = None
            for candidate in [16, 8, 4, 2]:
                if candidate <= trans_d_model and (trans_d_model % candidate == 0):
                    chosen = candidate
                    break
            if chosen is None:
                chosen = 2
            trans_n_heads = chosen
        encoder_layer = nn.TransformerEncoderLayer(d_model=trans_d_model, nhead=trans_n_heads, dim_feedforward=trans_dim_feedforward, dropout=trans_dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=trans_n_layers)
        in_dim = trans_d_model + cluster_emb_dim
        layers = []
        for h in hidden_sizes:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.LayerNorm(h))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(dropout))
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)
        nn.init.kaiming_uniform_(self.cnn.weight, nonlinearity='relu')
        if self.cnn.bias is not None:
            nn.init.zeros_(self.cnn.bias)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def get_tab_emb(self, x_tab):
        b, td = x_tab.shape
        assert td == self.tab_dim, f"Expected tab_dim {self.tab_dim}, got {td}"
        x_in = x_tab.unsqueeze(1)
        x_conv = self.cnn(x_in)
        x_proj = x_conv.permute(0,2,1).contiguous()
        x_proj = x_proj + self.pos_emb[:, :td, :].to(x_proj.device)
        trans_out = self.transformer(x_proj)
        tab_emb = trans_out.mean(dim=1)
        return tab_emb

    def forward(self, x_tab, cluster_ids):
        tab_emb = self.get_tab_emb(x_tab)
        cl_emb = self.cluster_emb(cluster_ids)
        x = torch.cat([tab_emb, cl_emb], dim=1)
        out = self.net(x)
        return out.squeeze(1)


class DomainClassifier(nn.Module):
    def __init__(self, in_dim: int, hidden: list[int]):
        super().__init__()
        layers: list[nn.Module] = []
        previous = in_dim
        for size in hidden:
            layers.extend([nn.Linear(previous, size), nn.ReLU(inplace=True), nn.Dropout(0.2)])
            previous = size
        layers.append(nn.Linear(previous, 2))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class SOHNet_Token(nn.Module):
    def __init__(
        self,
        tab_dim: int,
        cluster_emb_dim: int,
        num_clusters: int,
        hidden_sizes: list[int],
        dropout: float,
        trans_n_layers: int,
        trans_n_heads: int,
        trans_d_model: int,
        trans_dim_feedforward: int,
        trans_dropout: float,
    ):
        super().__init__()
        self.tab_dim = tab_dim
        self.token_proj = nn.Linear(1, trans_d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, tab_dim, trans_d_model))
        self.cluster_emb = nn.Embedding(max(1, num_clusters), cluster_emb_dim)
        encoder = nn.TransformerEncoderLayer(
            d_model=trans_d_model,
            nhead=trans_n_heads,
            dim_feedforward=trans_dim_feedforward,
            dropout=trans_dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder, num_layers=trans_n_layers)
        layers: list[nn.Module] = []
        # Public candidate B encodes this directly in net.0.weight:
        # 112 inputs = 96 pooled Transformer channels + 16 cluster channels.
        in_dim = trans_d_model + cluster_emb_dim
        for size in hidden_sizes:
            layers.extend([nn.Linear(in_dim, size), nn.LayerNorm(size), nn.ReLU(inplace=True), nn.Dropout(dropout)])
            in_dim = size
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x_tab, cluster_ids):
        tokens = self.token_proj(x_tab.unsqueeze(-1)) + self.pos_emb[:, : x_tab.shape[1], :]
        tab_embedding = self.transformer(tokens).mean(dim=1)
        cluster_embedding = self.cluster_emb(cluster_ids)
        return self.net(torch.cat([tab_embedding, cluster_embedding], dim=1)).squeeze(1)
