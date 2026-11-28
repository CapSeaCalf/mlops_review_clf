import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


def make_norm(kind: str | None, dim: int) -> nn.Module:
    if kind == "batch":
        return nn.BatchNorm1d(dim)
    if kind == "layer":
        return nn.LayerNorm(dim)
    return nn.Identity()


class BiGRUClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        emb_dim: int = 300,
        num_classes: int = 3,
        hidden_size: int = 256,
        num_layers: int = 2,
        head_dims: tuple[int, ...] | list[int] = (256, 128, 64),
        emb_dropout: float = 0.2,
        rnn_dropout: float = 0.2,
        head_dropout: float = 0.3,
        norm: str | None = "batch",
        freeze_emb: bool = True,
        pad_idx: int = 0,
        emb_matrix: torch.Tensor | None = None,
    ):
        super().__init__()
        if emb_matrix is not None:
            self.embedding = nn.Embedding.from_pretrained(
                emb_matrix, freeze=freeze_emb, padding_idx=pad_idx
            )
        else:
            self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
            self.embedding.weight.requires_grad = not freeze_emb

        self.emb_dropout = nn.Dropout(emb_dropout)
        self.gru = nn.GRU(
            emb_dim,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=rnn_dropout if num_layers > 1 else 0.0,
        )

        layers, in_dim = [nn.Dropout(head_dropout)], 4 * hidden_size
        for d in head_dims:
            layers += [
                nn.Linear(in_dim, d),
                make_norm(norm, d),
                nn.ReLU(),
                nn.Dropout(head_dropout),
            ]
            in_dim = d
        layers.append(nn.Linear(in_dim, num_classes))
        self.fc = nn.Sequential(*layers)

        for name, p in self.gru.named_parameters():
            if "weight_hh" in name:
                nn.init.orthogonal_(p)
            elif "weight_ih" in name:
                nn.init.xavier_uniform_(p)
            elif "bias" in name:
                nn.init.zeros_(p)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        emb = self.emb_dropout(self.embedding(x))
        packed = pack_padded_sequence(
            emb, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        out, _ = self.gru(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.size(1))

        lens = lengths.to(x.device)
        mask = (torch.arange(x.size(1), device=x.device)[None, :] < lens[:, None]).unsqueeze(-1)
        mean_pool = (out * mask).sum(1) / lens.unsqueeze(1).clamp(min=1)
        max_pool = out.masked_fill(~mask, torch.finfo(out.dtype).min).max(1).values

        h = torch.cat([mean_pool, max_pool], dim=1)
        return self.fc(h)