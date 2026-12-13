"""Text encoders and the text / image / fusion classifiers.

Both text encoders give a 300-d vector, so the fusion head is the same whichever one is used.
"""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

IMAGE_DIM = 512  # cached ResNet18 feature size
TEXT_DIM = 300  # output size of both text encoders


# Text encoders: token ids in, one 300-d vector per tweet out

class TextCNN(nn.Module):
    """Kim (2014) style CNN: 3/4/5-wide convolutions, max-pooled over the real tokens."""

    def __init__(self, vocab_size, emb_dim=128, num_filters=100, kernel_sizes=(3, 4, 5)):
        """Embedding plus one Conv1d per kernel size."""
        super().__init__()
        assert num_filters * len(kernel_sizes) == TEXT_DIM
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.convs = nn.ModuleList(nn.Conv1d(emb_dim, num_filters, k) for k in kernel_sizes)
        self.out_dim = TEXT_DIM

    def forward(self, tokens, lengths):
        """Max-pool each convolution over the real tokens and concatenate."""
        x = self.embedding(tokens).transpose(1, 2)  # (batch, emb, time)
        pooled = []
        for conv in self.convs:
            h = torch.relu(conv(x))  # (batch, filters, time - k + 1)
            k = conv.kernel_size[0]
            # only pool over windows inside the tweet (at least one). lengths live on the CPU for the LSTM
            valid = (lengths.to(h.device) - k + 1).clamp(min=1)
            mask = torch.arange(h.size(2), device=h.device)[None, :] < valid[:, None]
            pooled.append(h.masked_fill(~mask[:, None, :], float("-inf")).amax(dim=2))
        return torch.cat(pooled, dim=1)


class BiLSTMEncoder(nn.Module):
    """One-layer BiLSTM, returns the last forward and backward hidden states."""

    def __init__(self, vocab_size, emb_dim=128, hidden=TEXT_DIM // 2):
        """Embedding plus a one-layer bidirectional LSTM."""
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(emb_dim, hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.out_dim = 2 * hidden

    def forward(self, tokens, lengths):
        """Pack the padded batch and return both final hidden states."""
        packed = pack_padded_sequence(self.embedding(tokens), lengths.cpu(), batch_first=True,
                                      enforce_sorted=False)
        _, (h_n, _) = self.lstm(packed)  # h_n: (2, batch, hidden)
        return torch.cat([h_n[0], h_n[1]], dim=1)


# The classifier used by every learned model, and helpers to build or rebuild one

class Classifier(nn.Module):
    """Text-only, image-only or concat fusion, all with the same MLP head."""

    def __init__(self, num_classes, text_encoder=None, use_image=False, hidden=256, dropout=0.5):
        """MLP head on top of the text features, the image features or both."""
        super().__init__()
        assert text_encoder is not None or use_image
        self.text_encoder, self.use_image = text_encoder, use_image
        in_dim = (text_encoder.out_dim if text_encoder is not None else 0) + (IMAGE_DIM if use_image else 0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_dim, hidden), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, num_classes))

    def forward(self, tokens, lengths, image):
        """Concatenate whichever inputs the model uses and classify."""
        parts = []
        if self.use_image:
            parts.append(image)
        if self.text_encoder is not None:
            parts.append(self.text_encoder(tokens, lengths))
        return self.head(torch.cat(parts, dim=1))


def build_model(kind, num_classes, vocab_size=None, text_encoder="textcnn", emb_dim=128, hidden=256,
                dropout=0.5):
    """kind: 'text', 'image' or 'fusion'."""
    encoder = None
    if kind in ("text", "fusion"):
        encoder = {"textcnn": TextCNN, "bilstm": BiLSTMEncoder}[text_encoder](vocab_size, emb_dim)
    return Classifier(num_classes, encoder, use_image=kind in ("image", "fusion"), hidden=hidden,
                      dropout=dropout)


def model_from_checkpoint(checkpoint):
    """Rebuild a trained model from a best.pt checkpoint, or None for the majority baseline (no weights)."""
    if "majority_class" in checkpoint:
        return None
    cfg, vocab = checkpoint["config"], checkpoint["vocab"]
    model = build_model(cfg["model"], len(checkpoint["labels"]), len(vocab) if vocab else None,
                        cfg["text_encoder"] or "textcnn", cfg["emb_dim"], cfg["hidden"], cfg["dropout"])
    model.load_state_dict(checkpoint["state_dict"])
    return model


def count_trainable(model):
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
