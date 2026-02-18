"""
CSE556 NLP - Assignment 2, Question 1
Named Entity Recognition (Location) using BiLSTM

Architecture : Bidirectional LSTM  (PyTorch nn.LSTM)
Choice stated: BiLSTM — bidirectional context is critical for NER because
               entity boundaries depend on both left and right context.
Embeddings   : GloVe-100d  and  fastText-300d  (pretrained, frozen)
Variants     : L ∈ {1, 2, 3}  →  6 models total
Metrics      : FreeMatch-F1  |  Strict Exact Match (EM)
               Padded positions are excluded from BOTH metrics.

Hyperparameters (see HPARAMS dict below):
  hidden_size=128, dropout=0.33, optimizer=Adam, lr=1e-3,
  weight_decay=1e-4, batch_size=32, num_epochs=30,
  grad_clip=5.0, patience=7, lr_decay=0.97 (exponential)

Deliverables produced automatically:
  best_model_<embedding>_L<n>.pt   saved checkpoint of best variant
  vocab.pkl                         saved vocabulary (needed for inference)
  output.jsonl                      predictions on test_data.jsonl
  curves_<name>.png                 per-model training/val curves
  curves_glove_all.png              GloVe L1/L2/L3 combined
  curves_fasttext_all.png           fastText L1/L2/L3 combined
  curves_all.png                    all 6 combined

Usage
-----
  # Train all 6 variants (default paths):
      python part1.py

  # Custom paths:
      python part1.py --train train_data.jsonl --val val_data.jsonl \
                      --glove glove.6B.100d.txt --ft wiki-news-300d-1M.vec

  # Inference only (after training):
      python part1.py --infer \
          --model best_model_fastText_L1.pt \
          --vocab vocab.pkl \
          --input test_data.jsonl \
          --output output.jsonl
"""

import argparse
import collections
import glob
import json
import os
import pickle
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import Dataset, DataLoader


# =============================================================================
# CONSTANTS
# =============================================================================
LABEL2ID   = {"O": 0, "B-LOC": 1, "I-LOC": 2}
ID2LABEL   = {v: k for k, v in LABEL2ID.items()}
NUM_LABELS = 3
PAD_TOKEN  = "<PAD>"
UNK_TOKEN  = "<UNK>"
PAD_LABEL  = -100          # CrossEntropyLoss ignores this index → pads excluded

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =============================================================================
# HYPERPARAMETERS  (printed in full at runtime for the report)
# =============================================================================
HPARAMS = {
    "hidden_size"   : 128,    # LSTM hidden units per direction
    "dropout"       : 0.33,   # applied to embeddings + between LSTM layers
    "learning_rate" : 1e-3,
    "weight_decay"  : 1e-4,   # L2 penalty in Adam
    "batch_size"    : 32,
    "num_epochs"    : 30,
    "grad_clip"     : 5.0,    # gradient clipping (prevents exploding gradients)
    "patience"      : 7,      # early-stopping on val FM-F1
    "lr_decay"      : 0.97,   # ExponentialLR gamma per epoch
    "glove_dim"     : 100,
    "fasttext_dim"  : 300,
    "seed"          : 42,
    # ── Embedding fine-tuning (HIGH IMPACT improvement) ───────────────
    # Set to True to unfreeze embeddings after warmup_epochs
    # Expected gain: +2-5 F1 points (embeddings adapt to NER task)
    "finetune_embeddings": True,
    "warmup_epochs"      : 3,    # epochs to train with frozen embeddings
    "embedding_lr"       : 1e-4,  # lower LR for embedding fine-tuning
}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(HPARAMS["seed"])


# =============================================================================
# DATA LOADING
# =============================================================================
def load_jsonl(path: str, require_labels: bool = True) -> list[dict]:
    """
    Load a .jsonl file.  Each line must have 'id' and 'tokens'.
    If require_labels=False, the 'labels' field is optional (test set).
    """
    samples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if require_labels and "labels" not in obj:
                raise ValueError(f"Missing 'labels' field in: {obj.get('id','?')}")
            samples.append(obj)
    return samples


# =============================================================================
# VOCABULARY
# =============================================================================
class Vocabulary:
    """Token → integer id.  PAD=0, UNK=1."""

    def __init__(self):
        self.token2id: dict = {PAD_TOKEN: 0, UNK_TOKEN: 1}
        self.id2token: dict = {0: PAD_TOKEN, 1: UNK_TOKEN}

    def build(self, sentences: list[list[str]], min_freq: int = 1):
        # Keep original case — critical for NER!
        freq = collections.Counter(
            tok for sent in sentences for tok in sent
        )
        for tok, cnt in freq.items():
            if cnt >= min_freq and tok not in self.token2id:
                idx = len(self.token2id)
                self.token2id[tok] = idx
                self.id2token[idx] = tok

    def __len__(self) -> int:
        return len(self.token2id)

    def encode(self, token: str) -> int:
        # IMPORTANT: Keep original case — capitalization is crucial for NER
        # (e.g., "Delhi" vs "delhi", "May" vs "may")
        return self.token2id.get(token, self.token2id[UNK_TOKEN])


# =============================================================================
# DATASET & COLLATE
# =============================================================================
class NERDataset(Dataset):
    """
    PyTorch Dataset for NER.
    has_labels=False → used for test_data.jsonl which has no 'labels' field.
    """

    def __init__(self, samples: list[dict], vocab: Vocabulary, has_labels: bool = True):
        self.samples    = samples
        self.vocab      = vocab
        self.has_labels = has_labels

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s         = self.samples[idx]
        token_ids = [self.vocab.encode(t) for t in s["tokens"]]
        # Only access s["labels"] if this split actually has labels
        label_ids = [LABEL2ID[l] for l in s["labels"]] if self.has_labels \
                    else [0] * len(token_ids)       # dummy — never used in loss/metrics
        return token_ids, label_ids, s


def collate_fn(batch):
    """Pad variable-length sequences within a batch."""
    token_seqs, label_seqs, raws = zip(*batch)
    lengths = [len(t) for t in token_seqs]
    max_len = max(lengths)

    pad_tok = torch.zeros(len(batch), max_len, dtype=torch.long)
    pad_lbl = torch.full((len(batch), max_len), PAD_LABEL, dtype=torch.long)

    for i, (toks, labs) in enumerate(zip(token_seqs, label_seqs)):
        L = len(toks)
        pad_tok[i, :L] = torch.tensor(toks, dtype=torch.long)
        pad_lbl[i, :L] = torch.tensor(labs, dtype=torch.long)

    return pad_tok, pad_lbl, torch.tensor(lengths, dtype=torch.long), list(raws)


# =============================================================================
# MODEL : BiLSTM TAGGER
# =============================================================================
class BiLSTMTagger(nn.Module):
    """
    Bidirectional LSTM sequence tagger for BIO NER.

    Architecture
    ────────────
    token_ids (B, T)
      → nn.Embedding  [pretrained GloVe / fastText, frozen]
      → Dropout(dropout)
      → nn.LSTM(bidirectional=True, num_layers=L)
           inter-layer dropout applied automatically when L > 1
      → Dropout(dropout)
      → nn.Linear(2 * hidden_size → num_classes)
    logits (B, T, C)  ──►  argmax → predicted BIO labels
    """

    def __init__(
        self,
        vocab_size      : int,
        embed_dim       : int,
        hidden_size     : int,
        num_layers      : int,
        num_classes     : int   = NUM_LABELS,
        dropout         : float = 0.33,
        pad_idx         : int   = 0,
        embedding_matrix: np.ndarray | None = None,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers  = num_layers

        # ── Embedding ──────────────────────────────────────────────────────
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        if embedding_matrix is not None:
            self.embedding.weight = nn.Parameter(
                torch.tensor(embedding_matrix, dtype=torch.float32),
                requires_grad=False,   # keep pretrained vectors frozen
            )
        self.embed_drop = nn.Dropout(p=dropout)

        # ── Stacked BiLSTM ─────────────────────────────────────────────────
        self.bilstm = nn.LSTM(
            input_size    = embed_dim,
            hidden_size   = hidden_size,
            num_layers    = num_layers,
            batch_first   = True,
            bidirectional = True,
            dropout       = dropout if num_layers > 1 else 0.0,
        )

        # ── Classifier head ────────────────────────────────────────────────
        self.out_drop = nn.Dropout(p=dropout)
        self.fc       = nn.Linear(2 * hidden_size, num_classes)

        self._init_weights()

    # ── Weight initialisation ──────────────────────────────────────────────
    def _init_weights(self):
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)
        for name, param in self.bilstm.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param.data)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param.data)
            elif "bias" in name:
                param.data.zero_()
                # Forget-gate bias = 1 → better long-range memory retention
                n = param.size(0)
                param.data[n // 4 : n // 2].fill_(1.0)

    # ── Forward pass ───────────────────────────────────────────────────────
    def forward(self, token_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        token_ids : (B, T)  padded token indices
        lengths   : (B,)    actual sequence lengths (for packing)

        Returns
        -------
        logits    : (B, T, C)
        """
        emb    = self.embed_drop(self.embedding(token_ids))        # (B, T, D)
        packed = pack_padded_sequence(
            emb, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        out, _ = self.bilstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True)        # (B, T, 2H)
        logits = self.fc(self.out_drop(out))                       # (B, T, C)
        return logits


# =============================================================================
# EVALUATION METRICS
# =============================================================================
def extract_entities(label_seq: list[str]) -> set[tuple]:
    """Extract (start, end_inclusive, type) entity spans from a BIO sequence."""
    entities, i = set(), 0
    while i < len(label_seq):
        if label_seq[i].startswith("B-"):
            etype, j = label_seq[i][2:], i + 1
            while j < len(label_seq) and label_seq[j] == f"I-{etype}":
                j += 1
            entities.add((i, j - 1, etype))
            i = j
        else:
            i += 1
    return entities


def freematch_f1(
    gold_list: list[list[str]],
    pred_list: list[list[str]],
) -> tuple[float, float, float]:
    """
    FreeMatch-F1 (token-level, as defined in class).

    Only non-O tokens participate:
      TP : gold non-O  AND  pred == gold
      FP : pred non-O  AND  (gold is O  OR  pred != gold)
      FN : gold non-O  AND  (pred is O  OR  pred != gold)

    Padded positions are excluded because callers only pass the
    valid-length portion of each sequence (length = actual token count).

    Returns (precision, recall, f1).
    """
    tp = fp = fn = 0
    for gold, pred in zip(gold_list, pred_list):
        for g, p in zip(gold, pred):
            if   g != "O" and p == g  : tp += 1
            elif g == "O" and p != "O": fp += 1
            elif g != "O" and p == "O": fn += 1
            elif g != "O" and p != g  : fp += 1; fn += 1
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def strict_exact_match(
    gold_list: list[list[str]],
    pred_list: list[list[str]],
) -> float:
    """
    Strict Exact Match (span-level, as defined in class).

    A predicted entity span is counted as correct ONLY if its
    (start, end, type) matches a gold span exactly — partial overlaps
    do NOT count.

    EM = # exactly matched gold spans / # total gold spans

    Edge case: if there are no gold entities, EM = 1.0 (perfect).
    """
    total = correct = 0
    for gold, pred in zip(gold_list, pred_list):
        g_ents = extract_entities(gold)
        p_ents = extract_entities(pred)
        total   += len(g_ents)
        correct += len(g_ents & p_ents)
    # Fix edge case: no entities → perfect match
    return 1.0 if total == 0 else correct / total


# =============================================================================
# TRAIN / EVALUATE HELPERS
# =============================================================================
def run_epoch(
    model    : BiLSTMTagger,
    loader   : DataLoader,
    criterion: nn.CrossEntropyLoss,
    optimizer: optim.Optimizer | None = None,
    grad_clip: float = 5.0,
    training : bool  = True,
) -> tuple[float, list, list]:
    """
    One full pass over *loader*.
    Padding positions contribute nothing to the loss (ignore_index=PAD_LABEL).
    Only valid-length tokens are collected into gold/pred lists.
    Returns (avg_loss, gold_seqs, pred_seqs).
    """
    model.train(training)
    total_loss, n_batches = 0.0, 0
    all_gold, all_pred    = [], []

    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for token_ids, labels, lengths, raws in loader:
            token_ids = token_ids.to(DEVICE)
            labels    = labels.to(DEVICE)

            logits      = model(token_ids, lengths)   # (B, T, C)
            B, T, C     = logits.shape
            # Use reshape() instead of view() for safety with non-contiguous tensors
            loss = criterion(logits.reshape(B * T, C), labels.reshape(B * T))

            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            total_loss += loss.item()
            n_batches  += 1

            # Collect predictions — only up to each sequence's real length
            preds    = logits.argmax(dim=-1).cpu().numpy()   # (B, T)
            gold_np  = labels.cpu().numpy()                  # (B, T)
            len_np   = lengths.numpy()                       # (B,)
            for b in range(B):
                L = len_np[b]   # actual length → pads excluded
                all_gold.append([ID2LABEL[gold_np[b, t]] for t in range(L)])
                all_pred.append([ID2LABEL[preds[b,  t]] for t in range(L)])

    avg_loss = total_loss / max(n_batches, 1)
    return avg_loss, all_gold, all_pred


def evaluate(
    model    : BiLSTMTagger,
    loader   : DataLoader,
    criterion: nn.CrossEntropyLoss,
) -> tuple[float, float, float, list, list]:
    """Returns (loss, fm_f1, strict_em, gold_seqs, pred_seqs)."""
    loss, gold, pred = run_epoch(model, loader, criterion, training=False)
    _, _, f1 = freematch_f1(gold, pred)
    em       = strict_exact_match(gold, pred)
    return loss, f1, em, gold, pred


# =============================================================================
# TRAINING LOOP
# =============================================================================
def train_model(
    model       : BiLSTMTagger,
    train_loader: DataLoader,
    val_loader  : DataLoader,
    hparams     : dict,
    name        : str,
) -> tuple[dict, float, float]:
    """
    Full training loop with Adam, ExponentialLR, gradient clipping,
    early stopping (based on val FM-F1), and best-weights restoration.
    Returns (history_dict, best_val_fm_f1, best_val_em).
    """
    print(f"\n{'='*62}")
    print(f"  Model      : {name}")
    print(f"  Layers     : {model.num_layers}  "
          f"Hidden : {model.hidden_size}  "
          f"Embed : {model.embedding.embedding_dim}")
    print(f"  Device     : {DEVICE}")
    print(f"{'='*62}")

    # ── Compute class weights dynamically from training data ────────────
    # This is more principled than hardcoding [0.1, 1.0, 1.0]
    label_counts = collections.Counter()
    for _, labels, _, _ in train_loader:
        for seq in labels:
            for lbl in seq:
                if lbl.item() != PAD_LABEL:
                    label_counts[lbl.item()] += 1
    
    total = sum(label_counts.values())
    # Inverse frequency weighting
    class_weights = torch.zeros(NUM_LABELS, dtype=torch.float32)
    for lbl_id in range(NUM_LABELS):
        if label_counts[lbl_id] > 0:
            class_weights[lbl_id] = total / (NUM_LABELS * label_counts[lbl_id])
        else:
            class_weights[lbl_id] = 1.0
    class_weights = class_weights.to(DEVICE)
    
    print(f"  Class weights (computed from train data):")
    print(f"    O={class_weights[0]:.3f}, B-LOC={class_weights[1]:.3f}, "
          f"I-LOC={class_weights[2]:.3f}")
    
    criterion = nn.CrossEntropyLoss(weight=class_weights, ignore_index=PAD_LABEL)

    # Only tune parameters with requires_grad=True (frozen embeddings excluded initially)
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=hparams["learning_rate"],
        weight_decay=hparams["weight_decay"],
    )
    scheduler = optim.lr_scheduler.ExponentialLR(
        optimizer, gamma=hparams["lr_decay"]
    )

    history = {k: [] for k in
               ["train_loss", "val_loss", "train_f1", "val_f1", "train_em", "val_em"]}

    best_f1   = -1.0
    best_em   =  0.0
    best_state: dict | None = None
    no_improve = 0
    
    embedding_unfrozen = False  # track if we've enabled fine-tuning

    for epoch in range(1, hparams["num_epochs"] + 1):
        t0 = time.time()
        
        # ── Embedding fine-tuning after warmup ──────────────────────────
        if (hparams.get("finetune_embeddings", False) and 
            not embedding_unfrozen and 
            epoch > hparams.get("warmup_epochs", 3)):
            print(f"  [Epoch {epoch}] Unfreezing embeddings for fine-tuning ...")
            model.embedding.weight.requires_grad = True
            # Rebuild optimizer with embedding parameters + lower LR for embeddings
            embed_params = [model.embedding.weight]
            other_params = [p for p in model.parameters() 
                           if p is not model.embedding.weight and p.requires_grad]
            optimizer = optim.Adam([
                {'params': other_params, 'lr': hparams["learning_rate"]},
                {'params': embed_params, 'lr': hparams.get("embedding_lr", 1e-4)}
            ], weight_decay=hparams["weight_decay"])
            scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=hparams["lr_decay"])
            embedding_unfrozen = True

        tr_loss, tr_gold, tr_pred = run_epoch(
            model, train_loader, criterion, optimizer,
            grad_clip=hparams["grad_clip"], training=True,
        )
        val_loss, val_f1, val_em, _, _ = evaluate(model, val_loader, criterion)

        _, _, tr_f1 = freematch_f1(tr_gold, tr_pred)
        tr_em       = strict_exact_match(tr_gold, tr_pred)

        for key, val in zip(
            ["train_loss", "val_loss", "train_f1", "val_f1", "train_em", "val_em"],
            [tr_loss, val_loss, tr_f1, val_f1, tr_em, val_em],
        ):
            history[key].append(val)

        print(
            f"  Ep {epoch:02d}/{hparams['num_epochs']} | "
            f"Loss {tr_loss:.4f}/{val_loss:.4f} | "
            f"FM-F1 {tr_f1:.4f}/{val_f1:.4f} | "
            f"EM {tr_em:.4f}/{val_em:.4f} | "
            f"{time.time()-t0:.1f}s"
        )

        # ── Early stopping ────────────────────────────────────────────────
        if val_f1 > best_f1:
            best_f1    = val_f1
            best_em    = val_em
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= hparams["patience"]:
                print(f"  Early stopping at epoch {epoch} "
                      f"(no improvement for {hparams['patience']} epochs).")
                break

        scheduler.step()

    # Restore the best weights found during training
    if best_state is not None:
        model.load_state_dict(best_state)

    print(f"\n  ✓ Best val FM-F1 : {best_f1:.4f}  |  Best val EM : {best_em:.4f}")
    return history, best_f1, best_em


# =============================================================================
# PRETRAINED EMBEDDINGS
# =============================================================================
def load_embeddings(
    path       : str,
    vocab      : Vocabulary,
    embed_dim  : int,
    skip_header: bool = False,
) -> np.ndarray:
    """
    Load GloVe (.txt) or fastText (.vec) embeddings.
    - PAD row  → zero vector
    - OOV rows → small random vectors (mean 0, std 0.01)
    - skip_header=True for fastText .vec files which have a
      "<num_words> <dim>" first line.
    """
    print(f"  Loading embeddings: {path}")
    matrix = np.random.randn(len(vocab), embed_dim).astype(np.float32) * 0.01
    matrix[0] = 0.0    # PAD token → zero vector
    found = 0

    with open(path, encoding="utf-8", errors="ignore") as f:
        for line_num, line in enumerate(f):
            if skip_header and line_num == 0:
                continue           # skip "<num_words> <dim>" header in .vec
            # Split on whitespace (safer than split(" ") for varied spacing)
            parts = line.rstrip().split()
            if len(parts) != embed_dim + 1:
                continue
            word = parts[0]   # Keep original case
            if word in vocab.token2id:
                matrix[vocab.token2id[word]] = np.array(parts[1:], dtype=np.float32)
                found += 1

    cov = found / max(len(vocab) - 2, 1) * 100
    print(f"  Coverage: {found}/{len(vocab) - 2} tokens ({cov:.1f}%)")
    return matrix


# =============================================================================
# PLOTTING
# =============================================================================
def plot_curves(histories: dict, title: str, save_path: str):
    """
    Plot training & validation loss, FM-F1, and Strict EM curves.
    histories : {label: history_dict}  — supports 1 or more experiments.
    """
    colors = ["steelblue", "tomato", "seagreen",
              "darkorange", "mediumpurple", "sienna"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    fig.suptitle(title, fontsize=12, fontweight="bold")

    metric_keys = [
        ("train_loss", "val_loss", "Loss (CrossEntropy)"),
        ("train_f1",   "val_f1",   "FreeMatch-F1"),
        ("train_em",   "val_em",   "Strict Exact Match (EM)"),
    ]

    for ci, (label, hist) in enumerate(histories.items()):
        c  = colors[ci % len(colors)]
        ep = range(1, len(hist["train_loss"]) + 1)
        for (tk, vk, _), ax in zip(metric_keys, axes):
            ax.plot(ep, hist[tk], color=c, lw=1.5,
                    label=f"{label} train")
            ax.plot(ep, hist[vk], color=c, lw=1.5, ls="--",
                    label=f"{label} val")

    for (_, _, subplot_title), ax in zip(metric_keys, axes):
        ax.set_title(subplot_title)
        ax.set_xlabel("Epoch")
        ax.legend(fontsize=6)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Plot saved → {save_path}")


# =============================================================================
# REQUIRED INFERENCE FUNCTION
# =============================================================================
def predict_on_file(
    model      : BiLSTMTagger,
    vocab      : Vocabulary,
    input_file : str = "test_data.jsonl",
    output_file: str = "output.jsonl",
) -> list[dict]:
    """
    REQUIRED by the assignment specification.

    Reads    : input_file  (test_data.jsonl — same format as dataset
                            but WITHOUT the 'labels' field)
    Runs     : best-trained model on each sample
    Writes   : output_file (output.jsonl) with 'labels' field added,
               matching the annotated dataset format exactly:
               {"id": ..., "tokens": [...], "labels": ["O","B-LOC", ...]}

    Padded positions are never included because we slice each sequence
    to its actual length before writing predictions.
    """
    print(f"\n  Inference : {input_file}  →  {output_file}")

    # Load without requiring labels (test set has no labels)
    raw_samples = load_jsonl(input_file, require_labels=False)

    dataset = NERDataset(raw_samples, vocab, has_labels=False)
    loader  = DataLoader(
        dataset, batch_size=64, shuffle=False,
        collate_fn=collate_fn, num_workers=0,
    )

    model.eval()
    results = []

    with torch.no_grad():
        for token_ids, _, lengths, raws in loader:
            logits = model(token_ids.to(DEVICE), lengths.to(DEVICE))  # (B, T, C)
            preds  = logits.argmax(dim=-1).cpu().numpy()              # (B, T)

            for b, sample in enumerate(raws):
                L = lengths[b].item()   # actual (non-padded) length
                predicted_labels = [ID2LABEL[preds[b, t]] for t in range(L)]

                # Output format matches the dataset exactly
                results.append({
                    "id"    : sample["id"],
                    "tokens": sample["tokens"],
                    "labels": predicted_labels,
                })

    with open(output_file, "w", encoding="utf-8") as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"  Written {len(results)} predictions → {output_file}")
    return results


# =============================================================================
# SAVE / LOAD CHECKPOINT  (self-explanatory naming as required)
# =============================================================================
def save_checkpoint(model: BiLSTMTagger, vocab: Vocabulary,
                    name: str, val_f1: float, val_em: float,
                    out_dir: str = ".") -> str:
    """
    Save a self-explanatory checkpoint.
    Name format:  best_model_<embedding>_L<n>.pt
    e.g.          best_model_fastText_L2.pt
    """
    filename  = f"best_model_{name}.pt"
    ckpt_path = os.path.join(out_dir, filename)
    torch.save({
        "model_state_dict": model.state_dict(),
        "config": {
            "vocab_size" : len(vocab),
            "embed_dim"  : model.embedding.embedding_dim,
            "hidden_size": model.hidden_size,
            "num_layers" : model.num_layers,
            "dropout"    : HPARAMS["dropout"],
        },
        "hparams"  : HPARAMS,
        "best_name": name,
        "val_fm_f1": val_f1,
        "val_em"   : val_em,
    }, ckpt_path)
    print(f"  Checkpoint → {ckpt_path}  (FM-F1={val_f1:.4f}, EM={val_em:.4f})")
    return ckpt_path


def load_checkpoint(ckpt_path: str) -> tuple[BiLSTMTagger, dict]:
    """
    Load a saved checkpoint and reconstruct the model.
    Embedding matrix is NOT needed — weights are stored inside state_dict.
    """
    ckpt  = torch.load(ckpt_path, map_location=DEVICE)
    cfg   = ckpt["config"]
    model = BiLSTMTagger(
        vocab_size  = cfg["vocab_size"],
        embed_dim   = cfg["embed_dim"],
        hidden_size = cfg["hidden_size"],
        num_layers  = cfg["num_layers"],
        dropout     = cfg["dropout"],
        # No embedding_matrix needed — weights loaded from state_dict below
    ).to(DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


# =============================================================================
# MAIN  —  train all 6 variants and produce all deliverables
# =============================================================================
def main(args):
    train_path = args.train  or "train_data.jsonl"
    val_path   = args.val    or "val_data.jsonl"
    glove_path = args.glove  or "glove.6B.100d.txt"
    ft_path    = args.ft     or "wiki-news-300d-1M.vec"
    out_dir    = args.outdir or "."
    os.makedirs(out_dir, exist_ok=True)

    # ── Print hyperparameters (for report) ───────────────────────────────
    print("\n" + "="*62)
    print("  CSE556 NLP A2 Q1 — BiLSTM NER Tagger")
    print("="*62)
    print("  Hyperparameters:")
    for k, v in HPARAMS.items():
        print(f"    {k:<18}: {v}")
    print(f"    {'architecture':<18}: BiLSTM (bidirectional LSTM)")
    print(f"    {'device':<18}: {DEVICE}")

    # ── 1. Load data ─────────────────────────────────────────────────────
    print("\n[1] Loading data …")
    train_raw = load_jsonl(train_path)
    val_raw   = load_jsonl(val_path)
    print(f"    Train : {len(train_raw)} samples")
    print(f"    Val   : {len(val_raw)}   samples")

    # ── 2. Vocabulary ────────────────────────────────────────────────────
    print("\n[2] Building vocabulary …")
    vocab = Vocabulary()
    vocab.build([s["tokens"] for s in train_raw], min_freq=1)
    print(f"    Vocab size : {len(vocab)}")

    vocab_path = os.path.join(out_dir, "vocab.pkl")
    with open(vocab_path, "wb") as f:
        pickle.dump(vocab, f)
    print(f"    Saved → {vocab_path}")

    # ── 3. Pretrained embeddings ─────────────────────────────────────────
    print("\n[3] Loading pretrained embeddings …")

    def maybe_load(path, dim, skip_header=False):
        if os.path.exists(path):
            return load_embeddings(path, vocab, dim, skip_header=skip_header)
        print(f"    WARNING: {path} not found → using random init (results will be lower).")
        m = np.random.randn(len(vocab), dim).astype(np.float32) * 0.01
        m[0] = 0.0
        return m

    emb_cfgs = {
        "GloVe"   : {"matrix": maybe_load(glove_path, 100),
                     "dim"   : 100},
        "fastText": {"matrix": maybe_load(ft_path, 300, skip_header=True),
                     "dim"   : 300},
    }

    # ── 4. DataLoaders ───────────────────────────────────────────────────
    train_loader = DataLoader(
        NERDataset(train_raw, vocab, has_labels=True),
        batch_size=HPARAMS["batch_size"], shuffle=True,
        collate_fn=collate_fn, num_workers=0,
    )
    val_loader = DataLoader(
        NERDataset(val_raw, vocab, has_labels=True),
        batch_size=64, shuffle=False,
        collate_fn=collate_fn, num_workers=0,
    )

    # ── 5. Train 6 variants ──────────────────────────────────────────────
    print("\n[4] Training 6 variants  (2 embeddings × L ∈ {1,2,3}) …")
    print("    Architecture choice: BiLSTM (Bidirectional LSTM)")
    print("    Rationale: Entity boundaries depend on both left and right context.")
    print("               Example: 'in Delhi tomorrow' — bidirectional context needed"
          " to identify 'Delhi' as B-LOC.")

    all_histories  = {}
    results_table  = []
    best_f1_ever   = -1.0
    best_em_ever   =  0.0
    best_model_obj : BiLSTMTagger | None = None
    best_model_name: str = ""

    for emb_name, ecfg in emb_cfgs.items():
        for L in [1, 2, 3]:
            name = f"{emb_name}_L{L}"

            model = BiLSTMTagger(
                vocab_size       = len(vocab),
                embed_dim        = ecfg["dim"],
                hidden_size      = HPARAMS["hidden_size"],
                num_layers       = L,
                dropout          = HPARAMS["dropout"],
                embedding_matrix = ecfg["matrix"],
            ).to(DEVICE)

            history, bval_f1, bval_em = train_model(
                model, train_loader, val_loader, HPARAMS, name
            )

            # Final evaluation on full val set with restored best weights
            # Recompute class weights for consistency
            label_counts = collections.Counter()
            for _, labels, _, _ in train_loader:
                for seq in labels:
                    for lbl in seq:
                        if lbl.item() != PAD_LABEL:
                            label_counts[lbl.item()] += 1
            total_lbl = sum(label_counts.values())
            cw = torch.zeros(NUM_LABELS, dtype=torch.float32)
            for lbl_id in range(NUM_LABELS):
                if label_counts[lbl_id] > 0:
                    cw[lbl_id] = total_lbl / (NUM_LABELS * label_counts[lbl_id])
                else:
                    cw[lbl_id] = 1.0
            criterion = nn.CrossEntropyLoss(weight=cw.to(DEVICE), ignore_index=PAD_LABEL)
            _, fm_f1, em, _, _ = evaluate(model, val_loader, criterion)

            all_histories[name] = history
            results_table.append({
                "embedding": emb_name,
                "layers"   : L,
                "fm_f1"    : fm_f1,
                "em"       : em,
                "name"     : name,
            })

            # Individual training curve plot
            plot_curves(
                {name: history},
                f"BiLSTM NER – {name}",
                os.path.join(out_dir, f"curves_{name}.png"),
            )

            if fm_f1 > best_f1_ever:
                best_f1_ever    = fm_f1
                best_em_ever    = em
                best_model_obj  = model
                best_model_name = name

    # ── 6. Save best checkpoint ──────────────────────────────────────────
    print("\n[5] Saving best model checkpoint …")
    ckpt_path = save_checkpoint(
        best_model_obj, vocab,
        best_model_name, best_f1_ever, best_em_ever,
        out_dir=out_dir,
    )

    # ── 7. Combined plots ────────────────────────────────────────────────
    print("\n[6] Saving combined plots …")
    for emb in ["GloVe", "fastText"]:
        sub = {k: v for k, v in all_histories.items() if emb in k}
        plot_curves(
            sub,
            f"{emb} – BiLSTM NER  (L = 1, 2, 3)",
            os.path.join(out_dir, f"curves_{emb.lower()}_all.png"),
        )
    plot_curves(
        all_histories,
        "All 6 BiLSTM NER experiments",
        os.path.join(out_dir, "curves_all.png"),
    )

    # ── 8. Results table ─────────────────────────────────────────────────
    sep = "─" * 54
    print(f"\n{sep}")
    print(f"  {'Embedding':<12} {'Layers':>6} {'FM-F1':>10} {'Strict EM':>10}")
    print(sep)
    for r in results_table:
        print(f"  {r['embedding']:<12} {r['layers']:>6} "
              f"{r['fm_f1']:>10.4f} {r['em']:>10.4f}")
    print(sep)
    print(f"\n  ★  Best model : {best_model_name}")
    print(f"     FM-F1      : {best_f1_ever:.4f}")
    print(f"     Strict EM  : {best_em_ever:.4f}")

    # ── 9. Save results JSON ──────────────────────────────────────────────
    results_path = os.path.join(out_dir, "part1_results.json")
    with open(results_path, "w") as f:
        json.dump({
            "results_table" : results_table,
            "best_model"    : best_model_name,
            "best_fm_f1"    : best_f1_ever,
            "best_em"       : best_em_ever,
            "hyperparameters": HPARAMS,
            "architecture"  : "BiLSTM",
        }, f, indent=2)
    print(f"\n  Results JSON → {results_path}")

    # ── 10. Run inference on test set → output.jsonl ──────────────────────
    test_path = os.path.join(os.path.dirname(train_path), "test_data.jsonl")
    if os.path.exists(test_path):
        out_path = os.path.join(out_dir, "output.jsonl")
        predict_on_file(best_model_obj, vocab, test_path, out_path)
    else:
        print(f"\n  (test_data.jsonl not found at {test_path} — "
              f"run inference separately with --infer)")

    return best_model_obj, vocab


# =============================================================================
# INFERENCE MODE  (--infer flag)
# =============================================================================
def run_inference(args):
    """Load a saved checkpoint and run predict_on_file."""
    # ── resolve model path ────────────────────────────────────────────────
    model_path = args.model
    if model_path is None:
        candidates = sorted(glob.glob("best_model_*.pt"))
        if not candidates:
            raise FileNotFoundError(
                "No checkpoint found. Train first (python part1.py) "
                "or pass --model <path>."
            )
        model_path = candidates[0]
        print(f"  Auto-detected checkpoint: {model_path}")

    # ── resolve vocab path ────────────────────────────────────────────────
    vocab_path = args.vocab or "vocab.pkl"
    with open(vocab_path, "rb") as f:
        vocab = pickle.load(f)

    # ── load model ────────────────────────────────────────────────────────
    model, ckpt = load_checkpoint(model_path)
    print(f"  Loaded: {model_path}")
    print(f"  Config: {ckpt['config']}")

    # ── run predictions ───────────────────────────────────────────────────
    predict_on_file(model, vocab, args.input, args.output)


# =============================================================================
# ENTRY POINT
# =============================================================================
def parse_args():
    p = argparse.ArgumentParser(
        description="CSE556 A2 Q1 — BiLSTM NER Tagger"
    )
    p.add_argument("--infer",  action="store_true",
                   help="Run inference only (skip training)")
    # Training paths
    p.add_argument("--train",  default=None, help="train_data.jsonl path")
    p.add_argument("--val",    default=None, help="val_data.jsonl path")
    p.add_argument("--glove",  default=None, help="GloVe .txt file (100d)")
    p.add_argument("--ft",     default=None, help="fastText .vec file (300d)")
    p.add_argument("--outdir", default=".",  help="Output directory")
    # Inference paths
    p.add_argument("--model",  default=None, help="Checkpoint .pt to load")
    p.add_argument("--vocab",  default="vocab.pkl")
    p.add_argument("--input",  default="test_data.jsonl")
    p.add_argument("--output", default="output.jsonl")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.infer:
        run_inference(args)
    else:
        main(args)