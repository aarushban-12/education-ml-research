
from __future__ import annotations

import copy
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from . import config as C


# ============================================================
# Reproducibility
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ============================================================
# DKT: Deep Knowledge Tracing
# Piech et al. (2015)
# ============================================================

class DKT(nn.Module):
    """
    DKT with joint skill-response interaction encoding.

    Input:
        skills:    [B, T]
        responses: [B, T]

    At timestep t:
        - The LSTM receives the interaction at t-1.
        - The LSTM produces a hidden state.
        - The output layer predicts correctness for ALL skills.
        - The probability corresponding to skill t is selected.

    Skill ID 0 is reserved for previously unseen skills.
    """

    def __init__(self, n_items, hidden=200, dropout=0.2):
        super().__init__()

        self.n_items = n_items

        # Original DKT uses a joint exercise-response representation.
        # There are 2 * n_items possible interaction types.
        self.lstm = nn.LSTM(
            input_size=2 * n_items,
            hidden_size=hidden,
            batch_first=True
        )

        # Predict a probability for every possible skill.
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden, n_items)

    def forward(self, skills, responses):
        batch_size, seq_len = skills.shape

        # Construct strictly shifted interaction history.
        # Position t contains the interaction from t-1.
        prev_skills = torch.zeros_like(skills)
        prev_responses = torch.zeros_like(responses)

        if seq_len > 1:
            prev_skills[:, 1:] = skills[:, :-1]
            prev_responses[:, 1:] = responses[:, :-1]

        # Joint interaction ID:
        # skill_id + response * n_items
        interaction_ids = (
            prev_skills + prev_responses * self.n_items
        )

        # One-hot encoding of the joint interaction.
        x = F.one_hot(
            interaction_ids,
            num_classes=2 * self.n_items
        ).to(dtype=torch.float32)

        # The first timestep has no prior interaction.
        x[:, 0, :] = 0.0

        # LSTM summarizes the student's interaction history.
        hidden, _ = self.lstm(x)

        # Original DKT applies dropout to the readout representation,
        # not to the recurrent state used by the next timestep.
        hidden_for_output = self.dropout(hidden)

        # Probability logits for every skill at every timestep.
        all_skill_logits = self.output(hidden_for_output)

        # Select the prediction corresponding to the current skill.
        target_skill = skills.clamp(0, self.n_items - 1)

        logits = all_skill_logits.gather(
            dim=2,
            index=target_skill.unsqueeze(-1)
        ).squeeze(-1)

        return logits


# ============================================================
# SAKT: Self-Attentive Knowledge Tracing
# Pandey and Karypis (2019)
# ============================================================

class SAKT(nn.Module):
    """
    SAKT with:

        - Joint skill-response interaction embeddings.
        - Separate current-skill query embeddings.
        - Learned positional embeddings on interaction memory.
        - Query, key, and value projections.
        - Causal multi-head attention.
        - Residual connections.
        - Layer normalization.
        - Feed-forward network.

    Position t predicts the correctness of skill t using
    interactions strictly before t.
    """

    def __init__(
        self,
        n_items,
        emb=64,
        heads=4,
        dropout=0.2,
        max_len=200
    ):
        super().__init__()

        if emb % heads != 0:
            raise ValueError(
                f"Embedding dimension {emb} must be divisible by "
                f"the number of attention heads {heads}."
            )

        self.n_items = n_items
        self.emb = emb
        self.max_len = max_len

        # One embedding for each joint skill-response interaction.
        # Index 0 is reserved for padding.
        self.interaction = nn.Embedding(
            2 * n_items + 1,
            emb,
            padding_idx=0
        )

        # Separate embedding for the skill being predicted.
        self.exercise = nn.Embedding(
            n_items,
            emb
        )

        # Learned positional encoding for interaction memory.
        self.position = nn.Embedding(
            max_len,
            emb
        )

        # Multi-head attention.
        # PyTorch internally learns separate Q, K, and V projections.
        self.attention = nn.MultiheadAttention(
            embed_dim=emb,
            num_heads=heads,
            dropout=dropout,
            batch_first=True
        )

        self.norm1 = nn.LayerNorm(emb)

        # Feed-forward network.
        self.ffn = nn.Sequential(
            nn.Linear(emb, emb),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(emb, emb)
        )

        self.norm2 = nn.LayerNorm(emb)
        self.dropout = nn.Dropout(dropout)

        # Scalar correctness prediction.
        self.output = nn.Linear(emb, 1)

    def forward(self, skills, responses):
        batch_size, seq_len = skills.shape

        if seq_len > self.max_len:
            raise ValueError(
                f"SAKT received sequence length {seq_len}, "
                f"but max_len is {self.max_len}. "
                "Sequences must be windowed before forward()."
            )

        # Shift interactions so position t contains interaction t-1.
        prev_skills = torch.zeros_like(skills)
        prev_responses = torch.zeros_like(responses)

        if seq_len > 1:
            prev_skills[:, 1:] = skills[:, :-1]
            prev_responses[:, 1:] = responses[:, :-1]

        # Joint interaction encoding:
        # skill_id + response * n_items
        # + 1 to reserve embedding index 0 for padding.
        interaction_ids = (
            prev_skills
            + prev_responses * self.n_items
            + 1
        )

        # Position zero has no prior interaction.
        interaction_ids[:, 0] = 0

        # Interaction embeddings and learned positional embeddings.
        positions = torch.arange(
            seq_len,
            device=skills.device
        ).unsqueeze(0)

        memory = (
            self.interaction(interaction_ids)
            + self.position(positions)
        )

        # Query represents the current skill being predicted.
        query = self.exercise(
            skills.clamp(0, self.n_items - 1)
        )

        # Causal mask:
        # Query position t cannot attend to memory positions > t.
        #
        # Memory at position t contains interaction t-1,
        # so allowing attention to position t is safe.
        causal_mask = torch.triu(
            torch.ones(
                seq_len,
                seq_len,
                device=skills.device,
                dtype=torch.bool
            ),
            diagonal=1
        )

        attended, _ = self.attention(
            query=query,
            key=memory,
            value=memory,
            attn_mask=causal_mask,
            need_weights=False
        )

        # Attention residual connection and layer normalization.
        z = self.norm1(
            query + self.dropout(attended)
        )

        # Feed-forward network, residual connection, normalization.
        ff = self.ffn(z)

        z = self.norm2(
            z + self.dropout(ff)
        )

        return self.output(z).squeeze(-1)


# ============================================================
# Data preparation
# ============================================================

def _collate(batch):
    lengths = [len(x[0]) for x in batch]
    T = max(lengths)

    batch_size = len(batch)

    skills = torch.zeros(
        batch_size, T, dtype=torch.long
    )

    responses = torch.zeros(
        batch_size, T, dtype=torch.long
    )

    targets = torch.zeros(
        batch_size, T, dtype=torch.float32
    )

    mask = torch.zeros(
        batch_size, T, dtype=torch.bool
    )

    for i, (si, ri, yi, mi) in enumerate(batch):
        n = len(si)

        skills[i, :n] = torch.as_tensor(si)
        responses[i, :n] = torch.as_tensor(ri)
        targets[i, :n] = torch.as_tensor(yi)
        mask[i, :n] = torch.as_tensor(mi)

    return skills, responses, targets, mask


def _sakt_windows(length, max_len):
    """
    Produce non-overlapping target blocks with preceding context.

    Every target is predicted exactly once.

    Each window:
        - Includes as much preceding history as fits.
        - Includes a block of target interactions.
        - Has total length <= max_len.

    This avoids the previous implementation's truncation bug,
    where model outputs and target masks could have different lengths.
    """

    if max_len < 2:
        raise ValueError("SAKT max_len must be at least 2.")

    block_size = max(1, max_len // 4)

    for target_start in range(0, length, block_size):
        target_end = min(
            length,
            target_start + block_size
        )

        target_length = target_end - target_start

        # Reserve enough space for the target block.
        context_budget = max_len - target_length

        context_start = max(
            0,
            target_start - context_budget
        )

        yield context_start, target_start, target_end


def _make_examples(
    groups,
    skill_col,
    mapping,
    kind
):
    examples = []

    max_len = C.MAX_CONTEXT

    for _, g in groups:
        sk = (
            g[skill_col]
            .astype(str)
            .map(mapping)
            .fillna(0)
            .astype(int)
            .to_numpy()
        )

        rs = g.correct.astype(int).to_numpy()

        scored = (
            g.is_scored
            .astype(bool)
            .to_numpy()
        )

        if len(sk) == 0:
            continue

        if kind == "dkt":
            # DKT maintains its recurrent state across the
            # entire student's chronological sequence.
            examples.append(
                (
                    sk,
                    rs,
                    rs.astype(np.float32),
                    scored
                )
            )

        elif kind == "sakt":
            # SAKT uses fixed maximum-length windows.
            # Context rows are included but are not scored again.
            for context_start, target_start, target_end in (
                _sakt_windows(len(sk), max_len)
            ):
                window_skills = sk[context_start:target_end]
                window_responses = rs[context_start:target_end]

                window_mask = np.zeros(
                    len(window_skills),
                    dtype=bool
                )

                target_offset = target_start - context_start

                window_mask[target_offset:] = (
                    scored[target_start:target_end]
                )

                examples.append(
                    (
                        window_skills,
                        window_responses,
                        window_responses.astype(np.float32),
                        window_mask
                    )
                )

        else:
            raise ValueError(kind)

    return examples


# ============================================================
# Evaluation
# ============================================================

def _evaluate(model, examples, device):
    model.eval()

    losses = []
    ys = []
    ps = []

    loader = DataLoader(
        examples,
        batch_size=C.BATCH_SIZE,
        shuffle=False,
        collate_fn=_collate
    )

    with torch.no_grad():
        for batch in loader:
            skills, responses, targets, mask = [
                x.to(device) for x in batch
            ]

            logits = model(skills, responses)

            valid = mask

            if valid.any():
                loss = F.binary_cross_entropy_with_logits(
                    logits[valid],
                    targets[valid]
                )

                losses.append(loss.item())

                ys.extend(
                    targets[valid].cpu().numpy().tolist()
                )

                ps.extend(
                    torch.sigmoid(
                        logits[valid]
                    ).cpu().numpy().tolist()
                )

    mean_loss = (
        float(np.mean(losses))
        if losses
        else np.inf
    )

    return mean_loss, np.asarray(ys), np.asarray(ps)


# ============================================================
# Training
# ============================================================

def fit_neural(
    kind,
    train_groups,
    val_groups,
    skill_col,
    mapping,
    seed=2026
):
    set_seed(seed)

    device = get_device()

    # Mapping uses IDs starting at 1.
    # ID 0 is reserved for previously unseen skills.
    n_skills = max(mapping.values(), default=0)
    n_items = n_skills + 1

    if n_skills == 0:
        raise ValueError("No skills found in training mapping.")

    if min(mapping.values()) < 1:
        raise ValueError(
            "Expected skill_mapping IDs to start at 1, "
            "with 0 reserved for unknown skills."
        )

    if kind == "dkt":
        model = DKT(
            n_items=n_items,
            hidden=C.HIDDEN_DIM,
            dropout=C.DROPOUT
        )

    elif kind == "sakt":
        model = SAKT(
            n_items=n_items,
            emb=C.EMBED_DIM,
            heads=4,
            dropout=C.DROPOUT,
            max_len=C.MAX_CONTEXT
        )

    else:
        raise ValueError(kind)

    model.to(device)

    train_ex = _make_examples(
        train_groups,
        skill_col,
        mapping,
        kind
    )

    val_ex = _make_examples(
        val_groups,
        skill_col,
        mapping,
        kind
    )

    if not train_ex:
        raise RuntimeError(f"{kind}: no training examples.")

    if not val_ex:
        raise RuntimeError(f"{kind}: no validation examples.")

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=C.LEARNING_RATE,
        weight_decay=C.WEIGHT_DECAY
    )

    best_loss = np.inf
    best_state = None
    best_epoch = 0
    stale = 0

    for epoch in range(1, C.MAX_EPOCHS + 1):
        model.train()

        epoch_losses = []

        loader = DataLoader(
            train_ex,
            batch_size=C.BATCH_SIZE,
            shuffle=True,
            collate_fn=_collate
        )

        for batch in loader:
            skills, responses, targets, mask = [
                x.to(device) for x in batch
            ]

            optimizer.zero_grad()

            logits = model(skills, responses)

            if not mask.any():
                continue

            loss = F.binary_cross_entropy_with_logits(
                logits[mask],
                targets[mask]
            )

            loss.backward()

            # Gradient clipping.
            nn.utils.clip_grad_norm_(
                model.parameters(),
                5.0
            )

            optimizer.step()

            epoch_losses.append(loss.item())

        if not epoch_losses:
            raise RuntimeError(
                f"{kind}: no scored training targets."
            )

        val_loss, _, _ = _evaluate(
            model,
            val_ex,
            device
        )

        train_loss = float(np.mean(epoch_losses))

        print(
            f"    {kind} epoch {epoch:02d}: "
            f"train_loss={train_loss:.5f} "
            f"val_loss={val_loss:.5f}"
        )

        if val_loss < best_loss - 1e-5:
            best_loss = val_loss
            best_state = copy.deepcopy(
                model.state_dict()
            )
            best_epoch = epoch
            stale = 0

        else:
            stale += 1

            if stale >= C.PATIENCE:
                break

    if best_state is None:
        raise RuntimeError(
            f"{kind}: no valid checkpoint. "
            "Check validation scored rows."
        )

    model.load_state_dict(best_state)
    model.eval()

    metadata = {
        "best_epoch": best_epoch,
        "best_val_loss": float(best_loss),
        "device": str(device),
        "n_skills": n_skills,
        "prediction_unit": "skill",
        "architecture": (
            "joint_interaction_lstm_all_skill_output"
            if kind == "dkt"
            else "joint_interaction_causal_multihead_attention"
        )
    }

    return model, metadata


# ============================================================
# Prediction
# ============================================================

def predict_neural(
    model,
    groups,
    skill_col,
    mapping
):
    device = next(model.parameters()).device

    model.eval()

    rows = []

    with torch.no_grad():
        for sid, g in groups:
            sk = (
                g[skill_col]
                .astype(str)
                .map(mapping)
                .fillna(0)
                .astype(int)
                .to_numpy()
            )

            rs = g.correct.astype(int).to_numpy()

            if len(sk) == 0:
                continue

            if isinstance(model, DKT):
                # DKT processes the complete chronological
                # student sequence and carries its LSTM state.
                skills_tensor = torch.as_tensor(
                    sk,
                    dtype=torch.long,
                    device=device
                ).unsqueeze(0)

                responses_tensor = torch.as_tensor(
                    rs,
                    dtype=torch.long,
                    device=device
                ).unsqueeze(0)

                logits = model(
                    skills_tensor,
                    responses_tensor
                ).squeeze(0)

                probabilities = torch.sigmoid(
                    logits
                ).cpu().numpy()

            elif isinstance(model, SAKT):
                # Predict every target block with its preceding
                # chronological context.
                probabilities = np.empty(
                    len(sk),
                    dtype=float
                )

                for context_start, target_start, target_end in (
                    _sakt_windows(len(sk), model.max_len)
                ):
                    window_skills = torch.as_tensor(
                        sk[context_start:target_end],
                        dtype=torch.long,
                        device=device
                    ).unsqueeze(0)

                    window_responses = torch.as_tensor(
                        rs[context_start:target_end],
                        dtype=torch.long,
                        device=device
                    ).unsqueeze(0)

                    logits = model(
                        window_skills,
                        window_responses
                    ).squeeze(0)

                    target_offset = (
                        target_start - context_start
                    )

                    target_logits = logits[
                        target_offset:
                        target_offset + (target_end - target_start)
                    ]

                    probabilities[target_start:target_end] = (
                        torch.sigmoid(target_logits)
                        .cpu()
                        .numpy()
                    )

            else:
                raise TypeError(
                    f"Unsupported neural model: {type(model)}"
                )

            for i, row in enumerate(g.itertuples(index=False)):
                d = row._asdict()

                rows.append(
                    (
                        sid,
                        int(d["position"]),
                        int(d["correct"]),
                        bool(d["is_scored"]),
                        float(probabilities[i])
                    )
                )

    return rows
