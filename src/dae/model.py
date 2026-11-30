"""Compact tied-weight denoising autoencoder with masked-only training loss."""

import os
import time

import numpy as np

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from torch import nn
from torch.nn import functional as F

from src.data.storage import file_record, read_json, temporary_target, write_json


class DenoisingAutoencoder(nn.Module):
    def __init__(self, features, architecture, means):
        super().__init__()
        width, bottleneck = architecture["hidden"], architecture["bottleneck"]
        self.basis = nn.Parameter(torch.empty(width, features))
        nn.init.xavier_uniform_(self.basis)
        self.mask_gains = nn.Parameter(torch.zeros(2, width))
        self.encode = nn.Sequential(nn.LayerNorm(width), nn.GELU(), nn.Dropout(architecture["dropout"]),
                                    nn.Linear(width, bottleneck), nn.GELU())
        self.decode = nn.Sequential(nn.Linear(bottleneck, width), nn.GELU())
        self.register_buffer("means", torch.as_tensor(means, dtype=torch.float32))

    def forward(self, centered_visible, natural, artificial):
        gain = self.mask_gains.tanh()
        hidden = F.linear(centered_visible, self.basis)
        hidden = hidden + gain[0] * F.linear(natural.to(hidden.dtype), self.basis)
        hidden = hidden + gain[1] * F.linear(artificial.to(hidden.dtype), self.basis)
        return F.linear(self.decode(self.encode(hidden)), self.basis.T) + self.means


def training_means(values):
    means = np.nanmean(values, axis=0, dtype=np.float64).astype(np.float32)
    if not np.isfinite(means).all():
        raise ValueError("DAE fit rows leave at least one context CpG entirely unobserved")
    return means


def visible_inputs(profile, artificial, means):
    natural = ~torch.isfinite(profile) & ~artificial
    centered = torch.where(natural | artificial, 0.0, profile - means)
    return centered, natural, artificial


def corrupt(profile, targets, rate, context_mode, generator):
    width = profile.shape[1] if context_mode else targets
    artificial = torch.zeros_like(profile, dtype=torch.bool)
    toss = torch.rand((len(profile), width), device=profile.device, generator=generator)
    artificial[:, :width] = torch.isfinite(profile[:, :width]) & (toss < rate)
    return artificial


@torch.inference_mode()
def predict(model, visible, case, batch_size, device):
    """Consume a masked query; truth values stay in the evaluator."""
    model.eval()
    result = np.empty((len(visible), len(case.cpg_ids)), dtype=np.float32)
    for start in range(0, len(visible), batch_size):
        end = min(start + batch_size, len(visible))
        batch = torch.tensor(visible[start:end], device=device)
        artificial = torch.zeros_like(batch, dtype=torch.bool)
        in_batch = (case.row >= start) & (case.row < end)
        rows = torch.as_tensor(case.row[in_batch] - start, dtype=torch.long, device=device)
        cols = torch.as_tensor(case.col[in_batch], dtype=torch.long, device=device)
        artificial[rows, cols] = True
        if torch.isfinite(batch[artificial]).any():
            raise ValueError("Unmasked target entered the DAE inference boundary")
        values = model(*visible_inputs(batch, artificial, model.means))
        result[start:end] = values[:, :len(case.cpg_ids)].clamp(0, 1).cpu().numpy()
    return result[case.row, case.col]


def train_epoch(model, optimizer, values, targets, settings, epoch_seed):
    torch.manual_seed(epoch_seed)
    rng = np.random.default_rng(epoch_seed)
    generator = torch.Generator(device=values.device).manual_seed(epoch_seed)
    items = torch.randperm(len(values), generator=generator, device=values.device)
    model.train()
    loss_sum, count = 0.0, 0
    for rows in items.split(settings["batch_size"]):
        profile = values[rows]
        context_mode = profile.shape[1] > targets and rng.random() < settings["context_corruption_probability"]
        rate = float(rng.choice(settings["corruption_rates"]))
        hidden = corrupt(profile, targets, rate, context_mode, generator)
        masked_count = int(hidden.sum())
        if not masked_count:
            continue
        output = model(*visible_inputs(profile, hidden, model.means))
        loss = F.mse_loss(output[hidden], profile[hidden], reduction="mean")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        loss_sum += float(loss.detach()) * masked_count
        count += masked_count
    if not count or not np.isfinite(loss_sum):
        raise ValueError("Training epoch contained no finite masked reconstruction loss")
    return loss_sum / count


def save_state(path, state):
    with temporary_target(path) as pending:
        torch.save(state, pending)


def fit(values, cpg_ids, targets, architecture, training, device, seed, directory, epochs, *, stopping=None):
    """Fit or resume one immutable job. Stopping uses an inner split supplied by the caller."""
    directory.mkdir(parents=True, exist_ok=True)
    model_path, status_path, progress_path = (directory / name for name in (
        "model.pt", "fit.json", "progress.pt"))
    torch.manual_seed(seed)
    model = DenoisingAutoencoder(values.shape[1], architecture, training_means(values)).to(device)
    if status_path.exists() and model_path.exists():
        status = read_json(status_path)
        if file_record(model_path) == status["checkpoint"]:
            model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True)["model"])
            return model, status

    optimizer = torch.optim.AdamW(model.parameters(), lr=training["learning_rate"],
                                  weight_decay=architecture["weight_decay"])
    values = torch.tensor(values, dtype=torch.float32, device=device)
    history, best, best_epoch, stalled = [], None, 0, 0
    if progress_path.exists():
        progress = torch.load(progress_path, map_location=device, weights_only=True)
        model.load_state_dict(progress["model"])
        optimizer.load_state_dict(progress["optimizer"])
        history, best, best_epoch, stalled = (progress[k] for k in ("history", "best", "best_epoch", "stalled"))
    start = time.perf_counter()
    for epoch in range(len(history) + 1, epochs + 1):
        if stopping and stalled >= stopping["patience"] and len(history) >= stopping["min_epochs"]:
            break
        train_mse = train_epoch(model, optimizer, values, targets, training, seed + 1009 * epoch)
        stop_rmse = None
        if stopping:
            case = stopping["case"]
            pred = predict(model, stopping["visible"], case, training["batch_size"], device)
            stop_rmse = float(np.sqrt(np.mean((pred.astype(np.float64) - case.truth) ** 2)))
            if best is None or stop_rmse < best - stopping["min_delta"]:
                best, best_epoch, stalled = stop_rmse, epoch, 0
            else:
                stalled += 1
        history.append({"epoch": epoch, "train_mse": train_mse, "inner_stop_rmse": stop_rmse})
        if epoch % training["checkpoint_every"] == 0 or epoch == epochs:
            save_state(progress_path, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                       "history": history, "best": best, "best_epoch": best_epoch,
                                       "stalled": stalled})
    save_state(model_path, {"model": model.state_dict(), "architecture": architecture,
                            "cpg_ids": list(cpg_ids), "target_count": targets, "seed": seed})
    status = {"checkpoint": file_record(model_path), "history": history, "epochs": len(history),
              "selected_epoch": best_epoch if stopping else len(history),
              "best_inner_rmse": best, "fit_seconds_this_invocation": time.perf_counter() - start}
    write_json(status_path, status)
    progress_path.unlink(missing_ok=True)
    return model, status
