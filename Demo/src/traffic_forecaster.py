# Graph WaveNet traffic forecaster: datasets, graph supports, model, training, testing,
# and extraction of predictions for the matched sensors.
import gc
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
from torch.utils.data import Dataset, DataLoader

import torch.nn.functional
import torch.optim as optim

from .paths import (
    ROOT, MODELS_DIR, DIST_PATH, CHECKPOINT_PATH, SCALER_PATH, RESULTS_DIR, OUTPUT_DIR,
    MAPPING_PATH, PREDICTIONS_PATH,
    MAX_NODES, SEQ_LEN, TARGET_FEATURE, TOP_K, SIGMA_KM, BATCH_SIZE, EPOCHS, HORIZON_IDX,
)


def get_device():
    return torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

class TrafficDataset(Dataset):
    def __init__(self, data, start, end):
        self.data = data
        self.start = start
        self.end = end

    def __len__(self):
        return self.end - self.start

    def __getitem__(self, index):
        i = self.start + index
        # Previous 12 timestamps, 256 nodes, 49 features
        x = self.data[i:i + SEQ_LEN]
        # Next timestep's congestion for all 256 nodes
        y = self.data[
            i + SEQ_LEN, :, TARGET_FEATURE
        ][None, :]

        return (
            torch.from_numpy(x.copy()).float(),
            torch.from_numpy(y.copy()).float()
        )


def make_loaders(normalized, split, device):
    train_start, train_stop, val_start, val_stop, test_start, test_stop = split

    train_dataset = TrafficDataset(
        normalized, train_start, train_stop
    )

    val_dataset = TrafficDataset(
        normalized, val_start, val_stop
    )

    test_dataset = TrafficDataset(
        normalized, test_start, test_stop
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))
    print("Testing samples:", len(test_dataset))
    return train_loader, val_loader, test_loader


def _norm_id(v):
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, bytes):
        v = v.decode("utf-8")
    return str(v).strip()


def load_distance_matrix(node_ids):
    gc.collect()

    assert DIST_PATH.exists(), f"Missing {DIST_PATH}"

    with h5py.File(DIST_PATH, "r") as f:
        print("distance_matrix.h5 keys:", list(f.keys()))

        dist_key = None
        for k in ["data/values", "distances", "dist_matrix", "adj", "values"]:
            if k in f and isinstance(f[k], h5py.Dataset) and f[k].ndim == 2:
                dist_key = k
                break

        if dist_key is None:
            for k in f.keys():
                if isinstance(f[k], h5py.Dataset) and f[k].ndim == 2:
                    dist_key = k
                    break
                elif isinstance(f[k], h5py.Group):
                    for subk in f[k].keys():
                        if isinstance(f[k][subk], h5py.Dataset) and f[k][subk].ndim == 2:
                            dist_key = f"{k}/{subk}"
                            break
                if dist_key:
                    break

        assert dist_key is not None, "Could not find a 2D distance/adjacency dataset in distance_matrix.h5"
        ds = f[dist_key]
        print(f"Found {dist_key}: shape={ds.shape}, dtype={ds.dtype}")

        dist_nodes = None
        for nkey in ["metadata/nodes", "nodes", "node_ids"]:
            if nkey in f:
                dist_nodes = f[nkey][:]
                break

        if dist_nodes is not None and len(dist_nodes) == ds.shape[0]:
            idx_by_id = {_norm_id(n): i for i, n in enumerate(dist_nodes)}
            target_indices = np.array([idx_by_id[_norm_id(n)] for n in node_ids], dtype=np.int64)

            # Read only needed rows in chunks, then select columns
            sub_rows = np.empty((len(target_indices), ds.shape[1]), dtype=np.float32)
            ROW_STEP = 256
            for start in range(0, len(target_indices), ROW_STEP):
                end = min(start + ROW_STEP, len(target_indices))
                idx_chunk = target_indices[start:end]
                # h5py requires sorted indices for fancy indexing
                order = np.argsort(idx_chunk)
                inv_order = np.argsort(order)
                sorted_idx = idx_chunk[order]
                fetched = ds[sorted_idx, :].astype(np.float32)[inv_order]
                sub_rows[start:end] = fetched
                del idx_chunk, order, inv_order, sorted_idx, fetched

            dist = sub_rows[:, target_indices].copy()
            del sub_rows, target_indices
            print(f"Aligned {dist_key} using node IDs -> shape {dist.shape}")
        else:
            dist = ds[:MAX_NODES, :MAX_NODES].astype(np.float32)
            print(f"Sliced {dist_key} directly -> shape {dist.shape}")

    gc.collect()
    assert dist.shape == (MAX_NODES, MAX_NODES), f"Expected {(MAX_NODES, MAX_NODES)}, got {dist.shape}"
    return dist


# Normalize adj matrix and build supports to be passed into gwnet
def _row_normalize(mat: np.ndarray, device) -> torch.Tensor:
    row_sum = mat.sum(axis=1, keepdims=True)
    normed = np.divide(mat, row_sum, out=np.zeros_like(mat), where=row_sum > 0)
    return torch.tensor(normed, dtype=torch.float32, device=device)


def build_supports(dist, device):
    # Clean invalid values and mask self-loops
    dist_clean = np.where(np.isfinite(dist) & (dist > 0), dist, np.inf)
    np.fill_diagonal(dist_clean, np.inf)
    adj = np.zeros_like(dist_clean, dtype=np.float32)

    # Select top-K nearest neighbors per row
    k_eff = min(TOP_K, MAX_NODES - 1)
    nn_idx = np.argpartition(dist_clean, kth=k_eff - 1, axis=1)[:, :k_eff]
    rows = np.arange(MAX_NODES)[:, None]
    nn_dists = dist_clean[rows, nn_idx]

    # Connection weights: Formula: w_{ij} = exp(-(d_{ij}/sigma)^2)
    valid = np.isfinite(nn_dists)
    weights = np.zeros_like(nn_dists, dtype=np.float32)
    weights[valid] = np.exp(-np.square(nn_dists[valid] / SIGMA_KM, dtype=np.float64)).astype(np.float32)
    weights[weights < 1e-4] = 0.0

    adj[rows, nn_idx] = weights

    fwd_support = _row_normalize(adj, device)
    bwd_support = _row_normalize(adj.T, device)
    supports = [fwd_support, bwd_support]

    print("Built sparse supports:", [s.shape for s in supports], "on device:", device)
    print("Avg outgoing neighbors per node:", (adj > 0).sum(axis=1).mean())
    return supports

def build_model(supports, features, device):
    # Locate Graph-WaveNet's model.py
    candidates = [
        Path.cwd(),
        Path.cwd() / "Graph-WaveNet",
        ROOT / "Graph-WaveNet",
        MODELS_DIR / "Graph-WaveNet",
        ROOT / "src",
    ]

    GW_ROOT = next(
        (p for p in candidates if (p / "model.py").exists()),
        None
    )

    if GW_ROOT is None:
        raise FileNotFoundError("Could not find Graph-WaveNet/model.py")

    sys.path.insert(0, str(GW_ROOT))

    from model import gwnet

    # updated model
    model = gwnet(
        device=device,
        num_nodes=MAX_NODES,
        dropout=0.1,
        supports=supports,
        gcn_bool=True,
        addaptadj=True,
        aptinit=None,
        in_dim=len(features),
        out_dim=1,
        residual_channels=32,    # was 16
        dilation_channels=32,    # was 16
        skip_channels=256,       # was 64
        end_channels=512,        # was 128
        kernel_size=2,
        blocks=4,
        layers=2
    ).to(device)

    print("Model initialized!")
    print("Input features:", len(features))
    print("Nodes:", MAX_NODES)
    print("Sequence length:", SEQ_LEN)
    print("Parameters:", sum(p.numel() for p in model.parameters()))
    return model


def load_trained_model(model, device):
    """Load trained model + scaler. Returns (model, checkpoint, target_mean, target_std)."""
    checkpoint_path = Path(CHECKPOINT_PATH)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    print("Loaded:", checkpoint_path)
    print("Epoch:", checkpoint["epoch"])

    # Load normalization values
    scaler = np.load(SCALER_PATH)

    target_mean = torch.tensor(
        scaler["mean"][:, TARGET_FEATURE],
        dtype=torch.float32,
        device=device
    ).view(1, 1, MAX_NODES)

    target_std = torch.tensor(
        scaler["std"][:, TARGET_FEATURE],
        dtype=torch.float32,
        device=device
    ).view(1, 1, MAX_NODES)

    print("Model and scaler loaded successfully!")
    print("GWN v4 loaded successfully!")
    print("Training epoch:", checkpoint["epoch"])
    print("Best validation loss:", checkpoint["best_val_loss"])
    return model, checkpoint, target_mean, target_std



def train_model(model, train_loader, val_loader, device):
    # Use Adam's algo for GNN
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    checkpoint_path = Path(CHECKPOINT_PATH)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")

    history = {"train": [], "validation": []}

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            # (B, T, N, F) -> (B, F, N, T)
            x_in = x.permute(0, 3, 2, 1).contiguous()

            optimizer.zero_grad()
            output = model(x_in)
            prediction = output[:, :, :, HORIZON_IDX]

            loss = torch.nn.functional.l1_loss(prediction, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            train_loss += loss.item() * x.size(0)

        train_loss /= len(train_loader.dataset)
        history["train"].append(train_loss)

        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                y = y.to(device)

                x_in = x.permute(0, 3, 2, 1).contiguous()
                output = model(x_in)
                prediction = output[:, :, :, HORIZON_IDX]

                loss = torch.nn.functional.l1_loss(prediction, y)
                val_loss += loss.item() * x.size(0)

        val_loss /= len(val_loader.dataset)
        history["validation"].append(val_loss)
        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS:02d} | "
            f"Train MAE: {train_loss:.4f} | "
            f"Val MAE: {val_loss:.4f} | "
            f"LR: {current_lr:.6f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), checkpoint_path)

    print("\nTraining complete!")
    print("Best validation MAE (normalized):", best_val_loss)
    print("Saved model:", checkpoint_path)
    return history, best_val_loss


def plot_history(history):
    plt.figure(figsize=(8, 5))
    plt.plot(history["train"], label="Training MAE")
    plt.plot(history["validation"], label="Validation MAE")
    plt.xlabel("Epoch")
    plt.ylabel("MAE (normalized)")
    plt.title("Graph WaveNet Training and Validation MAE")
    plt.legend()
    plt.grid(True)
    plt.show()


def evaluate_model(model, test_loader, target_mean, target_std, device):
    all_predictions = []
    all_targets = []
    all_baseline = []

    model.eval()
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            y = y.to(device)

            model_input = x.permute(0, 3, 2, 1).contiguous()
            output = model(model_input)
            prediction = output[:, :, :, HORIZON_IDX]

            # Persistence: last observed congestion in input window
            baseline = x[:, -1, :, TARGET_FEATURE].unsqueeze(1)

            all_predictions.append(prediction)
            all_targets.append(y)
            all_baseline.append(baseline)

    predictions = torch.cat(all_predictions, dim=0)
    targets = torch.cat(all_targets, dim=0)
    baseline = torch.cat(all_baseline, dim=0)

    # Normalized MAE
    norm_model_mae = torch.mean(torch.abs(predictions - targets)).item()
    norm_baseline_mae = torch.mean(torch.abs(baseline - targets)).item()

    # Real-unit MAE
    predictions_real = predictions * target_std + target_mean
    targets_real = targets * target_std + target_mean
    baseline_real = baseline * target_std + target_mean

    model_mae = torch.mean(torch.abs(predictions_real - targets_real)).item()
    baseline_mae = torch.mean(torch.abs(baseline_real - targets_real)).item()

    print(f"Normalized Graph WaveNet Test MAE: {norm_model_mae:.5f}")
    print(f"Normalized Persistence Test MAE:   {norm_baseline_mae:.5f}")
    print("-" * 45)
    print(f"Real-Unit Graph WaveNet Test MAE:  {model_mae:.5f}")
    print(f"Real-Unit Persistence Test MAE:    {baseline_mae:.5f}")
    return model_mae, baseline_mae


def save_results(features, model_mae, baseline_mae, best_val_loss):
    # save results

    results = {
        "nodes": MAX_NODES,
        "input_features": features,
        "target": features[TARGET_FEATURE],
        "sequence_length": SEQ_LEN,
        "prediction_interval": "15 minutes",
        "graph_wavenet_test_mae": model_mae,
        "persistence_test_mae": baseline_mae,
        "best_validation_loss": best_val_loss
    }

    # Create results directory automatically
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Save JSON file
    RESULTS_PATH = RESULTS_DIR / "gwnet_mmtd_results.json"

    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=4)

    print(json.dumps(results, indent=4))
    print("\nResults saved to:", RESULTS_PATH)


def illustrate_sample(model, test_loader, features, target_mean, target_std, device,
                      sample_idx=0, node_id=0):
    model.eval()
    x, y = test_loader.dataset[sample_idx]
    x = x.unsqueeze(0).to(device)
    y = y.unsqueeze(0).to(device)

    model_input = x.permute(0, 3, 2, 1).contiguous()

    with torch.no_grad():
        output = model(model_input)
        prediction = output[:, :, :, HORIZON_IDX]

    prediction_real = prediction * target_std + target_mean
    actual_real = y * target_std + target_mean

    feature_values = x[0, :, node_id, :].cpu().numpy()
    feature_df = pd.DataFrame(feature_values, columns=features)
    feature_df.insert(0, "Timestep", range(1, SEQ_LEN + 1))

    print(f"\nInput feature values for Node {node_id} (Sample {sample_idx}):")
    print(feature_df)

    results_df = pd.DataFrame({
        "Node": range(MAX_NODES),
        "Predicted Congestion": prediction_real[0, 0].cpu().numpy(),
        "Actual Congestion": actual_real[0, 0].cpu().numpy(),
    })
    results_df["Abs Error"] = (
        results_df["Predicted Congestion"] - results_df["Actual Congestion"]
    ).abs()

    print(results_df)
    return feature_df, results_df


def predict_test_set(model, test_loader, target_mean, target_std, device):
    """Cells 80-81: run the model over every test sample; returns (predictions, predictions_real)."""
    all_predictions = []

    model.eval()

    with torch.no_grad():
        for x, _ in test_loader:
            x = x.to(device)

            model_input = x.permute(0, 3, 2, 1).contiguous()

            output = model(model_input)
            prediction = output[:, :, :, HORIZON_IDX]

            all_predictions.append(prediction.cpu())

    predictions = torch.cat(all_predictions, dim=0)

    print("Prediction tensor shape:", predictions.shape)

    predictions = predictions.squeeze(1).to(device)

    target_mean = target_mean.squeeze()
    target_std = target_std.squeeze()

    predictions_real = predictions * target_std + target_mean

    print("Predictions shape:", predictions.shape)
    print("Real predictions shape:", predictions_real.shape)
    return predictions, predictions_real


def extract_matched_predictions(predictions, predictions_real):
    """Cells 82-84: keep the predictions of the matched sensors and save them (long format)."""
    matches = pd.read_csv(MAPPING_PATH)
    matches["sensor_id"] = matches["sensor_id"].astype(str)

    gwn_indices = matches["gwn_index"].to_numpy(dtype=int)

    matched_predictions = predictions[:, gwn_indices].cpu().numpy()
    matched_predictions_real = predictions_real[:, gwn_indices].cpu().numpy()

    print("Matched predictions:", matched_predictions.shape)
    print("Matched real predictions:", matched_predictions_real.shape)

    prediction_df = pd.DataFrame(
        matched_predictions_real,
        columns=matches["sensor_id"].tolist()
    )

    prediction_df["sample_idx"] = np.arange(len(prediction_df))

    prediction_long = prediction_df.melt(
        id_vars="sample_idx",
        var_name="sensor_id",
        value_name="predicted_congestion"
    )

    prediction_long["sensor_id"] = prediction_long["sensor_id"].astype(str)

    prediction_long = prediction_long.merge(
        matches[["sensor_id", "gwn_index", "u", "v", "key"]],
        on="sensor_id",
        how="left"
    )

    prediction_long.to_csv(
        PREDICTIONS_PATH,
        index=False
    )

    print("Saved predictions!")
    print("Rows:", len(prediction_long))
    print(prediction_long.head(10))

    assert matched_predictions.shape[1] == 178
    assert np.isfinite(matched_predictions_real).all()
    assert prediction_long["predicted_congestion"].notna().all()

    print("Number of test samples:", len(matched_predictions))
    print("Number of matched sensors:", matched_predictions.shape[1])

    print("\nPredicted congestion statistics:")
    print(pd.Series(matched_predictions_real.flatten()).describe())
    return prediction_long, matches, matched_predictions_real
