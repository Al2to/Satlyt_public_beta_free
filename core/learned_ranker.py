"""
Learned candidate ranking using PyTorch MLP.
"""
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Optional, Dict, Any
import json
import logging

from .config import (
    MLP_HIDDEN_DIMS, MLP_DROPOUT, LEARNING_RATE, BATCH_SIZE,
    MAX_EPOCHS, EARLY_STOP_PATIENCE, MODEL_PATH, TRAIN_REPORT_PATH
)
from .feature_engineering import (
    FeatureScaler, add_derived_features, add_temporal_features, add_neighborhood_features,
)

logger = logging.getLogger(__name__)


class CandidateDataset(Dataset):
    """
    PyTorch Dataset for candidate ranking.
    """

    def __init__(self, X: np.ndarray, y: np.ndarray, groups: np.ndarray):
        """
        Args:
            X: Feature matrix (n_samples, n_features)
            y: Labels (n_samples,)
            groups: Group IDs for each sample (n_samples,)
        """
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
        self.groups = torch.LongTensor(groups)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx], self.groups[idx]


class CandidateRankerMLP(nn.Module):
    """
    Multi-layer perceptron for candidate scoring.
    """

    def __init__(self, input_dim: int, hidden_dims: list = None, dropout: float = MLP_DROPOUT):
        """
        Args:
            input_dim: Number of input features
            hidden_dims: List of hidden layer dimensions
            dropout: Dropout probability
        """
        super().__init__()

        if hidden_dims is None:
            hidden_dims = MLP_HIDDEN_DIMS

        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim

        # Output layer (single score)
        layers.append(nn.Linear(prev_dim, 1))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x).squeeze(-1)


class LearnedRanker:
    """
    Learned candidate ranker with training and inference.
    """

    def __init__(self, input_dim: int = None, device: str = None):
        """
        Args:
            input_dim: Number of input features
            device: Device to use ('cpu' or 'cuda')
        """
        self.input_dim = input_dim
        self.model = None
        self.scaler = None

        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        logger.info(f"Initialized LearnedRanker on {self.device}")

    def _prepare_data(self, df: pd.DataFrame, scaler: Optional[FeatureScaler] = None,
                     fit_scaler: bool = False, use_extended: bool = False) -> tuple:
        """
        Prepare data for training/inference.

        Args:
            df: Input DataFrame
            scaler: Optional pre-fitted scaler
            fit_scaler: Whether to fit the scaler
            use_extended: If True, apply temporal + neighborhood features
                          and use NUMERIC_FEATURES_EXTENDED

        Returns:
            (X_scaled, y, group_ids, scaler)
        """
        # Add derived features
        df = add_derived_features(df)

        # Phase 1 extended features
        if use_extended:
            from .config import NUMERIC_FEATURES_EXTENDED
            df = add_temporal_features(df)
            df = add_neighborhood_features(df)
            feature_cols = NUMERIC_FEATURES_EXTENDED
        else:
            feature_cols = None  # Uses default NUMERIC_FEATURES

        # Extract features
        if scaler is None:
            scaler = FeatureScaler()

        if fit_scaler:
            X_scaled = scaler.fit_transform(df, feature_cols=feature_cols)
        else:
            X_scaled = scaler.transform(df)

        # Extract labels
        y = df['label'].values

        # Create group IDs (as strings)
        group_ids_str = (
            df['episode'].astype(str) + '_' +
            df['tick_idx'].astype(str) + '_' +
            df['src'] + '_' + df['dst']
        )

        # Convert to integer codes for PyTorch compatibility
        group_ids = pd.factorize(group_ids_str)[0]

        return X_scaled, y, group_ids, scaler

    def train(self, train_df: pd.DataFrame, val_df: Optional[pd.DataFrame] = None,
              scaler: Optional[FeatureScaler] = None) -> Dict[str, Any]:
        """
        Train the ranking model.

        Args:
            train_df: Training DataFrame
            val_df: Optional validation DataFrame
            scaler: Optional pre-fitted scaler

        Returns:
            Training report dictionary
        """
        logger.info(f"Training on {len(train_df):,} samples")

        # Prepare data
        X_train, y_train, groups_train, self.scaler = self._prepare_data(
            train_df, scaler, fit_scaler=(scaler is None)
        )

        if val_df is not None:
            X_val, y_val, groups_val, _ = self._prepare_data(val_df, self.scaler, fit_scaler=False)
        else:
            X_val, y_val, groups_val = None, None, None

        # Initialize model
        self.input_dim = X_train.shape[1]
        self.model = CandidateRankerMLP(self.input_dim).to(self.device)

        # Create datasets
        train_dataset = CandidateDataset(X_train, y_train, groups_train)
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

        # Optimizer and loss
        optimizer = optim.Adam(self.model.parameters(), lr=LEARNING_RATE)

        # Determine loss function based on data structure
        # Check if we have exactly one positive per group (for softmax) or multiple (for BCE)
        unique_groups = pd.Series(groups_train).unique()
        positives_per_group = []
        for group_id in unique_groups[:1000]:  # Sample for efficiency
            group_mask = groups_train == group_id
            positives_per_group.append(y_train[group_mask].sum())

        avg_positives = np.mean(positives_per_group)

        if 0.9 <= avg_positives <= 1.1:
            # Approximately one positive per group: use softmax cross-entropy
            use_softmax = True
            logger.info("Using softmax cross-entropy loss (one positive per group)")
        else:
            # Multiple or variable positives: use BCE
            use_softmax = False
            criterion = nn.BCEWithLogitsLoss()
            logger.info("Using BCE loss (variable positives per group)")

        # Training loop
        history = {
            'train_loss': [],
            'val_loss': [],
            'val_accuracy': [],
            'val_progress_rate': []
        }

        best_val_loss = float('inf')
        patience_counter = 0

        for epoch in range(MAX_EPOCHS):
            # Training
            self.model.train()
            train_losses = []

            for X_batch, y_batch, groups_batch in train_loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                groups_batch = groups_batch.to(self.device)

                optimizer.zero_grad()

                # Forward pass
                scores = self.model(X_batch)

                # Compute loss
                if use_softmax:
                    # Group-wise softmax cross-entropy
                    unique_batch_groups = np.unique(groups_batch.numpy())
                    batch_loss = 0
                    valid_groups = 0

                    for group_id in unique_batch_groups:
                        group_mask = groups_batch == group_id
                        group_scores = scores[group_mask]
                        group_labels = y_batch[group_mask]

                        if len(group_scores) > 1 and group_labels.sum() > 0:
                            log_probs = torch.log_softmax(group_scores, dim=0)
                            loss = -torch.sum(group_labels * log_probs)
                            batch_loss += loss
                            valid_groups += 1

                    if valid_groups > 0:
                        loss = batch_loss / valid_groups
                    else:
                        continue
                else:
                    # BCE loss
                    loss = criterion(scores, y_batch)

                # Backward pass
                loss.backward()
                optimizer.step()

                train_losses.append(loss.item())

            avg_train_loss = np.mean(train_losses)
            history['train_loss'].append(avg_train_loss)

            # Validation
            if val_df is not None:
                val_metrics = self._evaluate(X_val, y_val, groups_val)
                history['val_loss'].append(val_metrics['loss'])
                history['val_accuracy'].append(val_metrics['accuracy'])
                history['val_progress_rate'].append(val_metrics['progress_rate'])

                logger.info(f"Epoch {epoch+1}/{MAX_EPOCHS}: "
                           f"train_loss={avg_train_loss:.4f}, "
                           f"val_loss={val_metrics['loss']:.4f}, "
                           f"val_acc={val_metrics['accuracy']:.2%}")

                # Early stopping
                if val_metrics['loss'] < best_val_loss:
                    best_val_loss = val_metrics['loss']
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= EARLY_STOP_PATIENCE:
                        logger.info(f"Early stopping at epoch {epoch+1}")
                        break
            else:
                logger.info(f"Epoch {epoch+1}/{MAX_EPOCHS}: train_loss={avg_train_loss:.4f}")

        # Final validation metrics
        final_metrics = {}
        if val_df is not None:
            final_metrics = self._evaluate(X_val, y_val, groups_val)

        report = {
            'epochs_trained': epoch + 1,
            'final_train_loss': history['train_loss'][-1] if history['train_loss'] else None,
            'final_val_metrics': final_metrics,
            'history': history
        }

        logger.info("Training complete")
        return report

    def _evaluate(self, X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> Dict[str, float]:
        """
        Evaluate model on data.
        """
        self.model.eval()

        with torch.no_grad():
            X_tensor = torch.FloatTensor(X).to(self.device)
            scores = self.model(X_tensor).cpu().numpy()

        # Group-wise evaluation
        df_eval = pd.DataFrame({
            'score': scores,
            'label': y,
            'group': groups
        })

        metrics = {}

        # Top-1 accuracy per group
        correct = 0
        total = 0
        progress_count = 0

        for group_id, group in df_eval.groupby('group'):
            if len(group) == 0:
                continue

            total += 1

            # Select top-scored candidate
            best_idx = group['score'].idxmax()
            if group.loc[best_idx, 'label'] == 1:
                correct += 1

        metrics['accuracy'] = correct / total if total > 0 else 0
        metrics['progress_rate'] = progress_count / total if total > 0 else 0

        # BCE loss for comparison
        criterion = nn.BCEWithLogitsLoss()
        loss = criterion(
            torch.FloatTensor(scores),
            torch.FloatTensor(y)
        ).item()
        metrics['loss'] = loss

        return metrics

    def predict_scores(self, df: pd.DataFrame) -> np.ndarray:
        """
        Predict scores for candidates.

        Args:
            df: DataFrame with candidates

        Returns:
            Array of scores
        """
        if self.model is None or self.scaler is None:
            raise RuntimeError("Model not trained or loaded")

        # Prepare data
        X, _, _, _ = self._prepare_data(df, self.scaler, fit_scaler=False)

        # Predict
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X).to(self.device)
            scores = self.model(X_tensor).cpu().numpy()

        return scores

    def select_candidate(self, group: pd.DataFrame, **kwargs) -> pd.Series:
        """
        Select best candidate from group.

        Args:
            group: DataFrame of candidates

        Returns:
            Selected candidate row
        """
        scores = self.predict_scores(group)
        best_idx = scores.argmax()
        return group.iloc[best_idx]

    def save(self, model_path: Path = MODEL_PATH) -> None:
        """
        Save model and scaler.
        """
        model_path = Path(model_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)

        torch.save({
            'model_state': self.model.state_dict(),
            'input_dim': self.input_dim,
        }, model_path)

        # Save scaler separately
        if self.scaler is not None:
            self.scaler.save()

        # Export to ONNX
        if self.model is not None and self.input_dim is not None:
            onnx_path = model_path.with_suffix('.onnx')
            dummy_input = torch.randn(1, self.input_dim).to(self.device)
            torch.onnx.export(
                self.model,
                dummy_input,
                onnx_path,
                export_params=True,
                opset_version=14,
                do_constant_folding=True,
                input_names=['input'],
                output_names=['score'],
                dynamic_axes={'input': {0: 'batch_size'}, 'score': {0: 'batch_size'}}
            )
            logger.info(f"Model exported to ONNX format at {onnx_path}")

        logger.info(f"Model saved to {model_path}")

    def load(self, model_path: Path = MODEL_PATH) -> None:
        """
        Load model and scaler.
        """
        checkpoint = torch.load(model_path, map_location=self.device)

        self.input_dim = checkpoint['input_dim']
        self.model = CandidateRankerMLP(self.input_dim).to(self.device)
        self.model.load_state_dict(checkpoint['model_state'])
        self.model.eval()

        # Load scaler
        self.scaler = FeatureScaler.load()

        logger.info(f"Model loaded from {model_path}")


def save_train_report(report: Dict[str, Any], output_path: Path = TRAIN_REPORT_PATH) -> None:
    """
    Save training report to JSON.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump(report, f, indent=2)

    logger.info(f"Training report saved to {output_path}")


def load_train_report(report_path: Path = TRAIN_REPORT_PATH) -> Optional[Dict[str, Any]]:
    """
    Load training report from JSON.

    Returns:
        Training report dict or None if not found
    """
    report_path = Path(report_path)
    if not report_path.exists():
        return None

    try:
        with open(report_path, 'r') as f:
            return json.load(f)
    except Exception as e:
        logger.error(f"Error loading training report: {e}")
        return None
