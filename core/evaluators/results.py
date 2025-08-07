from dataclasses import dataclass, field
from typing import List, Dict, Optional
import os
import json
import torch
from scipy.stats import pearsonr
import numpy as np

@dataclass
class Results:
    save_path: Optional[str] = None
    train_metrics: Dict[str, List] = field(default_factory=lambda: {
        'per_gene_loss': [],      # List[List[float]] - [epoch][gene_idx]
        'per_gene_pearson': [],   # List[List[float]] - [epoch][gene_idx]
        'mean_loss': [],          # List[float] - [epoch]
        'mean_pearson': [],       # List[float] - [epoch]
    })
    val_metrics: Dict[str, List] = field(default_factory=lambda: {
        'per_gene_loss': [],      # List[List[float]] - [epoch][gene_idx]
        'per_gene_pearson': [],   # List[List[float]] - [epoch][gene_idx]
        'mean_loss': [],          # List[float] - [epoch]
        'mean_pearson': [],       # List[float] - [epoch]
    })

    def update_metrics(self, epoch: int, phase: str, 
                      predictions: torch.Tensor, targets: torch.Tensor, 
                      loss: float):
        """
        Update metrics for the given epoch and phase (train/val).
        Args:
            epoch (int): Current epoch number
            phase (str): Either 'train' or 'val'
            predictions (torch.Tensor): Model predictions (batch_size, num_genes)
            targets (torch.Tensor): Ground truth values (batch_size, num_genes)
            loss (float): Average loss for the epoch
        """
        metrics = self.train_metrics if phase == 'train' else self.val_metrics
        
        # Convert tensors to numpy for computing metrics
        preds_np = predictions.cpu().numpy()
        targets_np = targets.cpu().numpy()
        
        # Initialize lists for this epoch if needed
        if len(metrics['per_gene_loss']) <= epoch:
            metrics['per_gene_loss'].append([])
            metrics['per_gene_pearson'].append([])
            metrics['mean_loss'].append(0.0)
            metrics['mean_pearson'].append(0.0)
        
        # Compute per-gene metrics
        num_genes = predictions.shape[1]
        per_gene_loss = []
        per_gene_pearson = []
        
        for gene_idx in range(num_genes):
            # MSE loss for each gene
            gene_loss = ((preds_np[:, gene_idx] - targets_np[:, gene_idx])**2).mean()
            per_gene_loss.append(gene_loss)
            
            # Pearson correlation for each gene
            try:
                corr, _ = pearsonr(preds_np[:, gene_idx], targets_np[:, gene_idx])
                per_gene_pearson.append(corr if not np.isnan(corr) else 0.0)
            except:
                per_gene_pearson.append(0.0)
        
        # Update metrics
        metrics['per_gene_loss'][epoch] = per_gene_loss
        metrics['per_gene_pearson'][epoch] = per_gene_pearson
        metrics['mean_loss'][epoch] = loss
        metrics['mean_pearson'][epoch] = np.mean(per_gene_pearson)
        
        # Save results if path is provided
        if self.save_path is not None:
            self.save()
    
    def save(self):
        """Save results to JSON file."""
        if self.save_path is None:
            return
        
        # Prepare data for serialization
        data = {
            'train': {k: v for k, v in self.train_metrics.items()},
            'val': {k: v for k, v in self.val_metrics.items()}
        }
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(self.save_path), exist_ok=True)
        
        # Save to file
        with open(self.save_path, 'w') as f:
            json.dump(data, f, indent=4)
    
    def load(self):
        """Load results from JSON file."""
        if self.save_path is None or not os.path.exists(self.save_path):
            return
        
        with open(self.save_path, 'r') as f:
            data = json.load(f)
        
        self.train_metrics = data['train']
        self.val_metrics = data['val']
