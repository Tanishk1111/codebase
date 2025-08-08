"""Tests for Results class in SimpleCITTrainer module."""

import pytest
import torch
import os
import tempfile
import shutil
import numpy as np
from pathlib import Path

from spatx_core.trainers.cit_to_gene.simple_trainer import Results


class TestResults:
    """Test suite for Results class that tracks training metrics."""
    
    def test_results_initialization_no_save_path(self):
        """Test Results initialization without save path."""
        results = Results()
        
        # Check initial state
        assert results.save_path is None
        assert results.best_epoch == 0
        assert results.best_val_loss == float('inf')
        
        # Check metrics structure
        for phase in ['train_metrics', 'val_metrics']:
            metrics = getattr(results, phase)
            assert isinstance(metrics, dict)
            expected_keys = [
                'per_gene_loss', 'per_gene_pearson', 'mean_loss', 
                'mean_pearson', 'loss_variance', 'pearson_variance'
            ]
            for key in expected_keys:
                assert key in metrics
                assert isinstance(metrics[key], list)
                assert len(metrics[key]) == 0
        
        # Check best metrics structure
        assert 'per_gene' in results.best_metrics
        assert 'overall' in results.best_metrics
        
        # Check per-gene best metrics
        per_gene = results.best_metrics['per_gene']
        for key in ['best_loss', 'best_pearson', 'best_loss_epoch', 'best_pearson_epoch']:
            assert key in per_gene
            assert per_gene[key] is None
        
        # Check overall best metrics
        overall = results.best_metrics['overall']
        assert overall['best_mean_loss'] == float('inf')
        assert overall['best_mean_pearson'] == -1.0
        assert overall['best_loss_epoch'] == 0
        assert overall['best_pearson_epoch'] == 0

    def test_results_initialization_with_save_path(self, temp_dir):
        """Test Results initialization with save path."""
        save_path = os.path.join(temp_dir, 'results')
        results = Results(save_path=save_path)
        
        assert results.save_path == save_path
        assert results.best_epoch == 0
        assert results.best_val_loss == float('inf')

    @pytest.fixture
    def sample_predictions_targets(self, device):
        """Create sample predictions and targets for testing."""
        batch_size = 16
        num_genes = 5
        
        # Create realistic predictions and targets
        torch.manual_seed(42)
        predictions = torch.randn(batch_size, num_genes, device=device) * 2.0 + 1.0
        targets = predictions + torch.randn(batch_size, num_genes, device=device) * 0.5
        
        return predictions, targets

    def test_update_metrics_train_phase(self, sample_predictions_targets):
        """Test updating metrics for training phase."""
        results = Results()
        predictions, targets = sample_predictions_targets
        epoch = 0
        epoch_loss = 0.25
        
        results.update_metrics(epoch, 'train', predictions, targets, epoch_loss)
        
        # Check that metrics were updated
        train_metrics = results.train_metrics
        assert len(train_metrics['per_gene_loss']) == 1
        assert len(train_metrics['per_gene_pearson']) == 1
        assert len(train_metrics['mean_loss']) == 1
        assert len(train_metrics['mean_pearson']) == 1
        assert len(train_metrics['loss_variance']) == 1
        assert len(train_metrics['pearson_variance']) == 1
        
        # Check per-gene metrics structure
        assert len(train_metrics['per_gene_loss'][0]) == predictions.shape[1]
        assert len(train_metrics['per_gene_pearson'][0]) == predictions.shape[1]
        
        # Check mean loss matches input
        assert train_metrics['mean_loss'][0] == epoch_loss
        
        # Check all values are reasonable
        for loss in train_metrics['per_gene_loss'][0]:
            assert isinstance(loss, float)
            assert loss >= 0.0
        
        for pearson in train_metrics['per_gene_pearson'][0]:
            assert isinstance(pearson, float)
            assert -1.0 <= pearson <= 1.0
        
        # Validation metrics should be empty
        assert len(results.val_metrics['mean_loss']) == 0

    def test_update_metrics_val_phase_initializes_best_metrics(self, sample_predictions_targets):
        """Test updating metrics for validation phase initializes best metrics."""
        results = Results()
        predictions, targets = sample_predictions_targets
        epoch = 0
        epoch_loss = 0.25
        
        results.update_metrics(epoch, 'val', predictions, targets, epoch_loss)
        
        # Check that validation metrics were updated
        val_metrics = results.val_metrics
        assert len(val_metrics['mean_loss']) == 1
        assert val_metrics['mean_loss'][0] == epoch_loss
        
        # Check that best metrics were initialized
        num_genes = predictions.shape[1]
        per_gene = results.best_metrics['per_gene']
        assert len(per_gene['best_loss']) == num_genes
        assert len(per_gene['best_pearson']) == num_genes
        assert len(per_gene['best_loss_epoch']) == num_genes
        assert len(per_gene['best_pearson_epoch']) == num_genes
        
        # Check initial values
        for i in range(num_genes):
            assert per_gene['best_loss_epoch'][i] == epoch
            assert per_gene['best_pearson_epoch'][i] == epoch
        
        # Check overall best metrics updated
        overall = results.best_metrics['overall']
        assert overall['best_mean_loss'] == epoch_loss
        assert overall['best_loss_epoch'] == epoch
        assert overall['best_pearson_epoch'] == epoch
        
        # Check best validation loss tracking
        assert results.best_val_loss == epoch_loss
        assert results.best_epoch == epoch

    def test_update_metrics_multiple_epochs_improves_best(self, sample_predictions_targets):
        """Test that best metrics are updated across multiple epochs."""
        results = Results()
        predictions, targets = sample_predictions_targets
        
        # First epoch - baseline
        results.update_metrics(0, 'val', predictions, targets, 1.0)
        
        # Second epoch - better loss
        better_predictions = targets + torch.randn_like(targets) * 0.1  # Closer to targets
        results.update_metrics(1, 'val', better_predictions, targets, 0.5)
        
        # Third epoch - worse loss
        worse_predictions = targets + torch.randn_like(targets) * 2.0  # Further from targets
        results.update_metrics(2, 'val', worse_predictions, targets, 2.0)
        
        # Check that best metrics reflect the best epoch (epoch 1)
        assert results.best_metrics['overall']['best_mean_loss'] == 0.5
        assert results.best_metrics['overall']['best_loss_epoch'] == 1
        assert results.best_val_loss == 0.5
        assert results.best_epoch == 1

    def test_update_metrics_pearson_correlation_edge_cases(self, device):
        """Test Pearson correlation calculation with edge cases."""
        results = Results()
        batch_size = 10
        num_genes = 3
        
        # Create edge case data
        predictions = torch.zeros(batch_size, num_genes, device=device)
        targets = torch.zeros(batch_size, num_genes, device=device)
        
        # Gene 0: identical values (should give correlation issues)
        predictions[:, 0] = 1.0
        targets[:, 0] = 1.0
        
        # Gene 1: perfect correlation
        predictions[:, 1] = torch.arange(batch_size, dtype=torch.float32, device=device)
        targets[:, 1] = torch.arange(batch_size, dtype=torch.float32, device=device)
        
        # Gene 2: anti-correlation
        predictions[:, 2] = torch.arange(batch_size, dtype=torch.float32, device=device)
        targets[:, 2] = -torch.arange(batch_size, dtype=torch.float32, device=device)
        
        results.update_metrics(0, 'val', predictions, targets, 0.5)
        
        pearson_vals = results.val_metrics['per_gene_pearson'][0]
        
        # Gene 0: should handle constant values gracefully (return 0.0)
        assert pearson_vals[0] == 0.0
        
        # Gene 1: should be close to perfect correlation (1.0)
        assert abs(pearson_vals[1] - 1.0) < 1e-6
        
        # Gene 2: should be close to perfect anti-correlation (-1.0)
        assert abs(pearson_vals[2] - (-1.0)) < 1e-6

    def test_save_metrics_no_save_path(self):
        """Test that _save_metrics does nothing when no save path is provided."""
        results = Results()
        
        # This should not raise an error and should return immediately
        results._save_metrics()

    def test_save_metrics_with_save_path(self, temp_dir, sample_predictions_targets):
        """Test that _save_metrics creates files when save path is provided."""
        save_path = os.path.join(temp_dir, 'results')
        results = Results(save_path=save_path)
        predictions, targets = sample_predictions_targets
        
        # Add some metrics
        results.update_metrics(0, 'train', predictions, targets, 0.5)
        results.update_metrics(0, 'val', predictions, targets, 0.3)
        
        # Check that files were created
        assert os.path.exists(save_path)
        assert os.path.exists(os.path.join(save_path, 'train_metrics.txt'))
        assert os.path.exists(os.path.join(save_path, 'val_metrics.txt'))
        
        # Check file contents structure
        for phase in ['train', 'val']:
            file_path = os.path.join(save_path, f'{phase}_metrics.txt')
            with open(file_path, 'r') as f:
                content = f.read()
                assert "Best Overall Metrics:" in content
                assert "Best Mean Loss:" in content
                assert "Best Mean Pearson:" in content
                assert "Best Per-Gene Metrics:" in content
                assert "Per-Epoch Metrics:" in content
                assert "Epoch 0:" in content

    def test_metrics_variance_calculation(self, device):
        """Test that variance calculations are correct."""
        results = Results()
        batch_size = 8
        num_genes = 4
        
        # Create data with known variance properties
        predictions = torch.zeros(batch_size, num_genes, device=device)
        targets = torch.zeros(batch_size, num_genes, device=device)
        
        # Set specific values to get predictable variance
        for i in range(batch_size):
            predictions[i, :] = float(i)
            targets[i, :] = float(i)
        
        results.update_metrics(0, 'train', predictions, targets, 1.0)
        
        # All genes should have the same loss (0.0) and same pearson (1.0)
        loss_variance = results.train_metrics['loss_variance'][0]
        pearson_variance = results.train_metrics['pearson_variance'][0]
        
        # Since all genes have identical behavior, variance should be 0
        assert abs(loss_variance) < 1e-6
        assert abs(pearson_variance) < 1e-6

    def test_results_with_realistic_training_scenario(self, device):
        """Test Results with a realistic multi-epoch training scenario."""
        results = Results()
        batch_size = 32
        num_genes = 10
        num_epochs = 5
        
        torch.manual_seed(123)
        
        for epoch in range(num_epochs):
            # Simulate improving predictions over epochs
            noise_level = 1.0 / (epoch + 1)  # Decreasing noise
            
            # Training phase
            train_preds = torch.randn(batch_size, num_genes, device=device)
            train_targets = train_preds + torch.randn(batch_size, num_genes, device=device) * noise_level
            train_loss = 0.5 / (epoch + 1)  # Improving loss
            
            results.update_metrics(epoch, 'train', train_preds, train_targets, train_loss)
            
            # Validation phase
            val_preds = torch.randn(batch_size, num_genes, device=device)
            val_targets = val_preds + torch.randn(batch_size, num_genes, device=device) * noise_level
            val_loss = 0.3 / (epoch + 1)  # Improving validation loss
            
            results.update_metrics(epoch, 'val', val_preds, val_targets, val_loss)
        
        # Check that we have metrics for all epochs
        assert len(results.train_metrics['mean_loss']) == num_epochs
        assert len(results.val_metrics['mean_loss']) == num_epochs
        
        # Check that loss generally improved (last epoch should be best)
        assert results.best_epoch == num_epochs - 1
        assert results.best_val_loss == results.val_metrics['mean_loss'][-1]
        
        # Check that we have complete per-gene tracking
        for epoch in range(num_epochs):
            assert len(results.train_metrics['per_gene_loss'][epoch]) == num_genes
            assert len(results.val_metrics['per_gene_loss'][epoch]) == num_genes

    def test_results_per_gene_best_tracking(self, device):
        """Test that per-gene best metrics are tracked correctly."""
        results = Results()
        batch_size = 16
        num_genes = 3
        
        # Epoch 0: Gene 0 best, others poor
        preds_0 = torch.tensor([[1.0, 0.0, 0.0]] * batch_size, device=device)
        targets_0 = torch.tensor([[1.0, 1.0, 1.0]] * batch_size, device=device)
        results.update_metrics(0, 'val', preds_0, targets_0, 1.0)
        
        # Epoch 1: Gene 1 best, others poor
        preds_1 = torch.tensor([[0.0, 1.0, 0.0]] * batch_size, device=device)
        targets_1 = torch.tensor([[1.0, 1.0, 1.0]] * batch_size, device=device)
        results.update_metrics(1, 'val', preds_1, targets_1, 1.0)
        
        # Epoch 2: Gene 2 best, others poor
        preds_2 = torch.tensor([[0.0, 0.0, 1.0]] * batch_size, device=device)
        targets_2 = torch.tensor([[1.0, 1.0, 1.0]] * batch_size, device=device)
        results.update_metrics(2, 'val', preds_2, targets_2, 1.0)
        
        # Check that each gene's best epoch is tracked correctly
        per_gene = results.best_metrics['per_gene']
        assert per_gene['best_loss_epoch'][0] == 0  # Gene 0 was best in epoch 0
        assert per_gene['best_loss_epoch'][1] == 1  # Gene 1 was best in epoch 1
        assert per_gene['best_loss_epoch'][2] == 2  # Gene 2 was best in epoch 2

    def test_results_numerical_stability(self, device):
        """Test Results handles extreme numerical values gracefully."""
        results = Results()
        batch_size = 8
        num_genes = 2
        
        # Test with very large numbers
        large_preds = torch.full((batch_size, num_genes), 1e6, device=device)
        large_targets = torch.full((batch_size, num_genes), 1e6, device=device)
        results.update_metrics(0, 'train', large_preds, large_targets, 1e12)
        
        # Test with very small numbers
        small_preds = torch.full((batch_size, num_genes), 1e-6, device=device)
        small_targets = torch.full((batch_size, num_genes), 1e-6, device=device)
        results.update_metrics(1, 'train', small_preds, small_targets, 1e-12)
        
        # Should not crash and should produce finite values
        assert len(results.train_metrics['mean_loss']) == 2
        assert all(np.isfinite(loss) for loss in results.train_metrics['mean_loss'])
        assert all(np.isfinite(pearson) for epoch_pearson in results.train_metrics['per_gene_pearson'] 
                  for pearson in epoch_pearson)
