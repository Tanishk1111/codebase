"""Tests for SimpleCITTrainer class."""

import pytest
import torch
import torch.nn as nn
import os
import tempfile
import shutil
import logging
import pandas as pd
import numpy as np
from PIL import Image
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path

from spatx_core.trainers.cit_to_gene.simple_trainer import SimpleCITTrainer, Results
from spatx_core.data_adapters import BreastDataAdapter
from spatx_core.data import DataPoint
from spatx_core.models.cit_to_gene import CIT, CITGenePredictor, CombinedLoss


class TestSimpleCITTrainer:
    """Test suite for SimpleCITTrainer class."""
    
    @pytest.fixture
    def mock_train_adapter(self, dummy123_gene_ids, temp_dir):
        """Create a mock training data adapter."""
        adapter = Mock()
        adapter.gene_ids = dummy123_gene_ids
        adapter.__len__ = Mock(return_value=20)
        
        # Create dummy image files for DataPoint
        image_paths = []
        for i in range(20):
            img_path = os.path.join(temp_dir, f'train_img_{i}.png')
            # Create a minimal PNG file
            img = Image.fromarray(np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8))
            img.save(img_path)
            image_paths.append(img_path)
        
        # Mock data points with correct constructor
        data_points = []
        for i in range(20):
            dp = DataPoint(
                x=i % 5,
                y=i // 5,
                img_patch_path=image_paths[i],
                gene_expression={gene: float(i + j) for j, gene in enumerate(dummy123_gene_ids)}
            )
            data_points.append(dp)
        
        adapter.__iter__ = Mock(return_value=iter(data_points))
        adapter.__getitem__ = Mock(side_effect=lambda i: data_points[i])
        return adapter

    @pytest.fixture
    def mock_val_adapter(self, dummy123_gene_ids, temp_dir):
        """Create a mock validation data adapter."""
        adapter = Mock()
        adapter.gene_ids = dummy123_gene_ids
        adapter.__len__ = Mock(return_value=10)
        
        # Create dummy image files for DataPoint
        image_paths = []
        for i in range(10):
            img_path = os.path.join(temp_dir, f'val_img_{i}.png')
            # Create a minimal PNG file
            img = Image.fromarray(np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8))
            img.save(img_path)
            image_paths.append(img_path)
        
        # Mock data points with correct constructor
        data_points = []
        for i in range(10):
            dp = DataPoint(
                x=i % 3,
                y=i // 3,
                img_patch_path=image_paths[i],
                gene_expression={gene: float(i + j + 100) for j, gene in enumerate(dummy123_gene_ids)}
            )
            data_points.append(dp)
        
        adapter.__iter__ = Mock(return_value=iter(data_points))
        adapter.__getitem__ = Mock(side_effect=lambda i: data_points[i])
        return adapter

    def test_trainer_initialization_basic(self, mock_train_adapter, mock_val_adapter, device):
        """Test basic trainer initialization."""
        trainer = SimpleCITTrainer(
            train_adapter=mock_train_adapter,
            validation_adapter=mock_val_adapter,
            device=device
        )
        
        assert trainer.num_epochs == 100  # default
        assert trainer.learning_rate == 0.001  # default
        assert trainer.batch_size == 8  # default
        assert trainer.num_workers == 4  # default
        assert trainer.log_interval == 1  # default
        assert trainer.device == device
        assert trainer.num_genes == len(mock_train_adapter.gene_ids)
        assert trainer.gene_ids == mock_train_adapter.gene_ids
        assert isinstance(trainer.results, Results)

    def test_trainer_initialization_custom_params(self, mock_train_adapter, mock_val_adapter, device, temp_dir):
        """Test trainer initialization with custom parameters."""
        results_path = os.path.join(temp_dir, 'custom_results')
        
        trainer = SimpleCITTrainer(
            train_adapter=mock_train_adapter,
            validation_adapter=mock_val_adapter,
            num_epochs=50,
            learning_rate=0.005,
            device=device,
            results_path=results_path,
            batch_size=4,
            num_workers=2,
            log_interval=5
        )
        
        assert trainer.num_epochs == 50
        assert trainer.learning_rate == 0.005
        assert trainer.batch_size == 4
        assert trainer.num_workers == 2
        assert trainer.log_interval == 5
        assert trainer.results.save_path == results_path
        assert os.path.exists(results_path)

    def test_trainer_initialization_empty_dataset_error(self, dummy123_gene_ids):
        """Test that empty datasets raise ValueError."""
        empty_adapter = Mock()
        empty_adapter.gene_ids = dummy123_gene_ids
        empty_adapter.__len__ = Mock(return_value=0)
        
        valid_adapter = Mock()
        valid_adapter.gene_ids = dummy123_gene_ids
        valid_adapter.__len__ = Mock(return_value=10)
        
        # Empty training dataset
        with pytest.raises(ValueError, match="Empty dataset detected"):
            SimpleCITTrainer(train_adapter=empty_adapter, validation_adapter=valid_adapter)
        
        # Empty validation dataset  
        with pytest.raises(ValueError, match="Empty dataset detected"):
            SimpleCITTrainer(train_adapter=valid_adapter, validation_adapter=empty_adapter)

    def test_trainer_initialization_batch_size_too_large_error(self, mock_train_adapter, mock_val_adapter):
        """Test that batch size larger than dataset raises ValueError."""
        # Batch size larger than training dataset
        with pytest.raises(ValueError, match="Batch size cannot be larger than train dataset size"):
            SimpleCITTrainer(
                train_adapter=mock_train_adapter, 
                validation_adapter=mock_val_adapter,
                batch_size=25  # mock_train_adapter has 20 samples
            )
        
        # Batch size larger than validation dataset
        with pytest.raises(ValueError, match="Batch size cannot be larger than validation dataset size"):
            SimpleCITTrainer(
                train_adapter=mock_train_adapter,
                validation_adapter=mock_val_adapter, 
                batch_size=15  # mock_val_adapter has 10 samples
            )

    def test_trainer_initialization_mismatched_gene_ids_error(self):
        """Test that mismatched gene IDs raise ValueError."""
        train_adapter = Mock()
        train_adapter.gene_ids = ['gene1', 'gene2', 'gene3']
        train_adapter.__len__ = Mock(return_value=10)
        
        val_adapter = Mock()
        val_adapter.gene_ids = ['gene1', 'gene2', 'gene4']  # Different gene
        val_adapter.__len__ = Mock(return_value=10)
        
        with pytest.raises(ValueError, match="Train and validation adapters must have the same gene IDs"):
            SimpleCITTrainer(train_adapter=train_adapter, validation_adapter=val_adapter)

    def test_trainer_initialization_invalid_device_error(self, mock_train_adapter, mock_val_adapter):
        """Test that invalid device raises ValueError."""
        with pytest.raises(ValueError, match="The device must be cpu or cuda"):
            SimpleCITTrainer(
                train_adapter=mock_train_adapter,
                validation_adapter=mock_val_adapter,
                device='invalid_device'
            )

    # @patch('torch.cuda.is_available', False)
    # def test_trainer_initialization_cuda_unavailable_error(self, mock_train_adapter, mock_val_adapter):
    #     """Test that CUDA device raises error when CUDA is unavailable."""
    #     with pytest.raises(ValueError, match="Cuda is not available"):
    #         SimpleCITTrainer(
    #             train_adapter=mock_train_adapter,
    #             validation_adapter=mock_val_adapter,
    #             device='cuda'
    #         )

    def test_trainer_initialization_non_writable_results_path_error(self, mock_train_adapter, mock_val_adapter):
        """Test that non-writable results path raises ValueError."""
        # Mock both makedirs and access to test the validation logic
        with patch('os.makedirs') as mock_makedirs, \
             patch('os.access') as mock_access:
            mock_makedirs.return_value = None  # makedirs succeeds
            mock_access.return_value = False  # but path is not writable
            
            with pytest.raises(ValueError, match="is not writable"):
                SimpleCITTrainer(
                    train_adapter=mock_train_adapter,
                    validation_adapter=mock_val_adapter,
                    results_path="/some/path/results"
                )

    def test_trainer_data_initialization(self, mock_train_adapter, mock_val_adapter, device):
        """Test that trainer properly initializes Data objects."""
        trainer = SimpleCITTrainer(
            train_adapter=mock_train_adapter,
            validation_adapter=mock_val_adapter,
            device=device
        )
        
        # Check that Data objects were created
        assert hasattr(trainer, 'train_data')
        assert hasattr(trainer, 'validation_data')
        
        # Check that gene IDs are properly set
        assert trainer.gene_ids == mock_train_adapter.gene_ids
        assert trainer.num_genes == len(mock_train_adapter.gene_ids)

    @patch('spatx_core.trainers.cit_to_gene.simple_trainer.logger')
    def test_trainer_train_logging_initialization(self, mock_logger, mock_train_adapter, mock_val_adapter, device):
        """Test that training initialization logging works correctly."""
        trainer = SimpleCITTrainer(
            train_adapter=mock_train_adapter,
            validation_adapter=mock_val_adapter,
            num_epochs=2,
            batch_size=4,
            device=device
        )
        
        # Mock the model components to avoid actual training
        with patch('spatx_core.trainers.cit_to_gene.simple_trainer.CIT'), \
             patch('spatx_core.trainers.cit_to_gene.simple_trainer.CITGenePredictor'), \
             patch('spatx_core.trainers.cit_to_gene.simple_trainer.CombinedLoss'), \
             patch('spatx_core.trainers.cit_to_gene.simple_trainer.DataLoader') as mock_dataloader:
            
            # Mock empty dataloader to avoid actual iteration
            mock_dataloader.return_value = []
            
            try:
                trainer.train()
            except:
                pass  # We expect this to fail, we're just testing logging
            
            # Check that initialization logging was called
            mock_logger.info.assert_any_call("=" * 60)
            mock_logger.info.assert_any_call("Training Initialization")
            mock_logger.info.assert_any_call(f"Starting training with {trainer.num_epochs} epochs")
            mock_logger.info.assert_any_call(f"Train dataset: {len(mock_train_adapter)} samples")
            mock_logger.info.assert_any_call(f"Validation dataset: {len(mock_val_adapter)} samples")

    @patch('spatx_core.trainers.cit_to_gene.simple_trainer.CIT')
    @patch('spatx_core.trainers.cit_to_gene.simple_trainer.CITGenePredictor')
    @patch('spatx_core.trainers.cit_to_gene.simple_trainer.CombinedLoss')
    @patch('spatx_core.trainers.cit_to_gene.simple_trainer.DataLoader')
    @patch('spatx_core.trainers.cit_to_gene.simple_trainer.optim.Adam')
    def test_trainer_model_initialization(self, mock_adam, mock_dataloader, mock_loss, mock_predictor, mock_cit,
                                        mock_train_adapter, mock_val_adapter, device):
        """Test that trainer properly initializes model components."""
        trainer = SimpleCITTrainer(
            train_adapter=mock_train_adapter,
            validation_adapter=mock_val_adapter,
            learning_rate=0.005,
            device=device
        )
        
        # Mock dataloader to return empty iterator
        mock_dataloader.return_value = iter([])
        
        # Mock model components
        mock_backbone = Mock()
        mock_cit.return_value = mock_backbone
        
        mock_model = Mock()
        mock_model.to.return_value = mock_model
        mock_model.parameters.return_value = [torch.randn(10, requires_grad=True)]
        mock_predictor.return_value = mock_model
        
        mock_criterion = Mock()
        mock_criterion.to.return_value = mock_criterion
        mock_loss.return_value = mock_criterion
        
        mock_optimizer = Mock()
        mock_adam.return_value = mock_optimizer
        
        try:
            trainer.train()
        except:
            pass  # Expected to fail due to mocking
        
        # Check that components were initialized correctly
        mock_cit.assert_called_once_with(
            img_size=224, in_chans=3, embed_dim=96,
            depths=[2,2,6,2], num_heads=[3,6,12,24],
            device=device
        )
        mock_predictor.assert_called_once_with(mock_backbone, num_genes=trainer.num_genes)
        mock_model.to.assert_called_once_with(device)
        mock_adam.assert_called_once_with(mock_model.parameters(), lr=0.005)
        mock_loss.assert_called_once_with(alpha=0.5, reg=1.0)
        mock_criterion.to.assert_called_once_with(device)

    def test_trainer_train_with_minimal_epochs(self, mock_train_adapter, mock_val_adapter, device):
        """Test training with minimal setup for 1 epoch."""
        # Reduce dataset sizes for faster testing
        mock_train_adapter.__len__ = Mock(return_value=4)
        mock_val_adapter.__len__ = Mock(return_value=2)
        
        trainer = SimpleCITTrainer(
            train_adapter=mock_train_adapter,
            validation_adapter=mock_val_adapter,
            num_epochs=1,
            batch_size=2,
            device=device,
            num_workers=0  # Avoid multiprocessing issues in tests
        )
        
        # This is a more complex test that would require actual model training
        # For unit testing, we focus on initialization and parameter validation
        # Full integration testing will be in the integration test suite
        
        assert trainer.num_epochs == 1
        assert trainer.batch_size == 2
        assert trainer.device == device

    def test_trainer_results_integration(self, mock_train_adapter, mock_val_adapter, device, temp_dir):
        """Test that trainer properly integrates with Results object."""
        results_path = os.path.join(temp_dir, 'trainer_results')
        
        trainer = SimpleCITTrainer(
            train_adapter=mock_train_adapter,
            validation_adapter=mock_val_adapter,
            device=device,
            results_path=results_path
        )
        
        # Check Results object configuration
        assert isinstance(trainer.results, Results)
        assert trainer.results.save_path == results_path
        assert os.path.exists(results_path)

    def test_trainer_device_none_handling(self, mock_train_adapter, mock_val_adapter):
        """Test that device=None is handled correctly."""
        trainer = SimpleCITTrainer(
            train_adapter=mock_train_adapter,
            validation_adapter=mock_val_adapter,
            device=None
        )
        
        assert trainer.device is None

    @pytest.mark.parametrize("num_epochs,batch_size,learning_rate", [
        (1, 2, 0.001),
        (5, 4, 0.01),
        (10, 8, 0.0001),
    ])
    def test_trainer_parameter_combinations(self, mock_train_adapter, mock_val_adapter, device,
                                          num_epochs, batch_size, learning_rate):
        """Test trainer with various parameter combinations."""
        # Ensure adapters are large enough for batch sizes
        mock_train_adapter.__len__ = Mock(return_value=max(20, batch_size * 2))
        mock_val_adapter.__len__ = Mock(return_value=max(20, batch_size * 2))
        
        trainer = SimpleCITTrainer(
            train_adapter=mock_train_adapter,
            validation_adapter=mock_val_adapter,
            num_epochs=num_epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            device=device
        )
        
        assert trainer.num_epochs == num_epochs
        assert trainer.batch_size == batch_size
        assert trainer.learning_rate == learning_rate

    def test_trainer_gene_consistency_validation(self, temp_dir):
        """Test that trainer validates gene ID consistency between adapters."""
        gene_ids = ['GENE1', 'GENE2', 'GENE3']
        
        # Create train adapter with actual DataPoints
        train_adapter = Mock()
        train_adapter.gene_ids = gene_ids
        train_adapter.__len__ = Mock(return_value=1)
        
        # Create minimal image file
        img_path = os.path.join(temp_dir, 'test_img.png')
        from PIL import Image
        import numpy as np
        img = Image.fromarray(np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8))
        img.save(img_path)
        
        train_dp = DataPoint(x=0, y=0, img_patch_path=img_path, gene_expression={'GENE1': 1.0, 'GENE2': 2.0, 'GENE3': 3.0})
        train_adapter.__iter__ = Mock(return_value=iter([train_dp]))
        train_adapter.__getitem__ = Mock(side_effect=lambda i: train_dp)
        
        # Create validation adapter with same genes
        val_adapter = Mock()
        val_adapter.gene_ids = gene_ids  # Same genes
        val_adapter.__len__ = Mock(return_value=1)
        
        val_dp = DataPoint(x=1, y=1, img_patch_path=img_path, gene_expression={'GENE1': 4.0, 'GENE2': 5.0, 'GENE3': 6.0})
        val_adapter.__iter__ = Mock(return_value=iter([val_dp]))
        val_adapter.__getitem__ = Mock(side_effect=lambda i: val_dp)
        
        # Should work fine
        trainer = SimpleCITTrainer(
            train_adapter=train_adapter,
            validation_adapter=val_adapter,
            device='cpu',
            batch_size=1
        )
        
        assert trainer.gene_ids == gene_ids
        assert trainer.num_genes == len(gene_ids)

    def test_trainer_logging_configuration(self, mock_train_adapter, mock_val_adapter, device):
        """Test trainer logging interval configuration."""
        trainer = SimpleCITTrainer(
            train_adapter=mock_train_adapter,
            validation_adapter=mock_val_adapter,
            device=device,
            log_interval=10
        )
        
        assert trainer.log_interval == 10

    def test_trainer_memory_cleanup_attributes(self, mock_train_adapter, mock_val_adapter, device):
        """Test that trainer has necessary attributes for memory management."""
        trainer = SimpleCITTrainer(
            train_adapter=mock_train_adapter,
            validation_adapter=mock_val_adapter,
            device=device
        )
        
        # Check that all necessary attributes exist
        required_attrs = [
            'num_epochs', 'learning_rate', 'batch_size', 'num_workers',
            'log_interval', 'device', 'results', 'train_data', 
            'validation_data', 'gene_ids', 'num_genes'
        ]
        
        for attr in required_attrs:
            assert hasattr(trainer, attr), f"Missing attribute: {attr}"

    def test_trainer_edge_case_single_sample_datasets(self, dummy123_gene_ids, temp_dir):
        """Test trainer with single-sample datasets."""
        # Create single-sample adapters with actual DataPoints
        img_path = os.path.join(temp_dir, 'single_test_img.png')
        img = Image.fromarray(np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8))
        img.save(img_path)
        
        train_adapter = Mock()
        train_adapter.gene_ids = dummy123_gene_ids
        train_adapter.__len__ = Mock(return_value=1)
        
        train_dp = DataPoint(x=0, y=0, img_patch_path=img_path, 
                           gene_expression={gene: float(i) for i, gene in enumerate(dummy123_gene_ids)})
        train_adapter.__iter__ = Mock(return_value=iter([train_dp]))
        train_adapter.__getitem__ = Mock(side_effect=lambda i: train_dp)
        
        val_adapter = Mock()
        val_adapter.gene_ids = dummy123_gene_ids
        val_adapter.__len__ = Mock(return_value=1)
        
        val_dp = DataPoint(x=1, y=1, img_patch_path=img_path,
                         gene_expression={gene: float(i + 10) for i, gene in enumerate(dummy123_gene_ids)})
        val_adapter.__iter__ = Mock(return_value=iter([val_dp]))
        val_adapter.__getitem__ = Mock(side_effect=lambda i: val_dp)
        
        trainer = SimpleCITTrainer(
            train_adapter=train_adapter,
            validation_adapter=val_adapter,
            batch_size=1,  # Must be 1 for single-sample datasets
            device='cpu'
        )
        
        assert trainer.batch_size == 1
        assert trainer.num_genes == len(dummy123_gene_ids)

    def test_trainer_repr_or_str_methods(self, mock_train_adapter, mock_val_adapter, device):
        """Test that trainer object can be represented as string (for debugging)."""
        trainer = SimpleCITTrainer(
            train_adapter=mock_train_adapter,
            validation_adapter=mock_val_adapter,
            device=device
        )
        
        # Should not raise an error
        str_repr = str(trainer)
        assert isinstance(str_repr, str)
        assert len(str_repr) > 0
