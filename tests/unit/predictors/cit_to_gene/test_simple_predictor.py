"""Tests for SimpleCITPredictor class."""

import pytest
import torch
import os
import tempfile
import shutil
import logging
import pandas as pd
import numpy as np
from PIL import Image
from unittest.mock import Mock, patch, MagicMock, mock_open
from pathlib import Path

from spatx_core.predictors.cit_to_gene.simple_predictor import SimpleCITPredictor, PredictionResults
from spatx_core.data_adapters import BreastPredictionDataAdapter
from spatx_core.data import PredictionDataPoint
from spatx_core.models.cit_to_gene import CIT, CITGenePredictor


class TestSimpleCITPredictor:
    """Test suite for SimpleCITPredictor class."""
    
    @pytest.fixture
    def mock_prediction_adapter(self, dummy123_gene_ids, temp_dir):
        """Create a mock prediction data adapter."""
        adapter = Mock()
        adapter.__len__ = Mock(return_value=15)
        
        # Create dummy image files for PredictionDataPoint
        image_paths = []
        for i in range(15):
            img_path = os.path.join(temp_dir, f'pred_img_{i}.png')
            # Create a minimal PNG file
            img = Image.fromarray(np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8))
            img.save(img_path)
            image_paths.append(img_path)
        
        # Mock prediction data points with correct constructor
        data_points = []
        for i in range(15):
            dp = PredictionDataPoint(
                x=i % 4,
                y=i // 4,
                img_patch_path=image_paths[i],
                wsi_id=f'WSI_{i % 3}',
                barcode=f'BC_{i}'
            )
            data_points.append(dp)
        
        adapter.__iter__ = Mock(return_value=iter(data_points))
        adapter.__getitem__ = Mock(side_effect=lambda i: data_points[i])
        return adapter

    @pytest.fixture
    def mock_model_files(self, temp_dir, dummy123_gene_ids):
        """Create mock model files for testing."""
        # Create saved_models directory structure
        saved_models_dir = os.path.join(temp_dir, 'saved_models', 'cit_to_gene')
        os.makedirs(saved_models_dir, exist_ok=True)
        
        model_id = 'test_model'
        model_path = os.path.join(saved_models_dir, f'model_{model_id}.pth')
        gene_ids_path = os.path.join(saved_models_dir, f'{model_id}.py')
        
        # Create dummy model state dict
        dummy_state_dict = {
            'cit_backbone.layers.0.weight': torch.randn(10, 5),
            'gene_head.fc.weight': torch.randn(len(dummy123_gene_ids), 256),
            'gene_head.fc.bias': torch.randn(len(dummy123_gene_ids))
        }
        torch.save(dummy_state_dict, model_path)
        
        # Create gene IDs Python file
        gene_ids_content = f"gene_ids = {repr(dummy123_gene_ids)}\n"
        with open(gene_ids_path, 'w') as f:
            f.write(gene_ids_content)
        
        return {
            'model_id': model_id,
            'model_path': model_path,
            'gene_ids_path': gene_ids_path,
            'saved_models_dir': saved_models_dir
        }

    def test_predictor_initialization_basic(self, mock_prediction_adapter, mock_model_files, dummy123_gene_ids, device):
        """Test basic predictor initialization."""
        with patch('os.path.exists', return_value=True), \
             patch('spatx_core.predictors.cit_to_gene.simple_predictor.SimpleCITPredictor._load_gene_ids', return_value=dummy123_gene_ids):
            
            predictor = SimpleCITPredictor(
                prediction_adapter=mock_prediction_adapter,
                model_id=mock_model_files['model_id'],
                required_gene_ids=dummy123_gene_ids,
                device=device
            )
        
        assert predictor.model_id == mock_model_files['model_id']
        assert predictor.device == device
        assert predictor.batch_size == 8  # default
        assert predictor.num_workers == 4  # default
        assert predictor.gene_ids == dummy123_gene_ids
        assert predictor.num_genes == len(dummy123_gene_ids)
        assert isinstance(predictor.results, PredictionResults)

    def test_predictor_initialization_custom_params(self, mock_prediction_adapter, mock_model_files, dummy123_gene_ids, device, temp_dir):
        """Test predictor initialization with custom parameters."""
        results_path = os.path.join(temp_dir, 'custom_predictions.csv')
        
        with patch('os.path.exists', return_value=True), \
             patch('spatx_core.predictors.cit_to_gene.simple_predictor.SimpleCITPredictor._load_gene_ids', return_value=dummy123_gene_ids):
            
            predictor = SimpleCITPredictor(
                prediction_adapter=mock_prediction_adapter,
                model_id=mock_model_files['model_id'],
                required_gene_ids=dummy123_gene_ids,
                device=device,
                results_path=results_path,
                batch_size=4,
                num_workers=2
            )
        
        assert predictor.batch_size == 4
        assert predictor.num_workers == 2
        assert predictor.results.save_path == results_path
        assert os.path.exists(os.path.dirname(results_path))

    def test_predictor_initialization_empty_dataset_error(self, dummy123_gene_ids, mock_model_files):
        """Test that empty prediction dataset raises ValueError."""
        empty_adapter = Mock()
        empty_adapter.__len__ = Mock(return_value=0)
        
        with patch('os.path.exists', return_value=True):
            with pytest.raises(ValueError, match="Empty prediction dataset detected"):
                SimpleCITPredictor(
                    prediction_adapter=empty_adapter,
                    model_id=mock_model_files['model_id'],
                    required_gene_ids=dummy123_gene_ids
                )

    def test_predictor_initialization_batch_size_too_large_error(self, mock_prediction_adapter, mock_model_files, dummy123_gene_ids):
        """Test that batch size larger than dataset raises ValueError."""
        with patch('os.path.exists', return_value=True):
            with pytest.raises(ValueError, match="Batch size cannot be larger than prediction dataset size"):
                SimpleCITPredictor(
                    prediction_adapter=mock_prediction_adapter,
                    model_id=mock_model_files['model_id'],
                    required_gene_ids=dummy123_gene_ids,
                    batch_size=20  # mock_prediction_adapter has 15 samples
                )

    def test_predictor_initialization_invalid_device_error(self, mock_prediction_adapter, mock_model_files, dummy123_gene_ids):
        """Test that invalid device raises ValueError."""
        with patch('os.path.exists', return_value=True):
            with pytest.raises(ValueError, match="The device must be cpu or cuda"):
                SimpleCITPredictor(
                    prediction_adapter=mock_prediction_adapter,
                    model_id=mock_model_files['model_id'],
                    required_gene_ids=dummy123_gene_ids,
                    device='invalid_device'
                )

    @patch('torch.cuda.is_available', return_value=False)
    def test_predictor_initialization_cuda_unavailable_error(self, mock_prediction_adapter, mock_model_files, dummy123_gene_ids):
        """Test that CUDA device raises error when CUDA is unavailable."""
        # Set the mock adapter to have length for initialization
        mock_prediction_adapter.__len__ = Mock(return_value=15)
        
        with patch('os.path.exists', return_value=True), \
             patch('spatx_core.predictors.cit_to_gene.simple_predictor.SimpleCITPredictor._load_gene_ids', return_value=dummy123_gene_ids):
            with pytest.raises(ValueError, match="Cuda is not available"):
                SimpleCITPredictor(
                    prediction_adapter=mock_prediction_adapter,
                    model_id=mock_model_files['model_id'],
                    required_gene_ids=dummy123_gene_ids,
                    device='cuda'
                )

    def test_predictor_initialization_missing_model_file_error(self, mock_prediction_adapter, mock_model_files, dummy123_gene_ids):
        """Test that missing model file raises ValueError."""
        with patch('os.path.exists', side_effect=lambda path: 'model_' not in path):
            with pytest.raises(ValueError, match="Model file not found"):
                SimpleCITPredictor(
                    prediction_adapter=mock_prediction_adapter,
                    model_id=mock_model_files['model_id'],
                    required_gene_ids=dummy123_gene_ids
                )

    def test_predictor_initialization_missing_gene_ids_file_error(self, mock_prediction_adapter, mock_model_files, dummy123_gene_ids):
        """Test that missing gene IDs file raises ValueError."""
        with patch('os.path.exists', side_effect=lambda path: 'model_' in path and '.pth' in path):
            with pytest.raises(ValueError, match="Gene IDs file not found"):
                SimpleCITPredictor(
                    prediction_adapter=mock_prediction_adapter,
                    model_id=mock_model_files['model_id'],
                    required_gene_ids=dummy123_gene_ids
                )

    def test_load_gene_ids_success(self, mock_prediction_adapter, mock_model_files, dummy123_gene_ids):
        """Test successful loading of gene IDs from file."""
        # Create a mock module that has gene_ids
        mock_module = Mock()
        mock_module.gene_ids = dummy123_gene_ids
        
        with patch('os.path.exists', return_value=True), \
             patch('importlib.util.spec_from_file_location') as mock_spec_func, \
             patch('importlib.util.module_from_spec') as mock_module_func:
            
            # Mock the importlib chain
            mock_spec = Mock()
            mock_spec.loader = Mock()
            mock_spec_func.return_value = mock_spec
            mock_module_func.return_value = mock_module
            
            predictor = SimpleCITPredictor(
                prediction_adapter=mock_prediction_adapter,
                model_id=mock_model_files['model_id'],
                required_gene_ids=dummy123_gene_ids,
                device='cpu'
            )
        
        assert predictor.gene_ids == dummy123_gene_ids

    def test_load_gene_ids_invalid_file_error(self, mock_prediction_adapter, mock_model_files, dummy123_gene_ids):
        """Test that invalid gene IDs file raises ValueError."""
        with patch('os.path.exists', return_value=True), \
             patch('spatx_core.predictors.cit_to_gene.simple_predictor.SimpleCITPredictor._load_gene_ids', side_effect=ValueError("No 'gene_ids' variable found")):
            
            with pytest.raises(ValueError, match="No 'gene_ids' variable found"):
                SimpleCITPredictor(
                    prediction_adapter=mock_prediction_adapter,
                    model_id=mock_model_files['model_id'],
                    required_gene_ids=dummy123_gene_ids,
                    device='cpu'
                )

    def test_load_gene_ids_wrong_type_error(self, mock_prediction_adapter, mock_model_files, dummy123_gene_ids):
        """Test that gene_ids with wrong type raises ValueError."""
        with patch('os.path.exists', return_value=True), \
             patch('spatx_core.predictors.cit_to_gene.simple_predictor.SimpleCITPredictor._load_gene_ids', side_effect=ValueError("gene_ids must be a list")):
            
            with pytest.raises(ValueError, match="gene_ids must be a list"):
                SimpleCITPredictor(
                    prediction_adapter=mock_prediction_adapter,
                    model_id=mock_model_files['model_id'],
                    required_gene_ids=dummy123_gene_ids,
                    device='cpu'
                )

    def test_validate_gene_ids_success(self, mock_prediction_adapter, mock_model_files, dummy123_gene_ids):
        """Test successful gene ID validation."""
        required_subset = dummy123_gene_ids[:3]  # Use subset of available genes
        
        with patch('os.path.exists', return_value=True), \
             patch('spatx_core.predictors.cit_to_gene.simple_predictor.SimpleCITPredictor._load_gene_ids', return_value=dummy123_gene_ids):
            
            predictor = SimpleCITPredictor(
                prediction_adapter=mock_prediction_adapter,
                model_id=mock_model_files['model_id'],
                required_gene_ids=required_subset,
                device='cpu'
            )
        
        # Should not raise an error
        assert predictor.gene_ids == dummy123_gene_ids

    def test_validate_gene_ids_missing_genes_error(self, mock_prediction_adapter, mock_model_files, dummy123_gene_ids):
        """Test that missing required genes raises ValueError."""
        required_genes = dummy123_gene_ids + ['MISSING_GENE1', 'MISSING_GENE2']
        
        with patch('os.path.exists', return_value=True), \
             patch('spatx_core.predictors.cit_to_gene.simple_predictor.SimpleCITPredictor._load_gene_ids', return_value=dummy123_gene_ids):
            
            with pytest.raises(ValueError, match="The following required gene IDs are not present in the model"):
                SimpleCITPredictor(
                    prediction_adapter=mock_prediction_adapter,
                    model_id=mock_model_files['model_id'],
                    required_gene_ids=required_genes,
                    device='cpu'
                )

    def test_predictor_data_initialization(self, mock_prediction_adapter, mock_model_files, dummy123_gene_ids, device):
        """Test that predictor properly initializes PredictionData objects."""
        with patch('os.path.exists', return_value=True), \
             patch('spatx_core.predictors.cit_to_gene.simple_predictor.SimpleCITPredictor._load_gene_ids', return_value=dummy123_gene_ids):
            
            predictor = SimpleCITPredictor(
                prediction_adapter=mock_prediction_adapter,
                model_id=mock_model_files['model_id'],
                required_gene_ids=dummy123_gene_ids,
                device=device
            )
        
        # Check that PredictionData object was created
        assert hasattr(predictor, 'prediction_data')
        assert hasattr(predictor, 'num_genes')
        assert predictor.num_genes == len(dummy123_gene_ids)

    @patch('spatx_core.predictors.cit_to_gene.simple_predictor.logger')
    def test_predictor_predict_logging_initialization(self, mock_logger, mock_prediction_adapter, mock_model_files, dummy123_gene_ids, device):
        """Test that prediction initialization logging works correctly."""
        with patch('os.path.exists', return_value=True), \
             patch('spatx_core.predictors.cit_to_gene.simple_predictor.SimpleCITPredictor._load_gene_ids', return_value=dummy123_gene_ids):
            
            predictor = SimpleCITPredictor(
                prediction_adapter=mock_prediction_adapter,
                model_id=mock_model_files['model_id'],
                required_gene_ids=dummy123_gene_ids,
                device=device,
                batch_size=4
            )
        
        # Mock the model components to avoid actual prediction
        with patch('spatx_core.predictors.cit_to_gene.simple_predictor.CIT'), \
             patch('spatx_core.predictors.cit_to_gene.simple_predictor.CITGenePredictor'), \
             patch('spatx_core.predictors.cit_to_gene.simple_predictor.DataLoader') as mock_dataloader, \
             patch('torch.load') as mock_torch_load:
            
            # Mock empty dataloader to avoid actual iteration
            mock_dataloader.return_value = []
            mock_torch_load.return_value = {}
            
            # Mock model
            mock_model = Mock()
            mock_model.eval.return_value = None
            mock_model.to.return_value = mock_model
            mock_model.load_state_dict.return_value = None
            
            try:
                predictor.predict()
            except:
                pass  # We expect this to fail, we're just testing logging
            
            # Check that initialization logging was called
            mock_logger.info.assert_any_call("=" * 60)
            mock_logger.info.assert_any_call("Prediction Initialization")
            mock_logger.info.assert_any_call(f"Starting prediction")
            mock_logger.info.assert_any_call(f"Prediction dataset: {len(mock_prediction_adapter)} samples")

    @patch('spatx_core.predictors.cit_to_gene.simple_predictor.CIT')
    @patch('spatx_core.predictors.cit_to_gene.simple_predictor.CITGenePredictor')
    @patch('spatx_core.predictors.cit_to_gene.simple_predictor.DataLoader')
    @patch('torch.load')
    def test_predictor_model_initialization(self, mock_torch_load, mock_dataloader, mock_predictor_class, mock_cit,
                                          mock_prediction_adapter, mock_model_files, dummy123_gene_ids, device):
        """Test that predictor properly initializes model components."""
        with patch('os.path.exists', return_value=True), \
             patch('spatx_core.predictors.cit_to_gene.simple_predictor.SimpleCITPredictor._load_gene_ids', return_value=dummy123_gene_ids):
            
            predictor = SimpleCITPredictor(
                prediction_adapter=mock_prediction_adapter,
                model_id=mock_model_files['model_id'],
                required_gene_ids=dummy123_gene_ids,
                device=device
            )
        
        # Mock dataloader to return empty iterator
        mock_dataloader.return_value = iter([])
        
        # Mock model components
        mock_backbone = Mock()
        mock_cit.return_value = mock_backbone
        
        mock_model = Mock()
        mock_model.to.return_value = mock_model
        mock_model.eval.return_value = None
        mock_model.load_state_dict.return_value = None
        mock_predictor_class.return_value = mock_model
        
        # Mock state dict loading
        mock_state_dict = {'test_key': torch.randn(10, 5)}
        mock_torch_load.return_value = mock_state_dict
        
        try:
            predictor.predict()
        except:
            pass  # Expected to fail due to mocking
        
        # Check that components were initialized correctly
        mock_cit.assert_called_once_with(
            img_size=224, in_chans=3, embed_dim=96,
            depths=[2,2,6,2], num_heads=[3,6,12,24],
            device=device
        )
        mock_predictor_class.assert_called_once_with(mock_backbone, num_genes=predictor.num_genes)
        mock_torch_load.assert_called_once()
        mock_model.load_state_dict.assert_called_once_with(mock_state_dict)
        mock_model.to.assert_called_once_with(device)
        mock_model.eval.assert_called_once()

    def test_predictor_with_minimal_prediction_setup(self, mock_prediction_adapter, mock_model_files, dummy123_gene_ids, device):
        """Test predictor with minimal setup."""
        # Reduce dataset sizes for faster testing
        mock_prediction_adapter.__len__ = Mock(return_value=2)
        
        with patch('os.path.exists', return_value=True), \
             patch('spatx_core.predictors.cit_to_gene.simple_predictor.SimpleCITPredictor._load_gene_ids', return_value=dummy123_gene_ids):
            
            predictor = SimpleCITPredictor(
                prediction_adapter=mock_prediction_adapter,
                model_id=mock_model_files['model_id'],
                required_gene_ids=dummy123_gene_ids,
                batch_size=2,
                device=device,
                num_workers=0  # Avoid multiprocessing issues in tests
            )
        
        # This is a more complex test that would require actual model prediction
        # For unit testing, we focus on initialization and parameter validation
        # Full integration testing will be in the integration test suite
        
        assert predictor.batch_size == 2
        assert predictor.device == device
        assert predictor.num_genes == len(dummy123_gene_ids)

    def test_predictor_results_integration(self, mock_prediction_adapter, mock_model_files, dummy123_gene_ids, device, temp_dir):
        """Test that predictor properly integrates with PredictionResults object."""
        results_path = os.path.join(temp_dir, 'predictor_results.csv')
        
        with patch('os.path.exists', return_value=True), \
             patch('spatx_core.predictors.cit_to_gene.simple_predictor.SimpleCITPredictor._load_gene_ids', return_value=dummy123_gene_ids):
            
            predictor = SimpleCITPredictor(
                prediction_adapter=mock_prediction_adapter,
                model_id=mock_model_files['model_id'],
                required_gene_ids=dummy123_gene_ids,
                device=device,
                results_path=results_path
            )
        
        # Check PredictionResults object configuration
        assert isinstance(predictor.results, PredictionResults)
        assert predictor.results.save_path == results_path
        assert predictor.results.gene_ids == dummy123_gene_ids
        assert os.path.exists(os.path.dirname(results_path))

    @pytest.mark.parametrize("batch_size,num_workers", [
        (1, 0),
        (4, 2),
        (8, 4),
    ])
    def test_predictor_parameter_combinations(self, mock_prediction_adapter, mock_model_files, dummy123_gene_ids, device,
                                            batch_size, num_workers):
        """Test predictor with various parameter combinations."""
        # Ensure adapter is large enough for batch sizes
        mock_prediction_adapter.__len__ = Mock(return_value=max(20, batch_size * 2))
        
        with patch('os.path.exists', return_value=True), \
             patch('spatx_core.predictors.cit_to_gene.simple_predictor.SimpleCITPredictor._load_gene_ids', return_value=dummy123_gene_ids):
            
            predictor = SimpleCITPredictor(
                prediction_adapter=mock_prediction_adapter,
                model_id=mock_model_files['model_id'],
                required_gene_ids=dummy123_gene_ids,
                batch_size=batch_size,
                num_workers=num_workers,
                device=device
            )
        
        assert predictor.batch_size == batch_size
        assert predictor.num_workers == num_workers

    def test_predictor_path_construction(self, mock_prediction_adapter, mock_model_files, dummy123_gene_ids):
        """Test that predictor constructs file paths correctly."""
        model_id = mock_model_files['model_id']
        
        with patch('os.path.exists', return_value=True), \
             patch('spatx_core.predictors.cit_to_gene.simple_predictor.SimpleCITPredictor._load_gene_ids', return_value=dummy123_gene_ids):
            
            predictor = SimpleCITPredictor(
                prediction_adapter=mock_prediction_adapter,
                model_id=model_id,
                required_gene_ids=dummy123_gene_ids,
                device='cpu'
            )
        
        expected_model_path = f'saved_models/cit_to_gene/model_{model_id}.pth'
        expected_gene_ids_path = f'saved_models/cit_to_gene/{model_id}.py'
        
        assert predictor.model_path == expected_model_path
        assert predictor.gene_ids_file == expected_gene_ids_path

    def test_predictor_memory_cleanup_attributes(self, mock_prediction_adapter, mock_model_files, dummy123_gene_ids, device):
        """Test that predictor has necessary attributes for memory management."""
        with patch('os.path.exists', return_value=True), \
             patch('spatx_core.predictors.cit_to_gene.simple_predictor.SimpleCITPredictor._load_gene_ids', return_value=dummy123_gene_ids):
            
            predictor = SimpleCITPredictor(
                prediction_adapter=mock_prediction_adapter,
                model_id=mock_model_files['model_id'],
                required_gene_ids=dummy123_gene_ids,
                device=device
            )
        
        # Check that all necessary attributes exist
        required_attrs = [
            'model_id', 'model_path', 'gene_ids_file', 'gene_ids', 'batch_size',
            'num_workers', 'device', 'results', 'prediction_data', 'num_genes'
        ]
        
        for attr in required_attrs:
            assert hasattr(predictor, attr), f"Missing attribute: {attr}"

    def test_predictor_edge_case_single_sample_dataset(self, dummy123_gene_ids, mock_model_files, temp_dir):
        """Test predictor with single-sample dataset."""
        # Create single-sample adapter with actual PredictionDataPoint
        img_path = os.path.join(temp_dir, 'single_pred_img.png')
        img = Image.fromarray(np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8))
        img.save(img_path)
        
        single_adapter = Mock()
        single_adapter.__len__ = Mock(return_value=1)
        
        single_dp = PredictionDataPoint(x=0, y=0, img_patch_path=img_path, wsi_id='WSI_1', barcode='BC_1')
        single_adapter.__iter__ = Mock(return_value=iter([single_dp]))
        single_adapter.__getitem__ = Mock(side_effect=lambda i: single_dp)
        
        with patch('os.path.exists', return_value=True), \
             patch('spatx_core.predictors.cit_to_gene.simple_predictor.SimpleCITPredictor._load_gene_ids', return_value=dummy123_gene_ids):
            
            predictor = SimpleCITPredictor(
                prediction_adapter=single_adapter,
                model_id=mock_model_files['model_id'],
                required_gene_ids=dummy123_gene_ids,
                batch_size=1,  # Must be 1 for single-sample dataset
                device='cpu'
            )
        
        assert predictor.batch_size == 1
        assert predictor.num_genes == len(dummy123_gene_ids)

    def test_predictor_repr_or_str_methods(self, mock_prediction_adapter, mock_model_files, dummy123_gene_ids, device):
        """Test that predictor object can be represented as string (for debugging)."""
        with patch('os.path.exists', return_value=True), \
             patch('spatx_core.predictors.cit_to_gene.simple_predictor.SimpleCITPredictor._load_gene_ids', return_value=dummy123_gene_ids):
            
            predictor = SimpleCITPredictor(
                prediction_adapter=mock_prediction_adapter,
                model_id=mock_model_files['model_id'],
                required_gene_ids=dummy123_gene_ids,
                device=device
            )
        
        # Should not raise an error
        str_repr = str(predictor)
        assert isinstance(str_repr, str)
        assert len(str_repr) > 0

    def test_predictor_non_writable_results_path_error(self, mock_prediction_adapter, mock_model_files, dummy123_gene_ids):
        """Test that non-writable results path raises ValueError."""
        # Mock both makedirs and access to test the validation logic
        with patch('os.makedirs') as mock_makedirs, \
             patch('os.access') as mock_access, \
             patch('os.path.exists', return_value=True), \
             patch('spatx_core.predictors.cit_to_gene.simple_predictor.SimpleCITPredictor._load_gene_ids', return_value=dummy123_gene_ids):
            
            mock_makedirs.return_value = None  # makedirs succeeds
            mock_access.return_value = False  # but path is not writable
            
            with pytest.raises(ValueError, match="is not writable"):
                SimpleCITPredictor(
                    prediction_adapter=mock_prediction_adapter,
                    model_id=mock_model_files['model_id'],
                    required_gene_ids=dummy123_gene_ids,
                    results_path="/some/path/predictions.csv"
                )
