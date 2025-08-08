"""Tests for PredictionResults class in SimpleCITPredictor module."""

import pytest
import torch
import os
import tempfile
import csv
import numpy as np
from pathlib import Path

from spatx_core.predictors.cit_to_gene.simple_predictor import PredictionResults


class TestPredictionResults:
    """Test suite for PredictionResults class that stores and saves prediction results."""
    
    def test_prediction_results_initialization_no_save_path(self):
        """Test PredictionResults initialization without save path."""
        gene_ids = ['GENE1', 'GENE2', 'GENE3']
        results = PredictionResults(gene_ids=gene_ids)
        
        assert results.gene_ids == gene_ids
        assert results.predictions == []
        assert results.save_path is None

    def test_prediction_results_initialization_with_save_path(self, temp_dir):
        """Test PredictionResults initialization with save path."""
        gene_ids = ['GENE1', 'GENE2', 'GENE3']
        save_path = os.path.join(temp_dir, 'predictions.csv')
        results = PredictionResults(gene_ids=gene_ids, save_path=save_path)
        
        assert results.gene_ids == gene_ids
        assert results.predictions == []
        assert results.save_path == save_path

    @pytest.fixture
    def sample_gene_ids(self):
        """Sample gene IDs for testing."""
        return ['GENE1', 'GENE2', 'GENE3', 'GENE4']

    @pytest.fixture
    def sample_predictions(self, device):
        """Sample prediction tensors for testing."""
        return torch.tensor([1.5, 2.3, 0.8, 3.1], device=device)

    @pytest.fixture
    def sample_info(self):
        """Sample info for testing."""
        return {
            'image_name': 'image_001.png',
            'x': 100,
            'y': 200
        }

    def test_add_prediction_single(self, sample_gene_ids, sample_predictions, sample_info):
        """Test adding a single prediction."""
        results = PredictionResults(gene_ids=sample_gene_ids)
        
        results.add_prediction(sample_info, sample_predictions)
        
        assert len(results.predictions) == 1
        prediction = results.predictions[0]
        
        # Check sample info
        assert prediction['image_name'] == 'image_001.png'
        assert prediction['x'] == 100
        assert prediction['y'] == 200
        
        # Check gene predictions
        expected_values = [1.5, 2.3, 0.8, 3.1]
        for gene_id, expected_val in zip(sample_gene_ids, expected_values):
            assert gene_id in prediction
            assert abs(prediction[gene_id] - expected_val) < 1e-6

    def test_add_prediction_multiple(self, sample_gene_ids, device):
        """Test adding multiple predictions."""
        results = PredictionResults(gene_ids=sample_gene_ids)
        
        # Add first prediction
        sample_info_1 = {'image_name': 'image_001.png', 'x': 100, 'y': 200}
        predictions_1 = torch.tensor([1.0, 2.0, 3.0, 4.0], device=device)
        results.add_prediction(sample_info_1, predictions_1)
        
        # Add second prediction
        sample_info_2 = {'image_name': 'image_002.png', 'x': 150, 'y': 250}
        predictions_2 = torch.tensor([1.5, 2.5, 3.5, 4.5], device=device)
        results.add_prediction(sample_info_2, predictions_2)
        
        assert len(results.predictions) == 2
        
        # Check first prediction
        pred1 = results.predictions[0]
        assert pred1['image_name'] == 'image_001.png'
        assert pred1['GENE1'] == 1.0
        assert pred1['GENE4'] == 4.0
        
        # Check second prediction
        pred2 = results.predictions[1]
        assert pred2['image_name'] == 'image_002.png'
        assert pred2['GENE1'] == 1.5
        assert pred2['GENE4'] == 4.5

    def test_add_prediction_tensor_conversion(self, sample_gene_ids):
        """Test that GPU tensors are properly converted to CPU numpy arrays."""
        results = PredictionResults(gene_ids=sample_gene_ids)
        
        # Create tensor on GPU if available, otherwise CPU
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        predictions = torch.tensor([1.1, 2.2, 3.3, 4.4], device=device)
        
        sample_info = {'image_name': 'test.png', 'x': 0, 'y': 0}
        results.add_prediction(sample_info, predictions)
        
        # Values should be converted to float
        prediction = results.predictions[0]
        for gene_id in sample_gene_ids:
            assert isinstance(prediction[gene_id], float)

    def test_save_predictions_no_save_path(self, sample_gene_ids, sample_predictions, sample_info):
        """Test that save_predictions does nothing when no save path is provided."""
        results = PredictionResults(gene_ids=sample_gene_ids)
        results.add_prediction(sample_info, sample_predictions)
        
        # Should not raise an error and should return immediately
        results.save_predictions()

    def test_save_predictions_empty_predictions(self, sample_gene_ids, temp_dir):
        """Test that save_predictions does nothing when no predictions exist."""
        save_path = os.path.join(temp_dir, 'empty_predictions.csv')
        results = PredictionResults(gene_ids=sample_gene_ids, save_path=save_path)
        
        # Should not create file when no predictions
        results.save_predictions()
        assert not os.path.exists(save_path)

    def test_save_predictions_creates_directory(self, sample_gene_ids, sample_predictions, sample_info, temp_dir):
        """Test that save_predictions creates parent directories."""
        nested_path = os.path.join(temp_dir, 'nested', 'deep', 'predictions.csv')
        results = PredictionResults(gene_ids=sample_gene_ids, save_path=nested_path)
        results.add_prediction(sample_info, sample_predictions)
        
        results.save_predictions()
        
        assert os.path.exists(nested_path)
        assert os.path.exists(os.path.dirname(nested_path))

    def test_save_predictions_csv_format(self, sample_gene_ids, device, temp_dir):
        """Test that CSV file is saved with correct format and data."""
        save_path = os.path.join(temp_dir, 'test_predictions.csv')
        results = PredictionResults(gene_ids=sample_gene_ids, save_path=save_path)
        
        # Add multiple predictions
        for i in range(3):
            sample_info = {
                'image_name': f'image_{i:03d}.png',
                'x': i * 10,
                'y': i * 20
            }
            predictions = torch.tensor([float(i), float(i+1), float(i+2), float(i+3)], device=device)
            results.add_prediction(sample_info, predictions)
        
        results.save_predictions()
        
        # Read and verify CSV content
        with open(save_path, 'r') as csvfile:
            reader = csv.DictReader(csvfile)
            
            # Check header
            expected_columns = ['image_name', 'x', 'y'] + sample_gene_ids
            assert reader.fieldnames == expected_columns
            
            # Check data rows
            rows = list(reader)
            assert len(rows) == 3
            
            for i, row in enumerate(rows):
                assert row['image_name'] == f'image_{i:03d}.png'
                assert int(row['x']) == i * 10
                assert int(row['y']) == i * 20
                assert float(row['GENE1']) == float(i)
                assert float(row['GENE4']) == float(i + 3)

    def test_save_predictions_overwrites_existing_file(self, sample_gene_ids, sample_predictions, sample_info, temp_dir):
        """Test that save_predictions overwrites existing CSV file."""
        save_path = os.path.join(temp_dir, 'overwrite_test.csv')
        
        # Create initial file with some content
        with open(save_path, 'w') as f:
            f.write("initial,content\n1,2\n")
        
        results = PredictionResults(gene_ids=sample_gene_ids, save_path=save_path)
        results.add_prediction(sample_info, sample_predictions)
        results.save_predictions()
        
        # File should be completely overwritten
        with open(save_path, 'r') as csvfile:
            reader = csv.DictReader(csvfile)
            assert 'initial' not in reader.fieldnames
            assert 'image_name' in reader.fieldnames

    def test_prediction_data_types(self, sample_gene_ids, device):
        """Test that prediction values are stored with correct data types."""
        results = PredictionResults(gene_ids=sample_gene_ids)
        
        # Test with different tensor dtypes
        predictions_float32 = torch.tensor([1.1, 2.2, 3.3, 4.4], dtype=torch.float32, device=device)
        predictions_float64 = torch.tensor([5.5, 6.6, 7.7, 8.8], dtype=torch.float64, device=device)
        
        sample_info_1 = {'image_name': 'test1.png', 'x': 1, 'y': 2}
        sample_info_2 = {'image_name': 'test2.png', 'x': 3, 'y': 4}
        
        results.add_prediction(sample_info_1, predictions_float32)
        results.add_prediction(sample_info_2, predictions_float64)
        
        # All gene predictions should be Python floats
        for prediction in results.predictions:
            for gene_id in sample_gene_ids:
                assert isinstance(prediction[gene_id], float)
            assert isinstance(prediction['x'], int)
            assert isinstance(prediction['y'], int)
            assert isinstance(prediction['image_name'], str)

    def test_prediction_coordinate_types(self, sample_gene_ids, sample_predictions):
        """Test that coordinate values are properly converted to Python int."""
        results = PredictionResults(gene_ids=sample_gene_ids)
        
        # Test with tensor coordinates
        sample_info = {
            'image_name': 'test.png',
            'x': torch.tensor(100).item(),  # This mimics dataloader behavior
            'y': torch.tensor(200).item()
        }
        
        results.add_prediction(sample_info, sample_predictions)
        
        prediction = results.predictions[0]
        assert isinstance(prediction['x'], int)
        assert isinstance(prediction['y'], int)
        assert prediction['x'] == 100
        assert prediction['y'] == 200

    def test_large_number_of_predictions(self, sample_gene_ids, device):
        """Test handling of large number of predictions."""
        results = PredictionResults(gene_ids=sample_gene_ids)
        
        num_predictions = 1000
        for i in range(num_predictions):
            sample_info = {
                'image_name': f'batch_{i // 32}_image_{i % 32}.png',
                'x': i % 100,
                'y': i // 100
            }
            predictions = torch.randn(len(sample_gene_ids), device=device)
            results.add_prediction(sample_info, predictions)
        
        assert len(results.predictions) == num_predictions
        
        # Check that all predictions have correct structure
        for i, prediction in enumerate(results.predictions):
            assert 'image_name' in prediction
            assert 'x' in prediction
            assert 'y' in prediction
            for gene_id in sample_gene_ids:
                assert gene_id in prediction
                assert isinstance(prediction[gene_id], float)

    def test_prediction_with_different_gene_counts(self, device):
        """Test PredictionResults with different numbers of genes."""
        test_cases = [
            ['SINGLE_GENE'],
            ['GENE_A', 'GENE_B'],
            ['G1', 'G2', 'G3', 'G4', 'G5', 'G6', 'G7', 'G8', 'G9', 'G10']  # 10 genes
        ]
        
        for gene_ids in test_cases:
            results = PredictionResults(gene_ids=gene_ids)
            
            sample_info = {'image_name': 'test.png', 'x': 0, 'y': 0}
            predictions = torch.randn(len(gene_ids), device=device)
            
            results.add_prediction(sample_info, predictions)
            
            prediction = results.predictions[0]
            assert len([k for k in prediction.keys() if k in gene_ids]) == len(gene_ids)

    def test_prediction_results_memory_efficiency(self, device):
        """Test that PredictionResults doesn't hold references to GPU tensors."""
        gene_ids = ['GENE1', 'GENE2']
        results = PredictionResults(gene_ids=gene_ids)
        
        # Create tensor on GPU if available
        original_device = 'cuda' if torch.cuda.is_available() else 'cpu'
        predictions = torch.tensor([1.0, 2.0], device=original_device)
        
        sample_info = {'image_name': 'test.png', 'x': 0, 'y': 0}
        results.add_prediction(sample_info, predictions)
        
        # Modify original tensor - should not affect stored predictions
        predictions.fill_(999.0)
        
        prediction = results.predictions[0]
        assert prediction['GENE1'] == 1.0
        assert prediction['GENE2'] == 2.0
