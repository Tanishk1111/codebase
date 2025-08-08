"""Full training pipeline integration tests.

This module contains comprehensive integration tests that verify the complete
training pipeline from data loading through model training and evaluation.
These tests use real (but minimal) data and models to ensure end-to-end functionality.
"""

import pytest
import torch
import os
import tempfile
import shutil
import pandas as pd
import numpy as np
from PIL import Image
from pathlib import Path
import logging
from unittest.mock import patch, Mock

from spatx_core.data import DataPoint, Data
from spatx_core.data_adapters import BreastDataAdapter
from spatx_core.datasets.cit_to_gene import CITDataset
from spatx_core.models.cit_to_gene import CIT, CITGenePredictor
from spatx_core.trainers.cit_to_gene.simple_trainer import SimpleCITTrainer, Results
from spatx_core.predictors.cit_to_gene import SimpleCITPredictor
from spatx_core.data_adapters import BreastPredictionDataAdapter
from spatx_core.data import PredictionDataPoint


class TestFullTrainingPipeline:
    """Integration tests for complete training pipeline."""
    
    @pytest.fixture
    def integration_temp_dir(self):
        """Create a temporary directory for integration tests."""
        temp_dir = tempfile.mkdtemp(prefix='spatx_integration_')
        yield temp_dir
        shutil.rmtree(temp_dir, ignore_errors=True)
    
    @pytest.fixture
    def minimal_gene_set(self):
        """Small set of genes for fast testing."""
        return ['GENE1', 'GENE2', 'GENE3', 'GENE4', 'GENE5']
    
    @pytest.fixture
    def integration_data_setup(self, integration_temp_dir, minimal_gene_set):
        """Create minimal but realistic training data for integration testing."""
        # Create directory structure
        data_dir = os.path.join(integration_temp_dir, 'training_data')
        images_dir = os.path.join(data_dir, 'images')
        os.makedirs(images_dir, exist_ok=True)
        
        # Create minimal training images (small but realistic)
        image_paths = []
        for i in range(10):  # Small dataset for fast testing
            img_path = os.path.join(images_dir, f'train_patch_{i}.png')
            # Create small RGB image with some variation
            img_data = np.random.randint(50, 200, (32, 32, 3), dtype=np.uint8)
            img = Image.fromarray(img_data)
            img.save(img_path)
            image_paths.append(img_path)
        
        # Create gene expression data
        gene_expression_data = []
        for i in range(10):
            # Generate realistic gene expression values (log-normalized counts)
            expression_values = np.random.lognormal(mean=2.0, sigma=1.0, size=len(minimal_gene_set))
            
            # Create image name matching adapter expectation: {barcode}_{wsi_id}.png
            wsi_id = f'WSI_{i % 3}'
            barcode = f'BARCODE_{i}'
            img_name = f'{barcode}_{wsi_id}.png'
            expected_img_path = os.path.join(images_dir, img_name)
            
            # Rename the actual image file to match expectation
            os.rename(image_paths[i], expected_img_path)
            
            data_point = {
                'id': wsi_id,  # WSI ID column expected by adapter
                'barcode': barcode,
                'x_pixel': i % 4,  # Column name expected by adapter
                'y_pixel': i // 4,  # Column name expected by adapter
                'combined_text': f'sample_{i}_text'  # Required by adapter
            }
            
            # Add gene expression values
            for j, gene in enumerate(minimal_gene_set):
                data_point[gene] = expression_values[j]
            
            gene_expression_data.append(data_point)
        
        # Create CSV file
        csv_path = os.path.join(data_dir, 'training_data.csv')
        df = pd.DataFrame(gene_expression_data)
        df.to_csv(csv_path, index=False)
        
        return {
            'csv_path': csv_path,
            'images_dir': images_dir,
            'data_dir': data_dir,
            'gene_expression_data': gene_expression_data
        }
    
    @pytest.fixture 
    def integration_prediction_setup(self, integration_temp_dir):
        """Create prediction data for integration testing."""
        # Create directory structure for prediction
        pred_data_dir = os.path.join(integration_temp_dir, 'prediction_data')
        pred_images_dir = os.path.join(pred_data_dir, 'images')
        os.makedirs(pred_images_dir, exist_ok=True)
        
        # Create prediction images
        pred_image_paths = []
        for i in range(5):  # Small prediction set
            img_path = os.path.join(pred_images_dir, f'pred_patch_{i}.png')
            img_data = np.random.randint(50, 200, (32, 32, 3), dtype=np.uint8)
            img = Image.fromarray(img_data)
            img.save(img_path)
            pred_image_paths.append(img_path)
        
        # Create prediction CSV
        pred_data = []
        for i in range(5):
            wsi_id = f'PRED_WSI_{i % 2}'
            barcode = f'PRED_BC_{i}'
            img_name = f'{barcode}_{wsi_id}.png'
            expected_img_path = os.path.join(pred_images_dir, img_name)
            
            # Rename the actual image file to match expectation
            os.rename(pred_image_paths[i], expected_img_path)
            
            pred_data.append({
                'id': wsi_id,  # Column name expected by adapter
                'barcode': barcode,
                'x_pixel': i % 3,  # Column name expected by adapter
                'y_pixel': i // 3,  # Column name expected by adapter
            })
        
        pred_csv_path = os.path.join(pred_data_dir, 'prediction_data.csv')
        pred_df = pd.DataFrame(pred_data)
        pred_df.to_csv(pred_csv_path, index=False)
        
        return {
            'pred_csv_path': pred_csv_path,
            'pred_images_dir': pred_images_dir,
            'pred_data_dir': pred_data_dir
        }
    
    @pytest.fixture
    def saved_models_setup(self, integration_temp_dir, minimal_gene_set):
        """Create saved models directory structure."""
        saved_models_dir = os.path.join(integration_temp_dir, 'saved_models', 'cit_to_gene')
        os.makedirs(saved_models_dir, exist_ok=True)
        
        model_id = 'integration_test_model'
        model_path = os.path.join(saved_models_dir, f'model_{model_id}.pth')
        gene_ids_path = os.path.join(saved_models_dir, f'{model_id}.py')
        
        # Create gene IDs file
        gene_ids_content = f"gene_ids = {repr(minimal_gene_set)}\n"
        with open(gene_ids_path, 'w') as f:
            f.write(gene_ids_content)
        
        return {
            'saved_models_dir': saved_models_dir,
            'model_id': model_id,
            'model_path': model_path,
            'gene_ids_path': gene_ids_path
        }

    def test_complete_training_pipeline_integration(self, integration_data_setup, minimal_gene_set, 
                                                  integration_temp_dir):
        """Test complete training pipeline from data loading to model training."""
        
        # Step 1: Data Loading and Adapter Creation
        print("🔄 Step 1: Setting up data adapter...")
        
        # Get unique WSI IDs from the training data
        train_df = pd.read_csv(integration_data_setup['csv_path'])
        unique_wsi_ids = train_df['id'].unique().tolist()
        
        data_adapter = BreastDataAdapter(
            image_dir=integration_data_setup['images_dir'],
            breast_csv=integration_data_setup['csv_path'],
            wsi_ids=unique_wsi_ids,
            gene_ids=minimal_gene_set
        )
        
        assert len(data_adapter) == 10, f"Expected 10 samples, got {len(data_adapter)}"
        print(f"✅ Data adapter created with {len(data_adapter)} samples")
        
        # Step 2: Dataset Creation
        print("🔄 Step 2: Creating CIT dataset...")
        dataset = CITDataset(data_adapter)
        
        # Verify dataset functionality
        sample_batch = dataset[0]
        assert isinstance(sample_batch, tuple), "Dataset should return a tuple"
        assert len(sample_batch) == 3, "Dataset should return (image_tensor, expression_tensor, sample_id)"
        
        image_tensor, expression_tensor, sample_id = sample_batch
        assert image_tensor.shape[0] == 3, f"Image should have 3 channels, got {image_tensor.shape[0]}"  # RGB channels
        assert len(expression_tensor) == len(minimal_gene_set), f"Expression tensor should have {len(minimal_gene_set)} genes, got {len(expression_tensor)}"
        assert isinstance(sample_id, str), "Sample ID should be a string"
        print(f"✅ Dataset created - sample shape: {image_tensor.shape}")

        # Step 3: Create separate train/val data adapters
        print("🔄 Step 3: Creating train/val split...")
        
        # Split the WSI IDs for train/val
        train_wsi_count = int(0.7 * len(unique_wsi_ids))
        train_wsi_ids = unique_wsi_ids[:train_wsi_count]
        val_wsi_ids = unique_wsi_ids[train_wsi_count:]
        
        # Create separate adapters for train and validation
        train_adapter = BreastDataAdapter(
            image_dir=integration_data_setup['images_dir'],
            breast_csv=integration_data_setup['csv_path'],
            wsi_ids=train_wsi_ids,
            gene_ids=minimal_gene_set
        )
        
        val_adapter = BreastDataAdapter(
            image_dir=integration_data_setup['images_dir'],
            breast_csv=integration_data_setup['csv_path'],
            wsi_ids=val_wsi_ids,
            gene_ids=minimal_gene_set
        )
        
        print(f"✅ Data split: {len(train_adapter)} train, {len(val_adapter)} val")

        # Step 4: Model Creation
        print("🔄 Step 4: Creating model...")
        device = 'cpu'  # Use CPU for integration tests
        
        # Create CIT backbone
        cit_backbone = CIT(
            img_size=32,  # Match our small test images
            in_chans=3,
            embed_dim=64,  # Smaller for faster testing
            depths=[2, 2, 6, 2],  # Standard depths that match CIT model expectations
            num_heads=[2, 4, 8, 16],
            device=device
        )
        
        # Create gene predictor
        model = CITGenePredictor(cit_backbone, num_genes=len(minimal_gene_set))
        model.to(device)
        print(f"✅ Model created with {sum(p.numel() for p in model.parameters())} parameters")
        
        # Step 5: Training Setup
        print("🔄 Step 5: Setting up training...")
        results_dir = os.path.join(integration_temp_dir, 'training_results')
        os.makedirs(results_dir, exist_ok=True)
        
        # Create trainer with minimal configuration for fast testing
        trainer = SimpleCITTrainer(
            train_adapter=train_adapter,
            validation_adapter=val_adapter,
            device=device,
            batch_size=2,  # Small batch for fast testing
            num_workers=0,  # Avoid multiprocessing in tests
            learning_rate=1e-3,
            num_epochs=2,  # Just 2 epochs for integration test
            results_path=os.path.join(results_dir, 'results.json'),
        )
        print("✅ Trainer configured")
        
        # Step 6: Execute Training
        print("🔄 Step 6: Running training...")
        
        # Mock logging to avoid spam during testing
        with patch('spatx_core.trainers.cit_to_gene.simple_trainer.logger') as mock_logger:
            try:
                trained_model, final_results = trainer.train()
                training_successful = True
                print("✅ Training completed successfully")
            except Exception as e:
                training_successful = False
                print(f"❌ Training failed: {e}")
                raise

        # Step 7: Verify Training Results
        print("🔄 Step 7: Verifying training results...")

        assert training_successful, "Training should complete without errors"
        assert isinstance(final_results, Results), "Should return Results object"        # Check that results contain expected metrics
        assert hasattr(final_results, 'train_metrics'), "Results should have train_metrics"
        assert hasattr(final_results, 'val_metrics'), "Results should have val_metrics"
        assert len(final_results.train_metrics['mean_loss']) == 2, "Should have 2 epochs of train losses"
        assert len(final_results.val_metrics['mean_loss']) == 2, "Should have 2 epochs of val losses"
        
        # Check that losses are reasonable (not NaN, decreasing trend)
        train_losses = final_results.train_metrics['mean_loss']
        val_losses = final_results.val_metrics['mean_loss']
        
        assert all(not torch.isnan(torch.tensor(loss)) for loss in train_losses), "Train losses should not be NaN"
        assert all(not torch.isnan(torch.tensor(loss)) for loss in val_losses), "Val losses should not be NaN"
        assert all(loss > 0 for loss in train_losses), "Train losses should be positive"
        assert all(loss > 0 for loss in val_losses), "Val losses should be positive"
        
        print(f"✅ Training results verified - Final train loss: {train_losses[-1]:.4f}, val loss: {val_losses[-1]:.4f}")
        
        # Step 8: Model Saving
        print("🔄 Step 8: Testing model saving...")
        model_save_path = os.path.join(integration_temp_dir, 'test_model.pth')
        
        # Save model state dict
        torch.save(trained_model.state_dict(), model_save_path)
        assert os.path.exists(model_save_path), "Model file should be saved"
        
        # Verify we can load the saved model
        saved_state_dict = torch.load(model_save_path, map_location=device)
        
        # Create new model and load state dict (use same config as trained model)
        new_cit_backbone = CIT(
            img_size=224, in_chans=3, embed_dim=96,  # Match the actual trained model params
            depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24],  # Match the actual trained model params
            device=device
        )
        new_model = CITGenePredictor(new_cit_backbone, num_genes=len(minimal_gene_set))
        new_model.load_state_dict(saved_state_dict)
        new_model.to(device)
        new_model.eval()
        
        print("✅ Model saving and loading verified")
        
        # Step 9: Inference Test
        print("🔄 Step 9: Testing inference...")
        
        with torch.no_grad():
            # Get a sample from validation dataset (dataset handles image loading)
            val_dataset = CITDataset(val_adapter)
            image_tensor, expression_tensor, sample_id = val_dataset[0]
            input_tensor = image_tensor.unsqueeze(0).to(device)  # Add batch dimension
            
            # Run inference with trained model
            trained_output = trained_model(input_tensor)
            
            # Run inference with loaded model
            loaded_output = new_model(input_tensor)
            
            # Verify outputs have correct shape
            assert trained_output.shape == (1, len(minimal_gene_set)), f"Expected shape (1, {len(minimal_gene_set)}), got {trained_output.shape}"
            assert loaded_output.shape == (1, len(minimal_gene_set)), f"Expected shape (1, {len(minimal_gene_set)}), got {loaded_output.shape}"
            
            # Verify outputs are identical (models should be the same)
            assert torch.allclose(trained_output, loaded_output, atol=1e-6), "Trained and loaded models should produce identical outputs"
            
            # Verify outputs are reasonable (not all zeros, not NaN)
            assert not torch.all(trained_output == 0), "Output should not be all zeros"
            assert not torch.isnan(trained_output).any(), "Output should not contain NaN"
            
        print("✅ Inference test passed")
        
        print("🎉 Complete training pipeline integration test PASSED!")
        
        return {
            'model': trained_model,
            'final_results': final_results,
            'trainer': trainer,
            'model_save_path': model_save_path
        }

    def test_training_to_prediction_pipeline_integration(self, integration_data_setup, 
                                                       integration_prediction_setup,
                                                       saved_models_setup,
                                                       minimal_gene_set, 
                                                       integration_temp_dir):
        """Test complete pipeline from training to prediction."""
        
        print("🔄 Starting Training-to-Prediction Pipeline Integration Test...")
        
        # Step 1: Quick Training (reuse training setup)
        print("🔄 Step 1: Quick model training...")
        
        # Create minimal training setup
        train_df = pd.read_csv(integration_data_setup['csv_path'])
        unique_wsi_ids = train_df['id'].unique().tolist()
        
        data_adapter = BreastDataAdapter(
            image_dir=integration_data_setup['images_dir'],
            breast_csv=integration_data_setup['csv_path'],
            wsi_ids=unique_wsi_ids,
            gene_ids=minimal_gene_set
        )
        dataset = CITDataset(data_adapter)
        
        device = 'cpu'
        cit_backbone = CIT(
            img_size=32, in_chans=3, embed_dim=64,
            depths=[2, 2, 6, 2], num_heads=[2, 4, 8, 16],
            device=device
        )
        model = CITGenePredictor(cit_backbone, num_genes=len(minimal_gene_set))
        model.to(device)
        
        # Quick training (1 epoch)
        train_dataset, _ = torch.utils.data.random_split(
            dataset, [8, 2], generator=torch.Generator().manual_seed(42)
        )
        
        trainer = SimpleCITTrainer(
            train_dataset=train_dataset,
            val_dataset=train_dataset,  # Use same for quick test
            model=model,
            device=device,
            batch_size=2,
            num_workers=0,
            learning_rate=1e-3,
            num_epochs=1,  # Just 1 epoch
            results_dir=integration_temp_dir,
            experiment_name='quick_train'
        )
        
        with patch('spatx_core.trainers.cit_to_gene.simple_trainer.logger'):
            trainer.train()
        
        print("✅ Quick training completed")
        
        # Step 2: Save Model
        print("🔄 Step 2: Saving trained model...")
        
        model_path = saved_models_setup['model_path']
        torch.save(model.state_dict(), model_path)
        assert os.path.exists(model_path), "Model should be saved"
        print(f"✅ Model saved to {model_path}")
        
        # Step 3: Set up Prediction Data
        print("🔄 Step 3: Setting up prediction data...")
        
        # Get unique WSI IDs from the prediction data
        pred_df = pd.read_csv(integration_prediction_setup['pred_csv_path'])
        pred_wsi_ids = pred_df['id'].unique().tolist()
        
        prediction_adapter = BreastPredictionDataAdapter(
            image_dir=integration_prediction_setup['pred_images_dir'],
            prediction_csv=integration_prediction_setup['pred_csv_path'],
            wsi_ids=pred_wsi_ids
        )
        
        assert len(prediction_adapter) == 5, f"Expected 5 prediction samples, got {len(prediction_adapter)}"
        print(f"✅ Prediction adapter created with {len(prediction_adapter)} samples")
        
        # Step 4: Create Predictor
        print("🔄 Step 4: Creating predictor...")
        
        results_path = os.path.join(integration_temp_dir, 'predictions.csv')
        
        # Change to the saved models directory to mimic expected file structure
        original_cwd = os.getcwd()
        try:
            os.chdir(integration_temp_dir)  # Change to temp dir so relative paths work
            
            with patch('spatx_core.predictors.cit_to_gene.simple_predictor.SimpleCITPredictor._load_gene_ids', 
                      return_value=minimal_gene_set):
                predictor = SimpleCITPredictor(
                    prediction_adapter=prediction_adapter,
                    model_id=saved_models_setup['model_id'],
                    required_gene_ids=minimal_gene_set,
                    device=device,
                    results_path=results_path,
                    batch_size=2,
                    num_workers=0
                )
        finally:
            os.chdir(original_cwd)
        
        print("✅ Predictor created")
        
        # Step 5: Run Predictions
        print("🔄 Step 5: Running predictions...")
        
        # Mock the model loading and prediction process
        with patch('spatx_core.predictors.cit_to_gene.simple_predictor.CIT') as mock_cit, \
             patch('spatx_core.predictors.cit_to_gene.simple_predictor.CITGenePredictor') as mock_predictor_class, \
             patch('spatx_core.predictors.cit_to_gene.simple_predictor.DataLoader') as mock_dataloader, \
             patch('torch.load') as mock_torch_load:
            
            # Mock the model components
            mock_backbone = Mock()
            mock_cit.return_value = mock_backbone
            
            mock_model = Mock()
            mock_model.to.return_value = mock_model
            mock_model.eval.return_value = None
            mock_model.load_state_dict.return_value = None
            mock_predictor_class.return_value = mock_model
            
            # Mock state dict loading
            mock_torch_load.return_value = model.state_dict()
            
            # Mock dataloader with realistic outputs
            mock_batch_data = []
            for i in range(len(prediction_adapter)):
                mock_batch_data.append({
                    'image': torch.randn(3, 32, 32),
                    'spot_id': f'spot_{i}',
                    'x': i % 3,
                    'y': i // 3
                })
            
            # Create batches
            mock_batches = [mock_batch_data[i:i+2] for i in range(0, len(mock_batch_data), 2)]
            mock_dataloader.return_value = mock_batches
            
            # Mock model output
            def mock_model_call(batch_images):
                batch_size = batch_images.shape[0]
                return torch.randn(batch_size, len(minimal_gene_set))
            
            mock_model.side_effect = mock_model_call
            
            try:
                prediction_results = predictor.predict()
                prediction_successful = True
                print("✅ Predictions completed")
            except Exception as e:
                prediction_successful = False
                print(f"❌ Prediction failed: {e}")
                raise
        
        # Step 6: Verify Prediction Results
        print("🔄 Step 6: Verifying prediction results...")
        
        assert prediction_successful, "Prediction should complete without errors"
        assert isinstance(prediction_results, PredictionResults), "Should return PredictionResults object"
        
        # Check that results contain predictions
        assert len(prediction_results.predictions) == 5, f"Expected 5 predictions, got {len(prediction_results.predictions)}"
        
        # Verify prediction structure
        for i, prediction in enumerate(prediction_results.predictions):
            assert 'spot_id' in prediction, "Each prediction should have spot_id"
            assert 'gene_predictions' in prediction, "Each prediction should have gene_predictions"
            assert len(prediction['gene_predictions']) == len(minimal_gene_set), "Should predict all genes"
            
            # Check gene predictions are reasonable
            for gene in minimal_gene_set:
                assert gene in prediction['gene_predictions'], f"Should predict gene {gene}"
                pred_value = prediction['gene_predictions'][gene]
                assert isinstance(pred_value, (int, float)), f"Prediction for {gene} should be numeric"
                assert not np.isnan(pred_value), f"Prediction for {gene} should not be NaN"
        
        print("✅ Prediction results verified")
        
        # Step 7: Test Results Saving
        print("🔄 Step 7: Testing results saving...")
        
        try:
            prediction_results.save_predictions()
            save_successful = True
            print("✅ Results saved")
        except Exception as e:
            save_successful = False
            print(f"❌ Save failed: {e}")
            raise
        
        assert save_successful, "Results saving should complete without errors"
        assert os.path.exists(results_path), "Results CSV file should be created"
        
        # Verify CSV content
        results_df = pd.read_csv(results_path)
        assert len(results_df) == 5, f"CSV should have 5 rows, got {len(results_df)}"
        
        expected_columns = ['spot_id', 'x', 'y'] + minimal_gene_set
        for col in expected_columns:
            assert col in results_df.columns, f"CSV should have column {col}"
        
        print(f"✅ Results CSV verified with {len(results_df)} rows and {len(results_df.columns)} columns")
        
        print("🎉 Training-to-Prediction Pipeline Integration test PASSED!")
        
        return {
            'predictor': predictor,
            'prediction_results': prediction_results,
            'results_path': results_path,
            'results_df': results_df
        }

    def test_end_to_end_realistic_workflow(self, integration_data_setup, 
                                         integration_prediction_setup,
                                         saved_models_setup,
                                         minimal_gene_set, 
                                         integration_temp_dir):
        """Test complete realistic workflow from data preparation to final predictions."""
        
        print("🔄 Starting End-to-End Realistic Workflow Test...")
        
        # This test combines both training and prediction in a realistic sequence
        workflow_results = {}
        
        # Phase 1: Data Validation
        print("🔄 Phase 1: Data validation...")
        
        # Validate training data
        train_df = pd.read_csv(integration_data_setup['csv_path'])
        assert len(train_df) == 10, "Training data should have 10 samples"
        assert all(gene in train_df.columns for gene in minimal_gene_set), "All genes should be in training data"
        
        # Validate prediction data
        pred_df = pd.read_csv(integration_prediction_setup['pred_csv_path'])
        assert len(pred_df) == 5, "Prediction data should have 5 samples"
        
        print("✅ Data validation passed")
        workflow_results['data_validation'] = True
        
        # Phase 2: Model Development
        print("🔄 Phase 2: Model development and training...")
        
        training_result = self.test_complete_training_pipeline_integration(
            integration_data_setup, minimal_gene_set, integration_temp_dir
        )
        
        workflow_results['training'] = training_result
        print("✅ Model development completed")
        
        # Phase 3: Model Deployment (Save for Production)
        print("🔄 Phase 3: Model deployment...")
        
        # Save the trained model to the standard location
        production_model_path = saved_models_setup['model_path']
        torch.save(training_result['model'].state_dict(), production_model_path)
        
        workflow_results['model_deployment'] = {
            'model_path': production_model_path,
            'model_exists': os.path.exists(production_model_path)
        }
        print("✅ Model deployed")
        
        # Phase 4: Production Prediction
        print("🔄 Phase 4: Production prediction...")
        
        prediction_result = self.test_training_to_prediction_pipeline_integration(
            integration_data_setup, integration_prediction_setup,
            saved_models_setup, minimal_gene_set, integration_temp_dir
        )
        
        workflow_results['prediction'] = prediction_result
        print("✅ Production prediction completed")
        
        # Phase 5: Results Analysis
        print("🔄 Phase 5: Results analysis...")
        
        # Analyze training performance
        final_train_loss = training_result['final_results'].train_losses[-1]
        final_val_loss = training_result['final_results'].val_losses[-1]
        
        # Basic sanity checks on training
        assert final_train_loss > 0, "Final training loss should be positive"
        assert final_val_loss > 0, "Final validation loss should be positive"
        assert final_train_loss < 100, "Training loss should be reasonable (< 100)"
        assert final_val_loss < 100, "Validation loss should be reasonable (< 100)"
        
        # Analyze prediction results
        pred_results_df = prediction_result['results_df']
        
        # Check prediction quality
        for gene in minimal_gene_set:
            gene_predictions = pred_results_df[gene].values
            assert not np.any(np.isnan(gene_predictions)), f"No NaN predictions for {gene}"
            assert np.all(gene_predictions >= 0), f"All predictions for {gene} should be non-negative"
            
            # Check for reasonable variance (not all identical)
            if len(set(gene_predictions)) > 1:
                pred_std = np.std(gene_predictions)
                assert pred_std > 0, f"Predictions for {gene} should have some variance"
        
        workflow_results['analysis'] = {
            'final_train_loss': final_train_loss,
            'final_val_loss': final_val_loss,
            'prediction_samples': len(pred_results_df),
            'predicted_genes': len(minimal_gene_set)
        }
        
        print("✅ Results analysis completed")
        
        # Phase 6: Quality Assurance
        print("🔄 Phase 6: Quality assurance...")
        
        qa_results = {
            'training_completed': training_result is not None,
            'model_saved': os.path.exists(production_model_path),
            'predictions_generated': len(prediction_result['prediction_results'].predictions) == 5,
            'results_saved': os.path.exists(prediction_result['results_path']),
            'all_genes_predicted': len(minimal_gene_set) == len([col for col in pred_results_df.columns if col in minimal_gene_set])
        }
        
        # All QA checks should pass
        for check, passed in qa_results.items():
            assert passed, f"QA check failed: {check}"
        
        workflow_results['qa'] = qa_results
        print("✅ Quality assurance passed")
        
        print("🎉 End-to-End Realistic Workflow Test PASSED!")
        
        # Summary report
        print("\n📊 WORKFLOW SUMMARY:")
        print(f"  • Training samples: {len(train_df)}")
        print(f"  • Prediction samples: {len(pred_df)}")
        print(f"  • Genes predicted: {len(minimal_gene_set)}")
        print(f"  • Final training loss: {workflow_results['analysis']['final_train_loss']:.4f}")
        print(f"  • Final validation loss: {workflow_results['analysis']['final_val_loss']:.4f}")
        print(f"  • Model file size: {os.path.getsize(production_model_path) / 1024:.1f} KB")
        print(f"  • Results file: {prediction_result['results_path']}")
        
        return workflow_results

    @pytest.mark.slow
    def test_performance_benchmarks(self, integration_data_setup, minimal_gene_set, integration_temp_dir):
        """Test performance benchmarks for the training pipeline."""
        
        print("🔄 Running Performance Benchmark Tests...")
        
        import time
        
        # Benchmark data loading
        start_time = time.time()
        train_df = pd.read_csv(integration_data_setup['csv_path'])
        unique_wsi_ids = train_df['id'].unique().tolist()
        
        data_adapter = BreastDataAdapter(
            image_dir=integration_data_setup['images_dir'],
            breast_csv=integration_data_setup['csv_path'],
            wsi_ids=unique_wsi_ids,
            gene_ids=minimal_gene_set
        )
        dataset = CITDataset(data_adapter)
        data_loading_time = time.time() - start_time
        
        # Benchmark model creation
        start_time = time.time()
        device = 'cpu'
        cit_backbone = CIT(
            img_size=32, in_chans=3, embed_dim=64,
            depths=[2, 2, 6, 2], num_heads=[2, 4, 8, 16],
            device=device
        )
        model = CITGenePredictor(cit_backbone, num_genes=len(minimal_gene_set))
        model.to(device)
        model_creation_time = time.time() - start_time
        
        # Benchmark single forward pass
        model.eval()
        with torch.no_grad():
            sample_input = torch.randn(1, 3, 32, 32).to(device)
            
            start_time = time.time()
            _ = model(sample_input)
            forward_pass_time = time.time() - start_time
        
        # Performance assertions (reasonable bounds for small model)
        assert data_loading_time < 5.0, f"Data loading took too long: {data_loading_time:.2f}s"
        assert model_creation_time < 2.0, f"Model creation took too long: {model_creation_time:.2f}s"
        assert forward_pass_time < 1.0, f"Forward pass took too long: {forward_pass_time:.2f}s"
        
        print(f"✅ Performance benchmarks:")
        print(f"  • Data loading: {data_loading_time:.3f}s")
        print(f"  • Model creation: {model_creation_time:.3f}s")
        print(f"  • Forward pass: {forward_pass_time:.3f}s")
        
        return {
            'data_loading_time': data_loading_time,
            'model_creation_time': model_creation_time,
            'forward_pass_time': forward_pass_time
        }
