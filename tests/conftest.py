"""Common test fixtures and utilities."""
import os
import pytest
import torch
import numpy as np
from PIL import Image
import pandas as pd

@pytest.fixture(scope="session")
def test_data_dir():
    """Return path to test data directory."""
    return os.path.join(os.path.dirname(__file__), "test_data")

@pytest.fixture(scope="session")
def create_test_image(test_data_dir):
    """Create a test image and save it."""
    os.makedirs(os.path.join(test_data_dir, "images"), exist_ok=True)
    
    def _create_image(name="test.png", size=(224, 224)):
        # Create random image
        img = np.random.randint(0, 255, (*size, 3), dtype=np.uint8)
        img = Image.fromarray(img)
        
        # Save image
        path = os.path.join(test_data_dir, "images", name)
        img.save(path)
        return path
    
    return _create_image

@pytest.fixture(scope="session")
def create_test_expression_data(test_data_dir):
    """Create test expression data CSV."""
    os.makedirs(os.path.join(test_data_dir, "expression"), exist_ok=True)
    
    def _create_csv(num_samples=10, num_genes=50):
        # Create random expression data
        data = {
            'image_id': [f"test_{i}" for i in range(num_samples)],
            'wsi_id': ['NCBI785'] * num_samples,
            **{f"gene_{i}": np.random.randn(num_samples) for i in range(num_genes)}
        }
        df = pd.DataFrame(data)
        
        # Save CSV
        path = os.path.join(test_data_dir, "expression", "test_expression.csv")
        df.to_csv(path, index=False)
        return path
    
    return _create_csv

@pytest.fixture
def device():
    """Return compute device."""
    return 'cuda' if torch.cuda.is_available() else 'cpu'

# Add more fixtures as needed
