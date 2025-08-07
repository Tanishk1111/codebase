"""Tests for BreastDataAdapter."""
import pytest
import numpy as np
from spatx_core.data_adapters import BreastDataAdapter

def test_breast_adapter_initialization(create_test_image, create_test_expression_data):
    # Create test data
    image_path = create_test_image()
    csv_path = create_test_expression_data()
    
    # Initialize adapter
    adapter = BreastDataAdapter(
        image_dir=str(image_path).rsplit("/", 1)[0],
        breast_csv=csv_path,
        wsi_ids=["NCBI785"]
    )
    
    assert adapter is not None
    assert len(adapter) > 0

def test_breast_adapter_getitem(create_test_image, create_test_expression_data):
    # Create test data
    image_path = create_test_image()
    csv_path = create_test_expression_data(num_genes=50)
    
    # Initialize adapter
    adapter = BreastDataAdapter(
        image_dir=str(image_path).rsplit("/", 1)[0],
        breast_csv=csv_path,
        wsi_ids=["NCBI785"]
    )
    
    # Get first item
    image, expression, metadata = adapter[0]
    
    # Test image
    assert isinstance(image, np.ndarray)
    assert image.shape == (224, 224, 3)
    assert image.dtype == np.uint8
    
    # Test expression
    assert isinstance(expression, np.ndarray)
    assert len(expression) == 50  # num_genes
    assert expression.dtype == np.float32
    
    # Test metadata
    assert isinstance(metadata, dict)
    assert "wsi_id" in metadata
    assert metadata["wsi_id"] == "NCBI785"

def test_breast_adapter_filtering(create_test_image, create_test_expression_data):
    # Create test data with multiple WSIs
    image_path = create_test_image()
    csv_path = create_test_expression_data()
    
    # Test with specific WSI filter
    adapter = BreastDataAdapter(
        image_dir=str(image_path).rsplit("/", 1)[0],
        breast_csv=csv_path,
        wsi_ids=["NCBI785"]
    )
    
    # Check all items have correct WSI
    for i in range(len(adapter)):
        _, _, metadata = adapter[i]
        assert metadata["wsi_id"] == "NCBI785"

@pytest.mark.parametrize("num_genes", [10, 50, 100])
def test_breast_adapter_different_gene_counts(
    create_test_image, create_test_expression_data, num_genes
):
    # Create test data with different gene counts
    image_path = create_test_image()
    csv_path = create_test_expression_data(num_genes=num_genes)
    
    # Initialize adapter
    adapter = BreastDataAdapter(
        image_dir=str(image_path).rsplit("/", 1)[0],
        breast_csv=csv_path,
        wsi_ids=["NCBI785"]
    )
    
    # Test expression vector length
    _, expression, _ = adapter[0]
    assert len(expression) == num_genes
