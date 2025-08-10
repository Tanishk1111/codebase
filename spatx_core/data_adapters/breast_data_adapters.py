"""
Module providing data adapters for breast cancer spatial transcriptomics data stored in CSV format.

This module implements adapters for both training data (with gene expression values) and
prediction data (without gene expression values) from breast cancer tissue samples.
"""

import os

import pandas as pd

from .base_data_adapter import BaseTrainingDataAdapter, BasePredictionDataAdapter
from ..data.data_point import TrainingDataPoint, PredictionDataPoint
from ..constants.error_msg import ErrorMessage

class BreastTrainingDataAdapter(BaseTrainingDataAdapter):
    """
    Data adapter for breast cancer spatial transcriptomics training data.
    
    This adapter loads data from a CSV file containing spatial coordinates,
    barcode identifiers, whole slide image IDs, and gene expression values.
    
    Attributes:
        name (str): Identifier for this adapter type.
        image_dir (str): Directory containing image patches.
        breast_csv (str): Path to the CSV file containing the data.
        df (pd.DataFrame): DataFrame containing the loaded data.
        wsi_ids (List[str]): List of whole slide image IDs to include.
        gene_ids (List[str]): List of gene IDs to include.
        gene_cols (List[str]): List of columns in the DataFrame corresponding to genes.
    """
    
    name = 'Breast Training Data Adapter'

    def __init__(self, image_dir: str, breast_csv: str, wsi_ids: list[str], gene_ids: list[str]) -> None:
        """
        Initialize the breast training data adapter.
        
        Args:
            image_dir: Directory containing image patches.
            breast_csv: Path to the CSV file containing gene expression data.
            wsi_ids: List of whole slide image IDs to include.
            gene_ids: List of gene IDs to include.
            
        Raises:
            ValueError: If the image directory doesn't exist, required WSI IDs are missing,
                        or duplicate gene IDs are provided.
            FileNotFoundError: If the CSV file doesn't exist or required columns are missing.
        """
        if not os.path.exists(image_dir):
            raise ValueError(ErrorMessage._directory_not_exists(image_dir))
        if not os.path.exists(breast_csv):
            raise FileNotFoundError(ErrorMessage._file_not_exists(breast_csv))
        self.image_dir = image_dir
        self.breast_csv = breast_csv
        self.df: pd.DataFrame = pd.read_csv(self.breast_csv) #type: ignore
        self.wsi_ids = wsi_ids
        missing_wsi_ids = [wsi for wsi in self.wsi_ids if wsi not in self.df['id'].unique()]
        if missing_wsi_ids:
            raise ValueError(ErrorMessage._missing_wsi_ids_in_csv(missing_wsi_ids))
        metadata_cols = ['barcode', 'id', 'x_pixel', 'y_pixel', 'combined_text']
        self.gene_ids = sorted(gene_ids)
        if len(gene_ids) != len(set(gene_ids)):
            duplicates = [gene for gene in gene_ids if gene_ids.count(gene) > 1]
            raise ValueError(ErrorMessage._duplicate_gene_ids(duplicates))
        self.df = self.df[self.df['id'].isin(self.wsi_ids)] #type: ignore
        missing = [col for col in gene_ids if col not in self.df.columns]
        if missing:
            raise ValueError(ErrorMessage._missing_columns_in_dataframe(missing))
        self.df = self.df[metadata_cols+self.gene_ids]
        self.gene_cols = [col for col in self.df.columns if col not in metadata_cols]
        

    def __getitem__(self, idx: int) -> TrainingDataPoint:
        """
        Get a training data point by index.
        
        Args:
            idx: Index of the data point to retrieve.
            
        Returns:
            A TrainingDataPoint instance containing the requested data.
            
        Raises:
            FileNotFoundError: If the image patch file doesn't exist.
        """
        row = self.df.iloc[idx]
        barcode = row['barcode']
        wsi_id = row['id']
        img_patch_name = f"{barcode}_{wsi_id}.png"
        img_patch_path = os.path.join(self.image_dir, img_patch_name)
        if not os.path.exists(img_patch_path):
            raise FileNotFoundError(ErrorMessage._image_patch_not_found(img_patch_path))
        
        # Create gene expression dictionary
        gene_expression = {gene: float(row[gene]) for gene in self.gene_cols}

        return TrainingDataPoint(
            x=row['x_pixel'],
            y=row['y_pixel'],
            img_patch_path=img_patch_path,
            gene_expression=gene_expression,
            wsi_id=wsi_id,
            barcode=barcode,
        )

    def __len__(self) -> int:
        """
        Get the number of data points available.
        
        Returns:
            Number of rows in the filtered DataFrame.
        """
        return len(self.df)

class BreastPredictionDataAdapter(BasePredictionDataAdapter):
    """
    Data adapter for breast cancer spatial transcriptomics prediction data.
    
    This adapter loads data from a CSV file containing spatial coordinates,
    barcode identifiers, and whole slide image IDs, without gene expression values.
    
    Attributes:
        name (str): Identifier for this adapter type.
        image_dir (str): Directory containing image patches.
        prediction_csv (str): Path to the CSV file containing the data.
        df (pd.DataFrame): DataFrame containing the loaded data.
        wsi_ids (List[str]): List of whole slide image IDs to include.
    """
    
    name = 'Breast Prediction Data Adapter'
    
    def __init__(self, image_dir: str, prediction_csv: str, wsi_ids: list[str]) -> None:
        """
        Initialize the breast prediction data adapter.
        
        Args:
            image_dir: Directory containing image patches.
            prediction_csv: Path to the CSV file containing prediction metadata.
            wsi_ids: List of whole slide image IDs to include.
            
        Raises:
            ValueError: If the image directory doesn't exist or required WSI IDs are missing.
            FileNotFoundError: If the CSV file doesn't exist.
            ValueError: If required columns are missing in the DataFrame.
        """
        if not os.path.exists(image_dir):
            raise ValueError(ErrorMessage._directory_not_exists(image_dir))
        if not os.path.exists(prediction_csv):
            raise FileNotFoundError(ErrorMessage._file_not_exists(prediction_csv))
        self.image_dir = image_dir
        self.prediction_csv = prediction_csv
        self.df: pd.DataFrame = pd.read_csv(self.prediction_csv) #type: ignore
        self.wsi_ids = wsi_ids
        
        # Check required columns
        required_cols = ['barcode', 'id', 'x_pixel', 'y_pixel']
        missing = [col for col in required_cols if col not in self.df.columns]
        if missing:
            raise ValueError(ErrorMessage._missing_columns_in_dataframe(missing))
        
        missing_wsi_ids = [wsi for wsi in self.wsi_ids if wsi not in self.df['id'].unique()]
        if missing_wsi_ids:
            raise ValueError(ErrorMessage._missing_wsi_ids_in_csv(missing_wsi_ids))
        
        # Filter dataframe to only include specified WSI IDs
        self.df = self.df[self.df['id'].isin(self.wsi_ids)] #type: ignore

    def __getitem__(self, idx: int) -> PredictionDataPoint:
        """
        Get a prediction data point by index.
        
        Args:
            idx: Index of the prediction data point to retrieve.
            
        Returns:
            A PredictionDataPoint instance containing the requested data.
            
        Raises:
            FileNotFoundError: If the image patch file doesn't exist.
        """
        row = self.df.iloc[idx]
        barcode = row['barcode']
        wsi_id = row['id']
        img_patch_name = f"{barcode}_{wsi_id}.png"
        img_patch_path = os.path.join(self.image_dir, img_patch_name)
        if not os.path.exists(img_patch_path):
            raise FileNotFoundError(ErrorMessage._image_patch_not_found(img_patch_path))
        
        return PredictionDataPoint(
            x=row['x_pixel'],
            y=row['y_pixel'],
            img_patch_path=img_patch_path,
            wsi_id=wsi_id,
            barcode=barcode,
        )

    def __len__(self) -> int:
        """
        Get the number of prediction data points available.
        
        Returns:
            Number of rows in the filtered DataFrame.
        """
        return len(self.df)