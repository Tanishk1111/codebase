import os

import pandas as pd
import torch

from .base_data_adapter import BaseDataAdapter
from ..data import DataPoint

class BreastDataAdapter(BaseDataAdapter):
    name = 'Breast Data Adapter'
    
    def __init__(self, image_dir : str, breast_csv : str, wsi_ids : list[str], gene_ids : list[str]):
        self.image_dir = image_dir
        self.breast_csv = breast_csv
        self.df = pd.read_csv(self.breast_csv)
        # Get all columns that are gene names (excluding metadata columns)
        metadata_cols = ['barcode', 'id', 'x_pixel', 'y_pixel', 'combined_text']
        self.wsi_ids = wsi_ids
        self.gene_ids = sorted(gene_ids)
        if len(gene_ids) != len(set(gene_ids)):
            duplicates = [gene for gene in gene_ids if gene_ids.count(gene) > 1]
            raise ValueError(f"Duplicate gene IDs found: {duplicates}")
        self.df = self.df[self.df['id'].isin(self.wsi_ids)]
        missing = [col for col in gene_ids if col not in self.df.columns]
        if missing:
            raise ValueError(f"The following columns are missing in DataFrame: {missing}")
        self.df = self.df[metadata_cols+self.gene_ids]
        self.gene_cols = [col for col in self.df.columns if col not in metadata_cols]
        

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        barcode  = row['barcode']
        wsi_id   = row['id']
        img_patch_name = f"{barcode}_{wsi_id}.png"
        img_patch_path = os.path.join(self.image_dir, img_patch_name)
        if not os.path.exists(img_patch_path):
            raise FileNotFoundError(f"Image patch not found: {img_patch_path}")

        
        # Create gene expression dictionary
        gene_expression = {gene: float(row[gene]) for gene in self.gene_cols}
        
        return DataPoint(
            x = row['x_pixel'],
            y = row['y_pixel'],
            img_patch_path= img_patch_path,
            gene_expression= gene_expression,
            wsi_id= wsi_id
            )

    def __len__(self):
        return len(self.df)