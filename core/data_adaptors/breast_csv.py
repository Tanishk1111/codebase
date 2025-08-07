import os

import pandas as pd
import torch

from spatx_core.core.data_adaptors import BaseDataAdapter
from spatx_core.core.data import DataPoint

class BreastDataAdapter(BaseDataAdapter):
    name = 'Breast Data Adapter'
    
    def __init__(self, image_dir : str, breast_csv : str, wsi_ids : list[str]):
        self.image_dir = image_dir
        self.breast_csv = breast_csv
        df = pd.read_csv(self.breast_csv)
        # Get all columns that are gene names (excluding metadata columns)
        metadata_cols = ['barcode', 'id', 'x_pixel', 'y_pixel', 'combined_text']
        self.gene_cols = [col for col in self.df.columns if col not in metadata_cols]
        self.wsi_ids = wsi_ids
        self.df = df[df['id'] in self.wsi_ids]

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        barcode  = row['barcode']
        wsi_id   = row['id']
        img_patch_name = f"{barcode}_{wsi_id}.png"
        img_patch_path = os.path.join(self.image_dir, img_patch_name)
        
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