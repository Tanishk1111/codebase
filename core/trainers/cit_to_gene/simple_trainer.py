import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from spatx_core.core.data import Data
from spatx_core.core.data_adaptors import BreastDataAdapter
from spatx_core.core.datasets.cit_to_gene import CITDataset
from spatx_core.core.models.cit_to_gene import CIT, CITGenePredictor, CombinedLoss

class SimpleCITTrainer:
    def __init__(self,  train_data_adapter : BreastDataAdapter, validation_data_adapter : BreastDataAdapter, num_genes : int = 50, batch_size : int = 16, num_workers : int = 1, device : str = 'cpu', num_epochs : int = 10):
        self.num_genes = num_genes
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.train_data = Data(adapter= train_data_adapter)
        self.validation_data = Data(adapter= validation_data_adapter)
        self.num_epochs = num_epochs
        if (device == 'cpu') or (device == 'cuda' and torch.cuda.is_available()):
            self.device = device
        else:
            raise ValueError('Please check is torch.cuda.is_available() is True, before trying to use "cuda" device')

    def train(self):
        # Initialize datasets and dataloaders
        train_dataset = CITDataset(self.train_data)
        train_dataloader = DataLoader(dataset=train_dataset, batch_size=self.batch_size, 
                                    shuffle=True, num_workers=self.num_workers)
        validation_dataset = CITDataset(self.validation_data)
        validation_dataloader = DataLoader(dataset=validation_dataset, batch_size=self.batch_size, 
                                         shuffle=False, num_workers=self.num_workers)
        
        # Initialize model and training components
        cit_backbone = CIT(img_size=224, in_chans=3,
                          embed_dim=96,
                          depths=[2,2,6,2],
                          num_heads=[3,6,12,24])
        model = CITGenePredictor(cit_backbone, num_genes=self.num_genes)
        model.to(self.device)
        
        optimizer = optim.Adam(model.parameters(), lr=1e-4)
        criterion = CombinedLoss(alpha=0.5, reg=1.0)
        best_val_loss = float('inf')
        best_model_state = None
        
        # Training loop
        for epoch in range(self.num_epochs):
            # Training phase
            model.train()
            train_loss = 0.0
            for batch_idx, (images, expressions, _) in enumerate(train_dataloader):
                # Move batch to device
                images = images.to(self.device)
                expressions = expressions.to(self.device)
                
                # Forward pass
                predictions = model(images)
                loss = criterion(predictions, expressions)
                
                # Backward pass and optimize
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            avg_train_loss = train_loss / len(train_dataloader)
            
            # Validation phase
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for images, expressions, _ in validation_dataloader:
                    images = images.to(self.device)
                    expressions = expressions.to(self.device)
                    
                    predictions = model(images)
                    loss = criterion(predictions, expressions)
                    val_loss += loss.item()
            
            avg_val_loss = val_loss / len(validation_dataloader)
            
            # Save best model
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_model_state = model.state_dict().copy()
        
        # Restore best model
        if best_model_state is not None:
            model.load_state_dict(best_model_state)
        
        return model

        



        