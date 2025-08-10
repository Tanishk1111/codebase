import logging

import torch

from spatx_core.trainers import SimpleCITTrainer
from spatx_core.predictors import SimpleCITPredictor
from spatx_core.data_adapters import BreastTrainingDataAdapter, BreastPredictionDataAdapter

logging.basicConfig(level=logging.INFO)

def main1():
    train_adp = BreastTrainingDataAdapter(
        image_dir= "usage/20x",
        breast_csv= "usage/breast.csv",
        wsi_ids= ["NCBI783"],
        gene_ids= ["ABCC11"],
    )
    validation_adp = BreastTrainingDataAdapter(
        image_dir= "usage/20x",
        breast_csv= "usage/breast.csv",
        wsi_ids= ["NCBI783"],
        gene_ids= ["ABCC11"],
    )
    trainer = SimpleCITTrainer(
        train_adapter= train_adp,
        validation_adapter= validation_adp,
        num_epochs= 1,
        learning_rate= 1e-4,
        device= "cuda",
        results_dir= "/DATA1/purushottam/BTP/spatX/spatx_core/results",
        batch_size= 8,
        num_workers=4,
        logging_interval=10,
    )
    model, results = trainer.train()
    torch.save(model.state_dict(), "model.pth")

def main2():
    pred_adp = BreastPredictionDataAdapter(
        image_dir= "usage/20x",
        prediction_csv= "usage/breast.csv",
        wsi_ids= ["NCBI783"],
    )

    predictor = SimpleCITPredictor(
        prediction_adapter= pred_adp,
        model_path= "model.pth",
        required_gene_ids= ["ABCC11"],
        model_genes_path= "usage/gene_ids.py",
        device= "cuda",
        results_dir= "/DATA1/purushottam/BTP/spatX/spatx_core/results",
        batch_size= 8,
        num_workers= 4,
    )
    predictor.predict()
if __name__ == "__main__":
    main2()  
