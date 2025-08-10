import logging

import torch

from spatx_core.trainers import SimpleCITTrainer
from spatx_core.predictors import SimpleCITPredictor
from spatx_core.data_adapters import (
    BreastTrainingDataAdapter, BreastPredictionDataAdapter,
)
from spatx_core.augmentation.d8_augs import Rotate180

aug_seq_list = [
    [Rotate180, Rotate180],
    [Rotate180]
]

logging.basicConfig(level=logging.INFO)

# wsi_to_crops = {
#         "NCBI783": [
#             (10000, 10000, 18000, 18000)
#         ]
#     }

train_adp = BreastTrainingDataAdapter(
        image_dir= "usage/20x",
        breast_csv= "usage/breast.csv",
        wsi_ids= ["NCBI783"],
        gene_ids= ["ABCC11"],
        # wsi_to_crops=wsi_to_crops,
        # crop_method= "train"
        aug_seq_list= aug_seq_list,
    )

validation_adp = BreastTrainingDataAdapter(
        image_dir= "usage/20x",
        breast_csv= "usage/breast.csv",
        wsi_ids= ["NCBI783"],
        gene_ids= ["ABCC11"],
        # wsi_to_crops= wsi_to_crops,
        # crop_method= "evaluate"
        aug_seq_list= aug_seq_list,
    )

pred_adp = BreastPredictionDataAdapter(
        image_dir= "usage/20x",
        prediction_csv= "usage/breast.csv",
        wsi_ids= ["NCBI783"],
    )

def main1():
    trainer = SimpleCITTrainer(
        train_adapter= train_adp,
        validation_adapter= validation_adp,
        num_epochs= 10,
        learning_rate= 1e-4,
        device= "cuda",
        results_dir= "/DATA1/purushottam/BTP/spatX/spatx_core/results",
        batch_size= 16,
        num_workers=4,
        logging_interval=10,
    )
    model, results = trainer.train()
    torch.save(model.state_dict(), "model.pth")

def main2():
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
   
def main3():
    print("Training Data Length:", len(train_adp))
    print("Validation Data Length:", len(validation_adp))
    # print("Total Data Length:", len(train_adp) + len(validation_adp))
    # print("Prediction Data Length:", len(pred_adp))

if __name__ == "__main__":    
    main3()
    # main1()
