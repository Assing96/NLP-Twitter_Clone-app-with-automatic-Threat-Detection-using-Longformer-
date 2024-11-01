import torch 
import torch.nn as nn 
from torch.utils.data import Dataset, DataLoader
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from ml_pipeline.utils.dataset import TrainingBatch
import logging
import json 
from pathlib import Path

def logger_setup():
    logging.basicConfig(
        filename="training.log",
        encoding="utf-8",
        filemode="w", 
        format="{asctime} - {levelname} - {message}",
        style="{",
        datefmt="%Y-%m-%d %H:%M",
        level=logging.INFO
    )

class Trainer:
    
    def __init__(self, model: nn.Module, optimizer: Optimizer, lr_scheduler: LRScheduler, 
                 batch_size: int,  train_data: Dataset, test_data: Dataset = None, device: str = 'cpu'):
        self.model = model.to(device)
        self.train_data = train_data 
        self.test_data = test_data
        self.optimizer = optimizer
        self.device = device 
        self.lr_scheduler = lr_scheduler
        self.scaler = torch.amp.GradScaler()
        self.train_dataloader = DataLoader(
            dataset=self.train_data, 
            batch_size=batch_size,
            collate_fn=TrainingBatch,
            shuffle=True,
        )
        
        if test_data:
            self.test_dataloader = DataLoader(
                dataset=self.train_data, 
                batch_size=batch_size,
                collate_fn=TrainingBatch,
                shuffle=True,
            )
        else:
            self.test_dataloader = None
    
    def train(self, epochs: int, checkpoint_path: str): 
        logger_setup()
        logging.warning("Training has started, starting the logging process ...")
        best_val_loss = float('inf')
        for epoch in range(epochs):
            lr = self.lr_scheduler.get_last_lr()[0]
            print(f"Epoch: {epoch + 1}, " + f'lr_rate: {lr} ' + '-'*30)
            logging.info(f"Epoch: {epoch + 1}, " + f'lr_rate: {lr} ' + '-'*30)
            
            train_loss = self.__run_one_epoch(self.train_dataloader, is_training=True)
            
            training_metadata = {
                    'epoch': epoch,
                    'train_loss': float(train_loss),
                    'learning_rate': lr,
                    'model_architecture': self.model.name
            }
            
            if self.test_dataloader:
                valid_loss = self.__run_one_epoch(self.test_dataloader, is_training=False)
                print(f"Avg Train Loss: {train_loss}, Avg Val Loss: {valid_loss} \n")
                logging.info(f"Avg Train Loss: {train_loss}, Avg Val Loss: {valid_loss} \n")
                
                if valid_loss < best_val_loss:
                    best_val_loss = valid_loss 
                    self.model.save_to(checkpoint_path + f'/{self.model.name}_best_weights')
                    
                    training_metadata['valid_loss'] = valid_loss

                with open(str(Path(checkpoint_path)) + '/best_metadata.json', 'w') as f:
                    json.dump(training_metadata, f)
                    
            else:
                print(f"Avg Train Loss: {train_loss}")
                logging.info(f"Avg Train Loss: {train_loss}")
            
        self.model.save_to(checkpoint_path + f'/{self.model.name}_last_weights')
        
        with open(str(Path(checkpoint_path)) + '/last_metadata.json', 'w') as f:
                    json.dump(training_metadata, f)
        
        logging.warning("Training finished.")
        if self.device != 'cpu':
            getattr(torch, self.device).empty_cache()
        
    def __run_one_epoch(self, dataloader: DataLoader, is_training: bool=True) -> float:
        epoch_loss = 0
        for batch_id, batch in enumerate(dataloader):
            input_ids = batch.input_ids.to(self.device)
            attention_mask = batch.attention_mask.to(self.device)
            labels = batch.labels.to(self.device)
            
            if is_training:
                with torch.autocast(device_type=self.device, dtype=torch.bfloat16):
                    outputs = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels
                    )
                    loss = outputs.loss 
                    
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()
                self.lr_scheduler.step()
                print(f"\t Batch {batch_id + 1}, loss: {loss}")
                logging.info(f"\t Batch {batch_id + 1}, loss: {loss}")
                
            else:
                with torch.no_grad():
                    outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                loss = outputs.loss
            epoch_loss += loss 
        
        self.lr_scheduler.step()
        avg_loss = epoch_loss/(batch_id+1)
        return avg_loss
            
        