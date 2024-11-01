import argparse
import yaml
from typing import Dict, Tuple, Optional

from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR, LRScheduler
from torch.utils.data import DataLoader, Dataset
import torch.nn as nn 

from ml_pipeline.utils.dataset import ToxicDataset, TrainingBatch
from ml_pipeline.utils import Trainer

from ml_pipeline.model import LongformerToxic

def load_config(config_path: str):
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)

def initialize_dataset(config: Dict[str, str]) -> Tuple[Dataset, Optional[Dataset]]:
    labels = config['dataset']['labels']
    tokenizer = config['dataset']['pretrained_tokenizer']
    max_len = config['dataset']['max_length']
    train_path = config['dataset']['train_data']['path']
    train_max_rows = config['dataset']['train_data']['max_rows']
    test_path = config['dataset']['test_data']['path']
    test_max_rows = config['dataset']['test_data']['path']
    
    train_set = ToxicDataset(file_path=train_path, 
                             tokenizer_path=tokenizer, 
                             label_names=labels,
                             max_rows=train_max_rows,
                             max_len=max_len)
    
    try: 
        test_set = ToxicDataset(file_path=test_path, 
                             tokenizer_path=tokenizer, 
                             label_names=labels,
                             max_rows=test_max_rows,
                             max_len=max_len)
    except:
        test_set = None
    
    return train_set, test_set

def initialize_model(config: Dict[str, str], train_set: Dataset) -> nn.Module:
    model = LongformerToxic(
        num_labels=config['model']['num_labels'],
        pretrained_name=config['model']['pretrained_path'],
        id2label=train_set.labelset.id2label,
        label2id=train_set.labelset.label2id,
        freeze_model=False
    )
    
    return model 

def initialize_optimizer_scheduler(config: Dict[str, str], model: nn.Module) -> Tuple[Optimizer, LRScheduler]:
    optimizer = AdamW(model.parameters(), 
                      lr=config['training']['optimizer']['params']['lr'])
    lr_scheduler = CosineAnnealingLR(optimizer, 
                                     T_max=config['training']['lr_scheduler']['params']['T_max'])
    
    return optimizer, lr_scheduler

def initialize_trainer(config: Dict[str, str],
                       model: nn.Module,
                       optimizer: Optimizer,
                       lr_scheduler: LRScheduler,
                       train_set: Dataset, 
                       test_set: Optional[Dataset]=None) -> Trainer:
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        batch_size=config['training']['batch_size'],
        train_data=train_set,
        test_data=test_set,
        device=config['training']['device']
    )
    return trainer

def main(args):
    config = load_config(args.config)
    train_set, test_set = initialize_dataset(config=config)
    model = initialize_model(config=config, train_set=train_set)
    optimizer, lr_scheduler = initialize_optimizer_scheduler(
        config=config,
        model=model,
    )
    trainer = initialize_trainer(
        config=config,
        model=model,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        train_set=train_set,
        test_set=test_set
    )
    
    trainer.train(epochs=config['training']['epochs'], 
                  checkpoint_path=config['training']['checkpoint_path'])
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="configure train config file")
    parser.add_argument('--config', type=str, required=True, help='Path to the config YAML file')
    
    args = parser.parse_args()

    main(args)