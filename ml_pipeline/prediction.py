from typing import Any, List, Union
from transformers import pipeline, AutoTokenizer
from ml_pipeline.model import LongformerToxic
import yaml
import torch.nn as nn 
from ml_pipeline.utils.dataset import LabelSet

class Prediction:
    
    def __init__(self, config_path: str):
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        labels = self.config['dataset']['labels']
        
        labelset = LabelSet(labels=labels)
        device = self.config['training']['device']
        
        self.model = LongformerToxic(
            num_labels=self.config['model']['num_labels'],
            pretrained_name=self.config['model']['pretrained_path'],
            id2label=labelset.id2label,
            label2id=labelset.label2id,
            freeze_model=False
        ).to(device)
        
        checkpoint_path = self.config['training']['checkpoint_path']
        self.model.load_from(checkpoint_path + f'/{self.model.name}_last_weights')
        
        self.pipe = pipeline(
            task='text-classification',
            model=self.model,
            tokenizer=self.config['dataset']['pretrained_tokenizer'],
            return_all_scores=True,
            device=device
        )

    def predict(self, text: Union[str, List[str]]) -> Any:
        return self.pipe(text)



           