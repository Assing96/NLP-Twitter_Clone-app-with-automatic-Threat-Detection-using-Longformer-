import torch
import torch.nn as nn 
from transformers import LongformerForSequenceClassification, LongformerConfig
from transformers.modeling_outputs import SequenceClassifierOutput
import os 

class LongformerToxic(nn.Module):
    
    def __init__(self, num_labels: int, pretrained_name: str, id2label: dict,
                 label2id: dict, freeze_model: bool = False):
        super().__init__()
        self.num_labels = num_labels
        
        if pretrained_name == '':
            self.model = LongformerForSequenceClassification(config=LongformerConfig())
        else:
            self.model = LongformerForSequenceClassification.from_pretrained(pretrained_name,
                                                                    problem_type="multi_label_classification")
        self.model.num_labels = self.num_labels

        if freeze_model:
            for parameter in self.model.parameters():
                parameter.requires_grad = False

        self.model.classifier.out_proj = nn.Linear(
            in_features=self.model.classifier.dense.out_features, out_features=self.num_labels)

        self.config = self.model.config
        self.config.id2label = id2label
        self.config.label2id = label2id
        self.config.num_labels = self.num_labels

        self.device = self.model.device
        self.can_generate = self.model.can_generate
        
        self.name = pretrained_name.split('/')[-1]
        
    def forward(self,
                input_ids: torch.Tensor,
                attention_mask: torch.Tensor,
                labels: torch.Tensor = None,
                **kwargs) -> SequenceClassifierOutput:
    
        return self.model(input_ids=input_ids,
                             attention_mask=attention_mask,
                             labels=labels,
                             **kwargs)
    
    def save_to(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self.state_dict(), path)

    def load_from(self, path: str):
        self.load_state_dict(torch.load(path))