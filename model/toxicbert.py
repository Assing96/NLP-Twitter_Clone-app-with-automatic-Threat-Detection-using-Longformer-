import torch
import torch.nn as nn 
from transformers import BertForSequenceClassification, BertConfig
from transformers.modeling_outputs import SequenceClassifierOutput
import os 

class BertToxic(nn.Module):
    
    def __init__(self, num_labels: int, bert_name: str, id2label: dict,
                 label2id: dict, freeze_model: bool = False):
        super().__init__()
        self.num_labels = num_labels
        
        if bert_name == '':
            self.model = BertForSequenceClassification(config=BertConfig())
        else:
            self.model = BertForSequenceClassification.from_pretrained(bert_name,
                                                                    problem_type="multi_label_classification")
        self.model.num_labels = self.num_labels

        if freeze_model:
            for parameter in self.model.parameters():
                parameter.requires_grad = False

        self.model.classifier = nn.Linear(
            in_features=self.model.classifier.in_features, out_features=self.num_labels)

        self.config = self.model.config
        self.config.id2label = id2label
        self.config.label2id = label2id
        self.config.num_labels = self.num_labels

        self.device = self.model.device
        self.can_generate = self.model.can_generate
        
        self.name = bert_name.split('/')[-1]
        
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