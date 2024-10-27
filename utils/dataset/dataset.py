import torch 
import torch.nn as nn 
from torch.utils.data import Dataset
from transformers import AutoTokenizer
import csv
from typing import List, Tuple, Dict

class LabelSet:
    
    def __init__(self, labels: List[str]):
        self.label2id = {
            k:v for v, k in enumerate(labels)
        }
        self.id2label = {
            k:v for k, v in enumerate(labels)
        }

class ToxicDataset(Dataset):
    
    def __init__(self, file_path: str, tokenizer_path: str, 
                 label_names: List[str], max_len: int = 512, max_rows: int = 30000):
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        self.text = []
        self.labelset = LabelSet(label_names)
        self.labels = []
        self.max_len = max_len
        
        with open(file_path, "r", encoding="utf8") as file:
            csv_file = csv.DictReader(file)
            for i, row in enumerate(csv_file):
                if i >= max_rows:
                    break
                self.text.append(row.get("comment_text"))
                self.labels.append(
                    [int(row.get(label)) for label in label_names]
                )
    
    def __len__(self) -> int:
        return len(self.text)
    
    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        text_input = self.text[index]
        tokens = self.tokenizer(text_input, padding='max_length', 
                                     max_length=self.max_len, 
                                     truncation=True, return_tensors="pt")
        input_ids = tokens['input_ids']
        attention_mask = tokens['attention_mask']
        labels = torch.FloatTensor(self.labels[index])
        
        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels
        }
        
class TrainingBatch:
    
    def __init__(self, data: List[ToxicDataset]):
        self.input_ids = data[0]['input_ids']
        self.attention_mask = data[0]['attention_mask']
        self.labels = data[0]['labels'].unsqueeze(0)
        
        for i in range(1, len(data)):
            self.input_ids = torch.cat([self.input_ids, data[i]['input_ids']], dim=0)
            self.attention_mask = torch.cat([self.attention_mask, data[i]['attention_mask']], dim=0)
            self.labels = torch.cat([self.labels, data[i]['labels'].unsqueeze(0)], dim=0)
            
        

                
        