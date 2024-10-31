from utils.dataset import ToxicDataset, TrainingBatch
from model import LongformerToxic
from utils import Trainer 
from torch.optim import AdamW
from torch.optim.lr_scheduler import StepLR


path = "/Users/assingyang/Documents/Threat Detector/train-2.csv"
tokenizer = "textattack/bert-base-uncased-yelp-polarity"
labels = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]

data = ToxicDataset(
    path, tokenizer, labels
)
batch = TrainingBatch([data[i] for i in range(2)])
model = LongformerToxic(
    num_labels=len(labels),
    pretrained_name="textattack/bert-base-uncased-yelp-polarity",
    id2label=data.labelset.id2label,
    label2id=data.labelset.label2id
)

optimizer = AdamW(model.parameters(), lr=0.0001)
lr_scheduler = StepLR(optimizer, step_size=100, gamma=1)

trainer = Trainer(
    model=model,
    optimizer=optimizer,
    lr_scheduler=lr_scheduler,
    batch_size=8,
    train_data=data
)

trainer.train(epochs=10, checkpoint_path="model_info")
