import os
os.environ["CUDA_VISIBLE_DEVICES"] = "" 

from datasets import load_from_disk
from transformers import Trainer, TrainingArguments
from model import get_model


tokenized_datasets = load_from_disk("data/processed_banking77")

model_ckpt = "distilbert-base-uncased"
model = get_model(model_ckpt, num_labels=77)

training_args = TrainingArguments(
    output_dir="./results",
    eval_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    num_train_epochs=3,
    weight_decay=0.01,
)


trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["test"],
)


trainer.train()