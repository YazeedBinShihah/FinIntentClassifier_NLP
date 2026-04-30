from datasets import load_dataset
import pandas as pd
import re
import os
from transformers import AutoTokenizer
def clean_text(batch):
    texts= batch["text"]
    cleaned_texts = []
    for text in batch["text"]:
        text = text.lower() 
        text = re.sub(r'[^\w\s\?.,]', '', text) 
        text = re.sub(r'\s+', ' ', text).strip() 
        cleaned_texts.append(text)
    return {"text": cleaned_texts}
dataset = load_dataset("mteb/banking77")
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
dataset = dataset.map(clean_text, batched=True)

def tokenize_fn(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=64)


tokenized_datasets = dataset.map(tokenize_fn, batched=True)

os.makedirs("data", exist_ok=True)
tokenized_datasets.save_to_disk("data/processed_banking77")
print("Dataset saved to disk! You can now start training.")
