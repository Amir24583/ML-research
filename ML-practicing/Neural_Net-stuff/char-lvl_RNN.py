import torch
import torch.nn as nn

block_size = 12

with open("training_data/wizard-of-oz.txt", "r", encoding='utf-8') as file:
    text = file.read()

chars = sorted(set(text))

string_to_int = {char:i for i, char in enumerate(chars)}
int_to_string = {i:char for i, char in enumerate(chars)}

data = torch.tensor([string_to_int[char] for char in text], dtype=torch.long)

def get_batch():
