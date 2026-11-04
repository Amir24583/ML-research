import torch
import random
import time
device = 'cuda'if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

with open("training_data/wizard-of-oz.txt", "r", encoding='utf-8') as file:
    text = file.read()  

# chars = sorted(set(text))
# vocab_size = len(chars)
# print(f"Vocab size: {vocab_size} characters: {chars}")

block_size = 12

train = text

model = {}

for i in range(len(train) - block_size):
    context = train[i:i+block_size]
    target = train[block_size+i]
    if context not in model:
        model[context] = {}
    if target not in model[context]:
        model[context][target] = 0
    model[context][target] += 1

prompt = "The wizard is intelligent"  # dependent by block size

for i in range(1000):
    context = prompt[-block_size:]
    nxt_char = "A"
    print(context, model[context])
    if len(model[context]) == 1:
        nxt_char = next(iter(model[context]))
    else:
        letters = []
        count = []
        for c in model[context].keys():
            letters.append(c)
            count.append(model[context][c])
        nxt_char = random.choices(letters, count)[0]
        #print(letters, count, nxt_char)
    #time.sleep(0.1)
    prompt += nxt_char
    

print(prompt)