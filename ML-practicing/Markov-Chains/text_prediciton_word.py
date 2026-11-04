import torch
import random
import spacy
import time
import pickle as pkl
import os
device = 'gpu(cuda)'if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")




if os.path.exists("training_data/train.pkl"):
    train = pkl.load(open("training_data/train.pkl", "rb"))
    print("training data loaded from train.pkl")
else:
    nlp = spacy.load("en_core_web_sm")
    nlp.max_length = 1500

    train = []

    with open("training_data/wizard-of-oz.txt", "r", encoding='utf-8') as file:
        text0 = file.read()
        doc = nlp(text0)
        for token in doc:
            train.append(token.text)
        print("finished book 1")

    with open("training_data/pg2701.txt", "r", encoding='utf-8') as file:
        text1 = file.read()
        doc = nlp(text1)
        for token in doc:
            train.append(token.text)
        print("finished book 2")

    with open("training_data/pg1342.txt", "r", encoding='utf-8') as file:
        text2 = file.read()
        doc = nlp(text2)
        for token in doc:
            train.append(token.text)
        print("finished book 3")

    with open("training_data/pg1513.txt", "r", encoding='utf-8') as file:
        text3 = file.read()
        doc = nlp(text3)
        for token in doc:
            train.append(token.text)
        print("finished book 4")

    with open("training_data/pg76727.txt", "r", encoding='utf-8') as file:
        text4 = file.read()
        doc = nlp(text4)
        for token in doc:
            train.append(token.text)
        print("finished book 5")

    pkl.dump(train, open("training_data/train.pkl", "wb"))
    print("data saved to train.pkl")

# chars = sorted(set(text))
# vocab_size = len(chars)
# print(f"Vocab size: {vocab_size} characters: {chars}")

block_size = 3

# text = text0 + text1 + text2 + text3 + text4

# print(len(text))




# train = text.split()
print(train[:50])



model = {}

for i in range(len(train) - block_size):
    context = " ".join(train[i:i+block_size])
    target = train[block_size+i]
    if context not in model:
        model[context] = {}
    if target not in model[context]:
        model[context][target] = 0
    model[context][target] += 1

print("\n\n")
prompt = "Nothing of importance occurred until reaching Suez" #input("Prompt: ")   # dependent by block size
prompt  = prompt.split()
for i in range(500):
    context = " ".join(prompt[-block_size:])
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
        time.sleep(0.1)
    prompt.append(nxt_char) # prompt += nxt_char
    

print(" ".join(prompt))