import torch

from data_loader import create_dataloader_v1
from tokenizer.byte_pair_encoding_tokenizer import BytePairEncodingTokenizer

## Read training dataset as raw_text
with open("the-verdict.txt", "r", encoding="utf-8") as f:
	raw_text = f.read()

## Initialize tokenizer 
tokenizer = BytePairEncodingTokenizer("gpt2")

## Important parameters for training
vocab_size = tokenizer.n_vocab # 50257
output_dim = 256
context_window = 4

## Sliding window approach to create input and target sequences for training
dataloader = create_dataloader_v1(raw_text, tokenizer, batch_size=8, context_window=context_window, stride=context_window, shuffle=False)
data_iter = iter(dataloader)
inputs, targets = next(data_iter)
print("Inputs:\n", inputs)
print("Targets:\n", targets)

## Create an embedding layer for token without positional information.
token_embeddings_layer = torch.nn.Embedding(vocab_size, output_dim)
token_embeddings = token_embeddings_layer(inputs)
print(token_embeddings.shape)

## Create another embedding layer to incorporate positional information.
pos_embeddings_layer = torch.nn.Embedding(context_window, output_dim)
pos_embeddings = pos_embeddings_layer(torch.arange(context_window))
print(pos_embeddings.shape)

## Prepare final input embeddings
input_embeddings = token_embeddings + pos_embeddings
print(input_embeddings)
print(input_embeddings.shape)


