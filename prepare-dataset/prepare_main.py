import tiktoken
import torch
from data_loader import create_dataloader_v1

with open("the-verdict.txt", "r", encoding="utf-8") as f:
	raw_text = f.read()
 
tokenizer = tiktoken.get_encoding("gpt2")

vocab_size = tokenizer.n_vocab # 50257
output_dim = 256
context_window = 4

## Create an embedding layer for token without positional information.
token_embeddings_layer = torch.nn.Embedding(vocab_size, output_dim)

dataloader = create_dataloader_v1(raw_text, tokenizer, batch_size=8, context_window=context_window, stride=context_window, shuffle=False)
data_iter = iter(dataloader)
inputs, targets = next(data_iter)
print("Inputs:\n", inputs)
print("Targets:\n", targets)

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


