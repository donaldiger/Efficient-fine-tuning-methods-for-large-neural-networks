#Setup: cd into the repo, then: source .venv/bin/activate
#Check GPU: python -c "import torch; print(torch.backends.mps.is_available())"
"""
cd ~/Efficient-fine-tuning-methods-for-large-neural-networks
conda deactivate
"""

import torch
import peft
from transformers import GPT2Tokenizer, GPT2LMHeadModel

device = "mps"

tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
model = GPT2LMHeadModel.from_pretrained('gpt2').to(device)

inputs = tokenizer("", return_tensors="pt").to(device)
out = model.generate(**inputs, max_new_tokens=30, pad_token_id=tokenizer.eos_token_id)
print(tokenizer.decode(out[0], skip_special_tokens=True))
