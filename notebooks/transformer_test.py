import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_name = "HuggingFaceTB/SmolLM2-360M"

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Load language model
model = AutoModelForCausalLM.from_pretrained(model_name)

# Input text
prompt = "The capital of India is"

# Convert text into token IDs
inputs = tokenizer(prompt, return_tensors="pt")

# Generate text
with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=30,
        do_sample=False
    )

# Convert generated IDs into text
result = tokenizer.decode(
    outputs[0],
    skip_special_tokens=True
)

print("Generated Text:")
print(result)