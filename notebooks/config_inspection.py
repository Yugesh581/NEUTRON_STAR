from transformers import AutoConfig

model_name = "HuggingFaceTB/SmolLM2-360M"

config = AutoConfig.from_pretrained(model_name)

print("MODEL CONFIGURATION")
print("-------------------")

print("Model Type:", config.model_type)

print("Hidden Size:", config.hidden_size)

print("Number of Layers:", config.num_hidden_layers)

print("Attention Heads:", config.num_attention_heads)

print("Vocabulary Size:", config.vocab_size)

print("Maximum Position Embeddings:",
      config.max_position_embeddings)