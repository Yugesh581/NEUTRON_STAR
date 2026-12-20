from transformers import AutoModelForCausalLM

model_name = "HuggingFaceTB/SmolLM2-360M"

model = AutoModelForCausalLM.from_pretrained(model_name)

# Print model configuration
print("\nMODEL CONFIGURATION")
print(model.config)

# Count parameters
total_params = sum(p.numel() for p in model.parameters())

trainable_params = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print("\nMODEL STATISTICS")
print("Total Parameters:", total_params)
print("Trainable Parameters:", trainable_params)

print("\nMODEL ARCHITECTURE")
print(model)