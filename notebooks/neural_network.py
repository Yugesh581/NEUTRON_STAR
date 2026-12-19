import torch
import torch.nn as nn
import torch.optim as optim

# 1. Create training data
X = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
Y = torch.tensor([[2.0], [4.0], [6.0], [8.0]])

# 2. Create a neural network
model = nn.Linear(1, 1)

# 3. Define loss function
loss_function = nn.MSELoss()

# 4. Define optimizer
optimizer = optim.SGD(model.parameters(), lr=0.01)

# 5. Training loop
for epoch in range(1000):

    # Forward pass
    predictions = model(X)

    # Calculate loss
    loss = loss_function(predictions, Y)

    # Clear previous gradients
    optimizer.zero_grad()

    # Backpropagation
    loss.backward()

    # Update weights
    optimizer.step()

    if (epoch + 1) % 100 == 0:
        print(f"Epoch: {epoch+1}, Loss: {loss.item():.4f}")

# 6. Test the trained model
test_input = torch.tensor([[5.0]])

prediction = model(test_input)

print("\nPrediction for input 5:", prediction.item())