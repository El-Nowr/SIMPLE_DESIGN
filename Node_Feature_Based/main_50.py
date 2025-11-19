import numpy as np
import torch

# Import from our modules
from model import ResourcePoolingGNN
from data_utlis_1 import generate_game_dataset_new, RPIDSDatasetNew
from train_utils import train_model_new, evaluate_model_new, visualize_predictions_new

# Set Random Seeds for Reproducibility
np.random.seed(42)
torch.manual_seed(42)

# Parameters - FOR 50 AND 100 AGENTS
num_samples_50 = 1000
num_samples_100 = 400

# Split ratios
train_ratio = 0.7
val_ratio = 0.15

print("=== Training GNN for New Utility Function (50 & 100 Agents) ===")
print("Utility: U(e_i, e_{-i}) = ln(∑_j X_{ij} * e_j) - c_i * e_i")

# Generate data for 50 agents
print("\nGenerating data for 50 agents...")
dataset_50 = generate_game_dataset_new(num_samples=num_samples_50, agent_count=50)

# Split dataset
train_size_50 = int(train_ratio * len(dataset_50))
val_size_50 = int(val_ratio * len(dataset_50))

train_games_50 = dataset_50[:train_size_50]
val_games_50 = dataset_50[train_size_50:train_size_50 + val_size_50]
test_games_50 = dataset_50[train_size_50 + val_size_50:]

# Create PyTorch Geometric datasets
train_dataset_50 = RPIDSDatasetNew(train_games_50)
val_dataset_50 = RPIDSDatasetNew(val_games_50)
test_dataset_50 = RPIDSDatasetNew(test_games_50)

print(f"Dataset for 50 agents: {len(train_games_50)} train, {len(val_games_50)} val, {len(test_games_50)} test")

# Train and Evaluate Model for 50 Agents
print("\n=== Training Model for 50 Agents ===")

# Initialize model
model_50 = ResourcePoolingGNN(hidden_dim=64, num_iterations=10)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Training on device: {device}")

# Train model
print("Training model for 50 agents...")
model_50, train_losses_50, val_losses_50 = train_model_new(
    train_dataset=train_dataset_50,
    val_dataset=val_dataset_50,
    model=model_50,
    hidden_dim=64,
    num_iterations=30,
    epochs=200,
    batch_size=64
)

# Evaluate model on test set
print("Evaluating model for 50 agents...")
error_50, predictions_50, targets_50 = evaluate_model_new(model_50, test_dataset_50, device)

# Visualize predictions
print("Visualizing predictions for 50 agents...")
visualize_predictions_new(model_50, test_games_50, num_samples=3, device=device)

# Generate and train for 100 agents
print("\n=== Training Model for 100 Agents ===")
print("Generating data for 100 agents...")
dataset_100 = generate_game_dataset_new(num_samples=num_samples_100, agent_count=100)

# Split dataset
train_size_100 = int(train_ratio * len(dataset_100))
val_size_100 = int(val_ratio * len(dataset_100))

train_games_100 = dataset_100[:train_size_100]
val_games_100 = dataset_100[train_size_100:train_size_100 + val_size_100]
test_games_100 = dataset_100[train_size_100 + val_size_100:]

# Create PyTorch Geometric datasets
train_dataset_100 = RPIDSDatasetNew(train_games_100)
val_dataset_100 = RPIDSDatasetNew(val_games_100)
test_dataset_100 = RPIDSDatasetNew(test_games_100)

print(f"Dataset for 100 agents: {len(train_games_100)} train, {len(val_games_100)} val, {len(test_games_100)} test")

# Initialize and train model for 100 agents
model_100 = ResourcePoolingGNN(hidden_dim=64, num_iterations=10)

print("Training model for 100 agents...")
model_100, train_losses_100, val_losses_100 = train_model_new(
    train_dataset=train_dataset_100,
    val_dataset=val_dataset_100,
    model=model_100,
    hidden_dim=64,
    num_iterations=30,
    epochs=200,
    batch_size=32
)

# Evaluate model on test set
print("Evaluating model for 100 agents...")
error_100, predictions_100, targets_100 = evaluate_model_new(model_100, test_dataset_100, device)

# Visualize predictions
print("Visualizing predictions for 100 agents...")
visualize_predictions_new(model_100, test_games_100, num_samples=3, device=device)

print("\n=== Training Complete! ===")
print(f"50-agent model - Test Error: {error_50:.2f}%")
print(f"100-agent model - Test Error: {error_100:.2f}%")

# Performance comparison plot
import matplotlib.pyplot as plt

print("\n=== Creating Performance Summary Plot ===")

# Create a simple performance comparison plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Plot 1: MSE Comparison (calculate actual MSE values)
models = ['50 Agents', '100 Agents']
mse_50 = np.mean((predictions_50 - targets_50) ** 2)
mse_100 = np.mean((predictions_100 - targets_100) ** 2)
mse_values = [mse_50, mse_100]
colors = ['skyblue', 'lightcoral']

bars1 = ax1.bar(models, mse_values, color=colors, alpha=0.7, edgecolor='black')
ax1.set_ylabel('Mean Squared Error (MSE)')
ax1.set_title('Model Performance: MSE')
ax1.set_ylim(0, max(mse_values) * 1.2)

# Add value labels on bars
for bar, value in zip(bars1, mse_values):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(mse_values)*0.02, 
             f'{value:.4f}', ha='center', va='bottom', fontweight='bold')

# Plot 2: Relative Error Comparison  
rel_errors = [error_50, error_100]

bars2 = ax2.bar(models, rel_errors, color=colors, alpha=0.7, edgecolor='black')
ax2.set_ylabel('Relative Error (%)')
ax2.set_title('Model Performance: Relative Error')
ax2.set_ylim(0, max(rel_errors) * 1.2)

# Add value labels on bars
for bar, value in zip(bars2, rel_errors):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(rel_errors)*0.02, 
             f'{value:.2f}%', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.suptitle('GNN Performance for New Utility Function (50 & 100 Agents)\nU(e_i, e_{-i}) = ln(∑_j X_{ij} * e_j) - c_i * e_i', 
             fontsize=14, y=1.02)
plt.savefig("performance_comparison_50_100_agents.png", dpi=300, bbox_inches='tight')
plt.show()

print("\n=== Running Sensitivity Analysis ===")

from sensitivity_analysis import sensitivity_analysis, plot_sensitivity, full_sensitivity_analysis, plot_full_sensitivity, analyze_specific_edges

sample_game = test_games_50[0]  # Use 50-agent model for sensitivity analysis

# Original sensitivity analysis (c only)
sensitivities = sensitivity_analysis(model_50, sample_game, device)
plot_sensitivity(sensitivities, sample_game, 
                "GNN Sensitivity to Input Parameters (50-agent model)",
                filename="node_sensitivity_50agents.png")

print("\n=== Running FULL Sensitivity Analysis (including edge weights) ===")

# Full sensitivity analysis (c and edge weights)
full_sensitivities = full_sensitivity_analysis(model_50, sample_game, device)
plot_full_sensitivity(full_sensitivities, sample_game, 
                     "Complete GNN Sensitivity Analysis (50-agent model)",
                     filename="full_sensitivity_50agents.png")
analyze_specific_edges(full_sensitivities, sample_game)

print("\n=== All Analysis Complete! ===")