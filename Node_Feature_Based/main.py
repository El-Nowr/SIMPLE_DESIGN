#%%
import numpy as np
import torch
import random
import os
def set_all_seeds(seed=42):
    """Set all random seeds for complete reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    
    # Critical for CUDA determinism
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    os.environ['PYTHONHASHSEED'] = str(seed)
    
    print(f"✓ All seeds set to {seed}")

# Set seed at the very beginning
set_all_seeds(42)

# Import from our modules
from model import ResourcePoolingGNN
from data_utlis_1 import generate_game_dataset_new, RPIDSDatasetNew
from train_utils import train_model_new, evaluate_model_new, visualize_predictions_new

# Parameters
num_samples_20 = 1000
num_samples_30 = 1000

# Split ratios
train_ratio = 0.7
val_ratio = 0.15

print("=== Training GNN for New Utility Function ===")
print("Utility: U(e_i, e_{-i}) = ln(∑_j X_{ij} * e_j) - c_i * e_i")
#%% ============================================================
# GENERATE ALL DATA HERE (ONCE)
# ============================================================

REGENERATE = False   # <<< SET TO TRUE when you want NEW data

DATA_PATH_20 = "dataset_20.pt"
DATA_PATH_30 = "dataset_30.pt"

def load_or_generate_dataset(path, num_samples, agent_count):
    """Load dataset from disk, or generate + save it."""
    if os.path.exists(path) and not REGENERATE:
        print(f"\nLoading saved dataset: {path}")
        return torch.load(path,weights_only=False)
    else:
        print(f"\nGenerating dataset for {agent_count} agents...")
        dataset = generate_game_dataset_new(num_samples=num_samples, agent_count=agent_count)
        torch.save(dataset, path)
        print(f"✓ Saved dataset to {path}")
        return dataset

dataset_20 = load_or_generate_dataset(
    path=DATA_PATH_20,
    num_samples=num_samples_20,
    agent_count=20
)
#print("\n=== Generating ALL Data (One Time) ===")

# Generate data for 20 agents
#print("\nGenerating data for 20 agents...")
#dataset_20 = generate_game_dataset_new(num_samples=num_samples_20, agent_count=20)

# Split dataset
train_size_20 = int(train_ratio * len(dataset_20))
val_size_20 = int(val_ratio * len(dataset_20))

train_games_20 = dataset_20[:train_size_20]
val_games_20 = dataset_20[train_size_20:train_size_20 + val_size_20]
test_games_20 = dataset_20[train_size_20 + val_size_20:]

# Create PyTorch Geometric datasets
train_dataset_20 = RPIDSDatasetNew(train_games_20)
val_dataset_20 = RPIDSDatasetNew(val_games_20)
test_dataset_20 = RPIDSDatasetNew(test_games_20)

print(f"Dataset for 20 agents: {len(train_games_20)} train, {len(val_games_20)} val, {len(test_games_20)} test")

# Generate data for 30 agents
#print("\nGenerating data for 30 agents...")
#dataset_30 = generate_game_dataset_new(num_samples=num_samples_30, agent_count=30)
dataset_30 = load_or_generate_dataset(
    path=DATA_PATH_30,
    num_samples=num_samples_30,
    agent_count=30
)
# Split dataset
train_size_30 = int(train_ratio * len(dataset_30))
val_size_30 = int(val_ratio * len(dataset_30))

train_games_30 = dataset_30[:train_size_30]
val_games_30 = dataset_30[train_size_30:train_size_30 + val_size_30]
test_games_30 = dataset_30[train_size_30 + val_size_30:]

# Create PyTorch Geometric datasets
train_dataset_30 = RPIDSDatasetNew(train_games_30)
val_dataset_30 = RPIDSDatasetNew(val_games_30)
test_dataset_30 = RPIDSDatasetNew(test_games_30)

print(f"Dataset for 30 agents: {len(train_games_30)} train, {len(val_games_30)} val, {len(test_games_30)} test")

# Verify data consistency
print(f"\n✓ Data generation complete!")
print(f"20-agent test targets: [{min([g['E'].min() for g in test_games_20]):.3f}, {max([g['E'].max() for g in test_games_20]):.3f}]")
print(f"30-agent test targets: [{min([g['E'].min() for g in test_games_30]):.3f}, {max([g['E'].max() for g in test_games_30]):.3f}]")

#%% ============================================================
# TRAIN 20-AGENT MODEL
# ============================================================
print("\n=== Training Model for 20 Agents ===")
set_all_seeds(42)  # Reset seed for model initialization

# Initialize model
model_20 = ResourcePoolingGNN(hidden_dim=64, num_iterations=10)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Training on device: {device}")

# Train model
print("Training model for 20 agents...")
model_20, train_losses_20, val_losses_20 = train_model_new(
    train_dataset=train_dataset_20,
    val_dataset=val_dataset_20,
    model=model_20,
    hidden_dim=64,
    num_iterations=30,
    epochs=200,
    batch_size=32
)

# Evaluate 20-agent model
print("\n=== Evaluating Model for 20 Agents ===")

print("\n--- TRAIN SET ---")
train_error_20, train_pred_20, train_targ_20 = evaluate_model_new(model_20, train_dataset_20, device)

print("\n--- VALIDATION SET ---")
val_error_20, val_pred_20, val_targ_20 = evaluate_model_new(model_20, val_dataset_20, device)

print("\n--- TEST SET ---")
test_error_20, test_pred_20, test_targ_20 = evaluate_model_new(model_20, test_dataset_20, device)

# Visualize predictions
print("\nVisualizing predictions for 20 agents...")
visualize_predictions_new(model_20, test_games_20, num_samples=5, device=device)

#%% ============================================================
# TRAIN 30-AGENT MODEL
# ============================================================
print("\n=== Training Model for 30 Agents ===")
set_all_seeds(42)  # Reset seed for model initialization

# Initialize and train model for 30 agents
model_30 = ResourcePoolingGNN(hidden_dim=64, num_iterations=10)

print("Training model for 30 agents...")
model_30, train_losses_30, val_losses_30 = train_model_new(
    train_dataset=train_dataset_30,
    val_dataset=val_dataset_30,
    model=model_30,
    hidden_dim=64,
    num_iterations=30,
    epochs=200,
    batch_size=32
)

# Evaluate 30-agent model
print("\n=== Evaluating Model for 30 Agents ===")

print("\n--- TRAIN SET ---")
train_error_30, train_pred_30, train_targ_30 = evaluate_model_new(model_30, train_dataset_30, device)

print("\n--- VALIDATION SET ---")
val_error_30, val_pred_30, val_targ_30 = evaluate_model_new(model_30, val_dataset_30, device)

print("\n--- TEST SET ---")
test_error_30, test_pred_30, test_targ_30 = evaluate_model_new(model_30, test_dataset_30, device)

# Visualize predictions
print("\nVisualizing predictions for 30 agents...")
visualize_predictions_new(model_30, test_games_30, num_samples=5, device=device)

print("\n=== Training Complete! ===")
print(f"20-agent model - Test Error: {test_error_20:.2f}%")
print(f"30-agent model - Test Error: {test_error_30:.2f}%")

#%% ============================================================
# PERFORMANCE COMPARISON PLOTS
# ============================================================
import matplotlib.pyplot as plt

print("\n=== Creating Performance Summary Plot ===")

# Create a simple performance comparison plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Calculate actual MSE from results
mse_20 = np.mean((test_pred_20 - test_targ_20) ** 2)
mse_30 = np.mean((test_pred_30 - test_targ_30) ** 2)

# Plot 1: MSE Comparison
models = ['20 Agents', '30 Agents']
mse_values = [mse_20, mse_30]
colors = ['skyblue', 'lightcoral']

bars1 = ax1.bar(models, mse_values, color=colors, alpha=0.7, edgecolor='black')
ax1.set_ylabel('Mean Squared Error (MSE)')
ax1.set_title('Model Performance: MSE')
ax1.set_ylim(0, max(mse_values) * 1.2)

# Add value labels on bars
for bar, value in zip(bars1, mse_values):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(mse_values)*0.02, 
             f'{value:.6f}', ha='center', va='bottom', fontweight='bold')

# Plot 2: Relative Error Comparison  
rel_errors = [test_error_20, test_error_30]

bars2 = ax2.bar(models, rel_errors, color=colors, alpha=0.7, edgecolor='black')
ax2.set_ylabel('Relative Error (%)')
ax2.set_title('Model Performance: Relative Error')
ax2.set_ylim(0, max(rel_errors) * 1.2)

# Add value labels on bars
for bar, value in zip(bars2, rel_errors):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(rel_errors)*0.02, 
             f'{value:.2f}%', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.suptitle('GNN Performance for New Utility Function\nU(e_i, e_{-i}) = ln(∑_j X_{ij} * e_j) - c_i * e_i', 
             fontsize=14, y=1.02)
plt.savefig('performance_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

#%% ============================================================
# SENSITIVITY ANALYSIS
# ============================================================
print("\n=== Running True vs GNN Sensitivity Analysis ===")

# Import the new integrated sensitivity analysis
from sensitivity_analysis import run_full_sensitivity_analysis

# Run sensitivity analysis on 20-agent model
print("Analyzing 20-agent model sensitivities...")
sensitivity_results_20 = run_full_sensitivity_analysis(
    model=model_20,
    test_games=test_games_20,
    device=device
)

print("\nAnalyzing 30-agent model sensitivities...")
sensitivity_results_30 = run_full_sensitivity_analysis(
    model=model_30,
    test_games=test_games_30, 
    device=device
)

print("\n=== All Analysis Complete! ===")

# %%
