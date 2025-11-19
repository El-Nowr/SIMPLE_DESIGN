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

print("\n=== Cross-Size Generalization Testing ===")

# Test 50-agent model on 100 agents
print("Testing 50-agent model on 100-agent networks...")
test_dataset_100_for_50 = generate_game_dataset_new(num_samples=200, agent_count=100)
test_dataset_100_for_50_pytorch = RPIDSDatasetNew(test_dataset_100_for_50)
error_50_on_100, pred_50_on_100, targ_50_on_100 = evaluate_model_new(model_50, test_dataset_100_for_50_pytorch, device)
mse_50_on_100 = np.mean((pred_50_on_100 - targ_50_on_100) ** 2)

# Test 100-agent model on 150 agents  
print("Testing 100-agent model on 150-agent networks...")
test_dataset_150_for_100 = generate_game_dataset_new(num_samples=200, agent_count=150)
test_dataset_150_for_100_pytorch = RPIDSDatasetNew(test_dataset_150_for_100)
error_100_on_150, pred_100_on_150, targ_100_on_150 = evaluate_model_new(model_100, test_dataset_150_for_100_pytorch, device)
mse_100_on_150 = np.mean((pred_100_on_150 - targ_100_on_150) ** 2)

print(f"\nCross-Size Results:")
print(f"50-agent model on 100 agents - MSE: {mse_50_on_100:.6f}, Error: {error_50_on_100:.2f}%")
print(f"100-agent model on 150 agents - MSE: {mse_100_on_150:.6f}, Error: {error_100_on_150:.2f}%")

# Performance comparison plot
import matplotlib.pyplot as plt

print("\n=== Creating Performance Summary Plot ===")

# Create enhanced performance comparison plot with cross-size results
fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))

# Plot 1: MSE Comparison - Same Size Testing
models = ['50 Agents', '100 Agents']
mse_50 = np.mean((predictions_50 - targets_50) ** 2)
mse_100 = np.mean((predictions_100 - targets_100) ** 2)
mse_values = [mse_50, mse_100]
colors = ['skyblue', 'lightcoral']

bars1 = ax1.bar(models, mse_values, color=colors, alpha=0.7, edgecolor='black')
ax1.set_ylabel('Mean Squared Error (MSE)')
ax1.set_title('Model Performance: Same Size Testing')
ax1.set_ylim(0, max(mse_values) * 1.2)

for bar, value in zip(bars1, mse_values):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(mse_values)*0.02, 
             f'{value:.4f}', ha='center', va='bottom', fontweight='bold')

# Plot 2: Relative Error Comparison - Same Size  
rel_errors = [error_50, error_100]

bars2 = ax2.bar(models, rel_errors, color=colors, alpha=0.7, edgecolor='black')
ax2.set_ylabel('Relative Error (%)')
ax2.set_title('Model Performance: Same Size Testing')
ax2.set_ylim(0, max(rel_errors) * 1.2)

for bar, value in zip(bars2, rel_errors):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(rel_errors)*0.02, 
             f'{value:.2f}%', ha='center', va='bottom', fontweight='bold')

# Plot 3: Cross-Size MSE Comparison
cross_models = ['50→100 agents', '100→150 agents']
cross_mse_values = [mse_50_on_100, mse_100_on_150]
cross_colors = ['orange', 'purple']

bars3 = ax3.bar(cross_models, cross_mse_values, color=cross_colors, alpha=0.7, edgecolor='black')
ax3.set_ylabel('Mean Squared Error (MSE)')
ax3.set_title('Cross-Size Generalization: MSE')
ax3.set_ylim(0, max(cross_mse_values) * 1.2)

for bar, value in zip(bars3, cross_mse_values):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(cross_mse_values)*0.02, 
             f'{value:.4f}', ha='center', va='bottom', fontweight='bold')

# Plot 4: Cross-Size Relative Error Comparison
cross_rel_errors = [error_50_on_100, error_100_on_150]

bars4 = ax4.bar(cross_models, cross_rel_errors, color=cross_colors, alpha=0.7, edgecolor='black')
ax4.set_ylabel('Relative Error (%)')
ax4.set_title('Cross-Size Generalization: Relative Error')
ax4.set_ylim(0, max(cross_rel_errors) * 1.2)

for bar, value in zip(bars4, cross_rel_errors):
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(cross_rel_errors)*0.02, 
             f'{value:.2f}%', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.suptitle('GNN Performance: Same-Size vs Cross-Size Testing (50 & 100 Agents)\nU(e_i, e_{-i}) = ln(∑_j X_{ij} * e_j) - c_i * e_i', 
             fontsize=14, y=1.02)
plt.savefig("performance_comparison_50_100_cross_size.png", dpi=300, bbox_inches='tight')
plt.show()

# ========================================
# COMMENTED OUT SENSITIVITY ANALYSIS 
# ========================================
# print("\n=== Running Sensitivity Analysis ===")

# from sensitivity_analysis import sensitivity_analysis, plot_sensitivity, full_sensitivity_analysis, plot_full_sensitivity, analyze_specific_edges

# sample_game = test_games_50[0]  # Use 50-agent model for sensitivity analysis

# # Original sensitivity analysis (c only)
# sensitivities = sensitivity_analysis(model_50, sample_game, device)
# plot_sensitivity(sensitivities, sample_game, 
#                 "GNN Sensitivity to Input Parameters (50-agent model)",
#                 filename="node_sensitivity_50agents.png")

# print("\n=== Running FULL Sensitivity Analysis (including edge weights) ===")

# # Full sensitivity analysis (c and edge weights)
# full_sensitivities = full_sensitivity_analysis(model_50, sample_game, device)
# plot_full_sensitivity(full_sensitivities, sample_game, 
#                      "Complete GNN Sensitivity Analysis (50-agent model)",
#                      filename="full_sensitivity_50agents.png")
# analyze_specific_edges(full_sensitivities, sample_game)

# print("\n=== All Analysis Complete! ===")

# ========================================
# REVERSE CROSS-TESTING EXPERIMENTS
# ========================================
print("\n" + "="*60)
print("REVERSE CROSS-TESTING: Training on More Agents, Testing on Fewer")
print("="*60)

# Test 50-agent model on 20 and 30 agents
print("\n--- Testing 50-agent model on smaller networks ---")

# Test on 20 agents
print("Testing 50-agent model on 20-agent networks...")
test_dataset_20_for_50 = generate_game_dataset_new(num_samples=200, agent_count=20)
test_dataset_20_for_50_pytorch = RPIDSDatasetNew(test_dataset_20_for_50)
error_50_on_20, pred_50_on_20, targ_50_on_20 = evaluate_model_new(model_50, test_dataset_20_for_50_pytorch, device)
mse_50_on_20 = np.mean((pred_50_on_20 - targ_50_on_20) ** 2)

# Test on 30 agents
print("Testing 50-agent model on 30-agent networks...")
test_dataset_30_for_50 = generate_game_dataset_new(num_samples=200, agent_count=30)
test_dataset_30_for_50_pytorch = RPIDSDatasetNew(test_dataset_30_for_50)
error_50_on_30, pred_50_on_30, targ_50_on_30 = evaluate_model_new(model_50, test_dataset_30_for_50_pytorch, device)
mse_50_on_30 = np.mean((pred_50_on_30 - targ_50_on_30) ** 2)

# Test 100-agent model on 20, 30, and 50 agents
print("\n--- Testing 100-agent model on smaller networks ---")

# Test on 20 agents
print("Testing 100-agent model on 20-agent networks...")
test_dataset_20_for_100 = generate_game_dataset_new(num_samples=200, agent_count=20)
test_dataset_20_for_100_pytorch = RPIDSDatasetNew(test_dataset_20_for_100)
error_100_on_20, pred_100_on_20, targ_100_on_20 = evaluate_model_new(model_100, test_dataset_20_for_100_pytorch, device)
mse_100_on_20 = np.mean((pred_100_on_20 - targ_100_on_20) ** 2)

# Test on 30 agents
print("Testing 100-agent model on 30-agent networks...")
test_dataset_30_for_100 = generate_game_dataset_new(num_samples=200, agent_count=30)
test_dataset_30_for_100_pytorch = RPIDSDatasetNew(test_dataset_30_for_100)
error_100_on_30, pred_100_on_30, targ_100_on_30 = evaluate_model_new(model_100, test_dataset_30_for_100_pytorch, device)
mse_100_on_30 = np.mean((pred_100_on_30 - targ_100_on_30) ** 2)

# Test on 50 agents
print("Testing 100-agent model on 50-agent networks...")
test_dataset_50_for_100 = generate_game_dataset_new(num_samples=200, agent_count=50)
test_dataset_50_for_100_pytorch = RPIDSDatasetNew(test_dataset_50_for_100)
error_100_on_50, pred_100_on_50, targ_100_on_50 = evaluate_model_new(model_100, test_dataset_50_for_100_pytorch, device)
mse_100_on_50 = np.mean((pred_100_on_50 - targ_100_on_50) ** 2)

# ========================================
# COMPREHENSIVE RESULTS SUMMARY
# ========================================
print("\n" + "="*80)
print("COMPREHENSIVE CROSS-TESTING RESULTS SUMMARY")
print("="*80)

print(f"\n--- Original Results (Same Size Training/Testing) ---")
print(f"50-agent model on 50 agents  - MSE: {mse_50:.6f}, Error: {error_50:.2f}%")
print(f"100-agent model on 100 agents - MSE: {mse_100:.6f}, Error: {error_100:.2f}%")

print(f"\n--- Forward Cross-Testing (Training on Fewer → Testing on More) ---")
if 'mse_50_on_100' in locals():
    print(f"50-agent model on 100 agents - MSE: {mse_50_on_100:.6f}, Error: {error_50_on_100:.2f}%")
if 'mse_100_on_150' in locals():
    print(f"100-agent model on 150 agents - MSE: {mse_100_on_150:.6f}, Error: {error_100_on_150:.2f}%")

print(f"\n--- Reverse Cross-Testing (Training on More → Testing on Fewer) ---")
print(f"50-agent model on 20 agents  - MSE: {mse_50_on_20:.6f}, Error: {error_50_on_20:.2f}%")
print(f"50-agent model on 30 agents  - MSE: {mse_50_on_30:.6f}, Error: {error_50_on_30:.2f}%")
print(f"100-agent model on 20 agents - MSE: {mse_100_on_20:.6f}, Error: {error_100_on_20:.2f}%")
print(f"100-agent model on 30 agents - MSE: {mse_100_on_30:.6f}, Error: {error_100_on_30:.2f}%")
print(f"100-agent model on 50 agents - MSE: {mse_100_on_50:.6f}, Error: {error_100_on_50:.2f}%")

# ========================================
# ENHANCED VISUALIZATION
# ========================================
print("\n=== Creating Enhanced Performance Comparison Plot ===")

# Create comprehensive comparison plot
fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))

# Plot 1: MSE Comparison - All Experiments
experiments = ['50→50', '100→100', '50→100*', '100→150*', '50→20', '50→30', '100→20', '100→30', '100→50']
mse_values_all = [
    mse_50, mse_100,
    mse_50_on_100 if 'mse_50_on_100' in locals() else 0,
    mse_100_on_150 if 'mse_100_on_150' in locals() else 0,
    mse_50_on_20, mse_50_on_30, mse_100_on_20, mse_100_on_30, mse_100_on_50
]

# Filter out zero values (experiments not run)
valid_experiments = []
valid_mse = []
colors = []
for i, (exp, mse) in enumerate(zip(experiments, mse_values_all)):
    if mse > 0:
        valid_experiments.append(exp)
        valid_mse.append(mse)
        if '→' in exp and ('*' not in exp):
            if int(exp.split('→')[0]) > int(exp.split('→')[1]):
                colors.append('lightcoral')  # Reverse (more→fewer)
            elif int(exp.split('→')[0]) < int(exp.split('→')[1]):
                colors.append('lightblue')   # Forward (fewer→more)
            else:
                colors.append('lightgreen')  # Same size
        else:
            colors.append('orange')  # Forward with *

bars1 = ax1.bar(valid_experiments, valid_mse, color=colors, alpha=0.7, edgecolor='black')
ax1.set_ylabel('Mean Squared Error (MSE)')
ax1.set_title('MSE Comparison: All Cross-Testing Experiments')
ax1.tick_params(axis='x', rotation=45)
for bar, value in zip(bars1, valid_mse):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(valid_mse)*0.01, 
             f'{value:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=8)

# Plot 2: Relative Error Comparison
rel_errors = [
    error_50, error_100,
    error_50_on_100 if 'error_50_on_100' in locals() else 0,
    error_100_on_150 if 'error_100_on_150' in locals() else 0,
    error_50_on_20, error_50_on_30, error_100_on_20, error_100_on_30, error_100_on_50
]

valid_rel_errors = [rel_errors[i] for i, exp in enumerate(experiments) if mse_values_all[i] > 0]

bars2 = ax2.bar(valid_experiments, valid_rel_errors, color=colors, alpha=0.7, edgecolor='black')
ax2.set_ylabel('Relative Error (%)')
ax2.set_title('Relative Error Comparison: All Cross-Testing Experiments')
ax2.tick_params(axis='x', rotation=45)
for bar, value in zip(bars2, valid_rel_errors):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(valid_rel_errors)*0.01, 
             f'{value:.2f}%', ha='center', va='bottom', fontweight='bold', fontsize=8)

# Plot 3: Generalization Performance by Model Size
model_50_tests = ['50→20', '50→30', '50→50']
model_50_mse = [mse_50_on_20, mse_50_on_30, mse_50]
model_100_tests = ['100→20', '100→30', '100→50', '100→100']
model_100_mse = [mse_100_on_20, mse_100_on_30, mse_100_on_50, mse_100]

x_50 = range(len(model_50_tests))
x_100 = [x + 0.35 for x in range(len(model_100_tests))]

bars3a = ax3.bar(x_50, model_50_mse, width=0.35, label='50-agent model', color='skyblue', alpha=0.7)
bars3b = ax3.bar(x_100, model_100_mse, width=0.35, label='100-agent model', color='lightcoral', alpha=0.7)

ax3.set_xlabel('Test Configuration')
ax3.set_ylabel('MSE')
ax3.set_title('Model Generalization: Performance on Different Network Sizes')
ax3.set_xticks([r + 0.175 for r in range(max(len(model_50_tests), len(model_100_tests)))])
ax3.set_xticklabels(['20 agents', '30 agents', '50 agents', '100 agents'][:max(len(model_50_tests), len(model_100_tests))])
ax3.legend()

# Plot 4: Generalization Degradation Analysis
baseline_50 = mse_50  # 50→50
baseline_100 = mse_100  # 100→100

degradation_50 = [(mse_50_on_20 - baseline_50) / baseline_50 * 100,
                  (mse_50_on_30 - baseline_50) / baseline_50 * 100]
degradation_100 = [(mse_100_on_20 - baseline_100) / baseline_100 * 100,
                   (mse_100_on_30 - baseline_100) / baseline_100 * 100,
                   (mse_100_on_50 - baseline_100) / baseline_100 * 100]

test_sizes_50 = [20, 30]
test_sizes_100 = [20, 30, 50]

ax4.plot(test_sizes_50, degradation_50, 'o-', label='50-agent model', linewidth=2, markersize=8)
ax4.plot(test_sizes_100, degradation_100, 's-', label='100-agent model', linewidth=2, markersize=8)
ax4.axhline(y=0, color='black', linestyle='--', alpha=0.5)
ax4.set_xlabel('Test Network Size (agents)')
ax4.set_ylabel('Performance Change from Baseline (%)')
ax4.set_title('Generalization Analysis: Performance Change When Testing on Smaller Networks')
ax4.legend()
ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.suptitle('Comprehensive GNN Cross-Testing Analysis\nU(e_i, e_{-i}) = ln(∑_j X_{ij} * e_j) - c_i * e_i', 
             fontsize=14, y=0.98)
plt.savefig("comprehensive_cross_testing_analysis.png", dpi=300, bbox_inches='tight')
plt.close()

print("\n=== Analysis Complete! ===")
print("All cross-testing experiments finished successfully!")
print("Enhanced visualization saved as 'comprehensive_cross_testing_analysis.png'")