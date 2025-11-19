import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

#%%
import numpy as np
import torch

# Set up matplotlib for remote server
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for remote servers
import matplotlib.pyplot as plt

# Import from our modules
from model import ResourcePoolingGNN
from data_utlis_1 import generate_game_dataset_new, RPIDSDatasetNew
from train_utils import train_model_new, evaluate_model_new, visualize_predictions_new
from BestResponse import BR_dynamics

# Verify matplotlib backend
print(f"Matplotlib backend: {matplotlib.get_backend()}")
if matplotlib.get_backend() != 'Agg':
    print("⚠️  Warning: Backend not set to 'Agg' - plots may not save properly on remote server")
else:
    print("✅ Matplotlib backend correctly set for remote server")

# Set Random Seeds for Reproducibility
np.random.seed(42)
torch.manual_seed(42)

# Parameters
num_samples_20 = 1000
num_samples_30 = 400

# Split ratios
train_ratio = 0.7
val_ratio = 0.15

print("=== Training GNN for New Utility Function ===")
print("Utility: U(e_i, e_{-i}) = ln(∑_j X_{ij} * e_j) - c_i * e_i")

# Generate data for 20 agents
print("\nGenerating data for 20 agents...")
dataset_20 = generate_game_dataset_new(num_samples=num_samples_20, agent_count=20)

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

# Train and Evaluate Model for 20 Agents
print("\n=== Training Model for 20 Agents ===")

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
    batch_size=64
)

# Evaluate model on test set
print("Evaluating model for 20 agents...")
error_20, predictions_20, targets_20 = evaluate_model_new(model_20, test_dataset_20, device)

# Visualize predictions (but don't show plots on remote server)
print("Generating prediction visualizations for 20 agents...")
visualize_predictions_new(model_20, test_games_20, num_samples=3, device=device)

# Generate and train for 30 agents
print("\n=== Training Model for 30 Agents ===")
print("Generating data for 30 agents...")
dataset_30 = generate_game_dataset_new(num_samples=num_samples_30, agent_count=30)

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

# Evaluate model on test set
print("Evaluating model for 30 agents...")
error_30, predictions_30, targets_30 = evaluate_model_new(model_30, test_dataset_30, device)

# Visualize predictions (but don't show plots on remote server)
print("Generating prediction visualizations for 30 agents...")
visualize_predictions_new(model_30, test_games_30, num_samples=3, device=device)

print("\n=== Training Complete! ===")
print(f"20-agent model - Test Error: {error_20:.2f}%")
print(f"30-agent model - Test Error: {error_30:.2f}%")

#%%

print("\n=== Creating Performance Summary Plot ===")

# Create a simple performance comparison plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Plot 1: MSE Comparison
models = ['20 Agents', '30 Agents']
# Calculate actual MSE from the evaluation results
mse_20 = np.mean((predictions_20 - targets_20) ** 2)
mse_30 = np.mean((predictions_30 - targets_30) ** 2)
mse_values = [mse_20, mse_30]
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
rel_errors = [error_20, error_30]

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

# Save the plot (no plt.show() for remote server)
plt.savefig("performance_comparison_20_30_agents.png", dpi=300, bbox_inches='tight')
plt.close()  # Close the figure to free memory
print("📊 Performance comparison plot saved as 'performance_comparison_20_30_agents.png'")

#%%
print("\n=== 🔍 COMPREHENSIVE SENSITIVITY ANALYSIS ===")
print("Testing both COST and EDGE weight sensitivities")

# Import both cost and edge sensitivity functions
from clean_sensitivity_analysis import run_sensitivity_analysis_on_games_quiet
from edge_sensitivity_analysis import run_edge_sensitivity_analysis_on_games

print("🔍 Quick sanity check with sample game...")

# Quick test with a single sample game
if len(test_games_20) > 0:
    sample_game = test_games_20[0]
    X = torch.tensor(sample_game['A'], dtype=torch.float)
    c = torch.tensor(sample_game['c'], dtype=torch.float).reshape(-1, 1)
    
    print(f"Testing sample game: {len(c)} agents, {torch.sum(X > 0)} edges")
    
    # Quick cost sensitivity test
    j = 0  # Test sensitivity w.r.t. first cost parameter
    epsilon = 1e-5
    
    try:
        c_forward = c.clone()
        c_forward[j, 0] += epsilon
        e_forward = BR_dynamics(X, c_forward)
        
        c_backward = c.clone()
        c_backward[j, 0] -= epsilon
        e_backward = BR_dynamics(X, c_backward)
        
        sensitivity = (e_forward - e_backward) / (2 * epsilon)
        max_sens = torch.max(torch.abs(sensitivity))
        
        print(f"✅ Sample cost sensitivity max magnitude: {max_sens:.3f}")
        
        if max_sens < 20:
            print(f"🎉 Cost sensitivities look reasonable!")
        else:
            print(f"⚠️  Large cost sensitivity values detected")
            
    except Exception as e:
        print(f"❌ Error in cost sensitivity test: {e}")

print(f"\n{'='*70}")
print("🔍 PART 1: COST SENSITIVITY ANALYSIS")
print(f"{'='*70}")

# Run cost sensitivity analysis on both models (quietly)
cost_results_20 = None
cost_results_30 = None

try:
    cost_results_20 = run_sensitivity_analysis_on_games_quiet(
        model=model_20,
        test_games=test_games_20,
        device=device,
        num_games=len(test_games_20)
    )
except Exception as e:
    print(f"❌ Error in 20-agent cost sensitivity analysis: {e}")

try:
    cost_results_30 = run_sensitivity_analysis_on_games_quiet(
        model=model_30,
        test_games=test_games_30,
        device=device,
        num_games=len(test_games_30)
    )
except Exception as e:
    print(f"❌ Error in 30-agent cost sensitivity analysis: {e}")

print(f"\n{'='*70}")
print("🔍 PART 2: EDGE WEIGHT SENSITIVITY ANALYSIS")
print(f"{'='*70}")

# Run edge sensitivity analysis (fewer games due to computational cost)
print("⚠️  Edge analysis is computationally intensive - using fewer games")

edge_results_20 = None
edge_results_30 = None

try:
    edge_results_20 = run_edge_sensitivity_analysis_on_games(
        model=model_20,
        test_games=test_games_20,
        device=device,
        num_games=3  # Start with 3 games
    )
except Exception as e:
    print(f"❌ Error in 20-agent edge sensitivity analysis: {e}")

try:
    edge_results_30 = run_edge_sensitivity_analysis_on_games(
        model=model_30,
        test_games=test_games_30,
        device=device,
        num_games=3  # Start with 3 games
    )
except Exception as e:
    print(f"❌ Error in 30-agent edge sensitivity analysis: {e}")

print(f"\n{'='*70}")
print("🎯 COMPREHENSIVE SENSITIVITY RESULTS SUMMARY")
print(f"{'='*70}")

# Cost sensitivity summary
if cost_results_20 and cost_results_30:
    print(f"\n📊 COST SENSITIVITY RESULTS:")
    print(f"   20-agent model: Correlation = {cost_results_20['avg_correlation']:.4f}, MSE = {cost_results_20['avg_mse']:.6f}")
    print(f"   30-agent model: Correlation = {cost_results_30['avg_correlation']:.4f}, MSE = {cost_results_30['avg_mse']:.6f}")
    
    # Cost sensitivity assessment
    cost_corr_20 = cost_results_20['avg_correlation']
    cost_corr_30 = cost_results_30['avg_correlation']
    
    if cost_corr_20 > 0.5 and cost_corr_30 > 0.5:
        print("   ✅ Both models show good COST sensitivity learning!")
    else:
        print("   ⚠️  Moderate COST sensitivity learning")
else:
    print("❌ Cost sensitivity analysis incomplete")

# Edge sensitivity summary
if edge_results_20 and edge_results_30:
    print(f"\n📊 EDGE SENSITIVITY RESULTS:")
    print(f"   20-agent model: Correlation = {edge_results_20['avg_correlation']:.4f}, MSE = {edge_results_20['avg_mse']:.6f}")
    print(f"   30-agent model: Correlation = {edge_results_30['avg_correlation']:.4f}, MSE = {edge_results_30['avg_mse']:.6f}")
    
    # Edge sensitivity assessment
    edge_corr_20 = edge_results_20['avg_correlation']
    edge_corr_30 = edge_results_30['avg_correlation']
    
    if edge_corr_20 > 0.5 and edge_corr_30 > 0.5:
        print("   ✅ Both models show good EDGE sensitivity learning!")
    else:
        print("   ⚠️  Moderate EDGE sensitivity learning")
        
    print(f"   📈 Total edges analyzed: {edge_results_20['total_edges']} + {edge_results_30['total_edges']}")
else:
    print("❌ Edge sensitivity analysis incomplete")

# Comparative analysis
print(f"\n{'='*70}")
print("🔬 COST vs EDGE SENSITIVITY COMPARISON")
print(f"{'='*70}")

if cost_results_20 and edge_results_20:
    print(f"\n20-agent model comparison:")
    print(f"   Cost sensitivity correlation:  {cost_results_20['avg_correlation']:.4f}")
    print(f"   Edge sensitivity correlation:  {edge_results_20['avg_correlation']:.4f}")
    
    if cost_results_20['avg_correlation'] > edge_results_20['avg_correlation']:
        print("   → GNN learns COST sensitivities better than EDGE sensitivities")
    else:
        print("   → GNN learns EDGE sensitivities better than COST sensitivities")

if cost_results_30 and edge_results_30:
    print(f"\n30-agent model comparison:")
    print(f"   Cost sensitivity correlation:  {cost_results_30['avg_correlation']:.4f}")
    print(f"   Edge sensitivity correlation:  {edge_results_30['avg_correlation']:.4f}")
    
    if cost_results_30['avg_correlation'] > edge_results_30['avg_correlation']:
        print("   → GNN learns COST sensitivities better than EDGE sensitivities")
    else:
        print("   → GNN learns EDGE sensitivities better than COST sensitivities")

print(f"\n🔬 Key Insights:")
print(f"   📍 Cost sensitivities: How changing agent costs (c_i) affects all agents' efforts")
print(f"   📍 Edge sensitivities: How changing network connections (X_ij) affects all agents' efforts")
print(f"   📍 Both reveal different aspects of how GNN captures game theory relationships")

# Store results for plotting (backward compatibility)
sensitivity_results_20 = cost_results_20  
sensitivity_results_30 = cost_results_30

print(f"\n{'='*70}")
print("🎉 COMPREHENSIVE SENSITIVITY ANALYSIS COMPLETE!")
print(f"{'='*70}")

# %%
print("\n=== 📊 CREATING COMPREHENSIVE SENSITIVITY PLOTS ===")

# Check if we have both cost and edge results
have_cost_results = cost_results_20 and cost_results_30
have_edge_results = edge_results_20 and edge_results_30

if have_cost_results:
    print("✅ Cost sensitivity results available")
else:
    print("❌ Cost sensitivity results not available")

if have_edge_results:
    print("✅ Edge sensitivity results available")
else:
    print("❌ Edge sensitivity results not available")

if have_cost_results or have_edge_results:
    
    # Create comprehensive comparison plot
    if have_cost_results and have_edge_results:
        # Both cost and edge results - create 2x2 plot
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    elif have_cost_results:
        # Only cost results - create 1x2 plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    else:
        # Only edge results - create 1x2 plot  
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    models = ['20 Agents', '30 Agents']
    
    if have_cost_results:
        # Plot 1: Cost Sensitivity MSE
        cost_mse_values = [
            cost_results_20.get('avg_mse', 0),
            cost_results_30.get('avg_mse', 0)
        ]
        
        bars1 = ax1.bar(models, cost_mse_values, color=['skyblue', 'lightcoral'], alpha=0.7, edgecolor='black')
        ax1.set_ylabel('Mean Squared Error')
        ax1.set_title('Cost Sensitivity - MSE')
        
        for bar, value in zip(bars1, cost_mse_values):
            if max(cost_mse_values) > 0:
                ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(cost_mse_values)*0.02, 
                        f'{value:.4f}', ha='center', va='bottom', fontweight='bold')
        
        # Plot 2: Cost Sensitivity Correlation
        cost_corr_values = [
            cost_results_20.get('avg_correlation', 0),
            cost_results_30.get('avg_correlation', 0)
        ]
        
        bars2 = ax2.bar(models, cost_corr_values, color=['skyblue', 'lightcoral'], alpha=0.7, edgecolor='black')
        ax2.set_ylabel('Correlation')
        ax2.set_title('Cost Sensitivity - Correlation')
        ax2.set_ylim(0, 1.0)
        ax2.axhline(y=0.8, color='green', linestyle='--', alpha=0.5, label='Good (0.8)')
        ax2.axhline(y=0.5, color='orange', linestyle='--', alpha=0.5, label='Moderate (0.5)')
        
        for bar, value in zip(bars2, cost_corr_values):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
                    f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
        
        ax2.legend()
    
    if have_edge_results and have_cost_results:
        # Plot 3: Edge Sensitivity MSE
        edge_mse_values = [
            edge_results_20.get('avg_mse', 0),
            edge_results_30.get('avg_mse', 0)
        ]
        
        bars3 = ax3.bar(models, edge_mse_values, color=['lightgreen', 'orange'], alpha=0.7, edgecolor='black')
        ax3.set_ylabel('Mean Squared Error')
        ax3.set_title('Edge Sensitivity - MSE')
        
        for bar, value in zip(bars3, edge_mse_values):
            if max(edge_mse_values) > 0:
                ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(edge_mse_values)*0.02, 
                        f'{value:.4f}', ha='center', va='bottom', fontweight='bold')
        
        # Plot 4: Edge Sensitivity Correlation
        edge_corr_values = [
            edge_results_20.get('avg_correlation', 0),
            edge_results_30.get('avg_correlation', 0)
        ]
        
        bars4 = ax4.bar(models, edge_corr_values, color=['lightgreen', 'orange'], alpha=0.7, edgecolor='black')
        ax4.set_ylabel('Correlation')
        ax4.set_title('Edge Sensitivity - Correlation')
        ax4.set_ylim(0, 1.0)
        ax4.axhline(y=0.8, color='green', linestyle='--', alpha=0.5, label='Good (0.8)')
        ax4.axhline(y=0.5, color='orange', linestyle='--', alpha=0.5, label='Moderate (0.5)')
        
        for bar, value in zip(bars4, edge_corr_values):
            ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
                    f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
        
        ax4.legend()
        
        plt.suptitle('Cost vs Edge Sensitivity Analysis Results', fontsize=16, fontweight='bold', y=0.98)
    
    elif have_edge_results:
        # Only edge results available
        edge_mse_values = [edge_results_20.get('avg_mse', 0), edge_results_30.get('avg_mse', 0)]
        edge_corr_values = [edge_results_20.get('avg_correlation', 0), edge_results_30.get('avg_correlation', 0)]
        
        bars1 = ax1.bar(models, edge_mse_values, color=['lightgreen', 'orange'], alpha=0.7, edgecolor='black')
        ax1.set_ylabel('Mean Squared Error')
        ax1.set_title('Edge Sensitivity - MSE')
        
        bars2 = ax2.bar(models, edge_corr_values, color=['lightgreen', 'orange'], alpha=0.7, edgecolor='black')
        ax2.set_ylabel('Correlation')
        ax2.set_title('Edge Sensitivity - Correlation')
        ax2.set_ylim(0, 1.0)
        
        plt.suptitle('Edge Sensitivity Analysis Results', fontsize=16, fontweight='bold', y=1.02)
    
    else:
        # Only cost results (handled above in the have_cost_results case)
        plt.suptitle('Cost Sensitivity Analysis Results', fontsize=16, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    
    # Save the comprehensive plot
    plt.savefig("comprehensive_sensitivity_results.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("📊 Comprehensive sensitivity plot saved as 'comprehensive_sensitivity_results.png'")
    
    # Create side-by-side comparison plot if we have both types
    if have_cost_results and have_edge_results:
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
        
        x = np.arange(len(models))
        width = 0.35
        
        cost_correlations = [cost_results_20['avg_correlation'], cost_results_30['avg_correlation']]
        edge_correlations = [edge_results_20['avg_correlation'], edge_results_30['avg_correlation']]
        
        bars1 = ax.bar(x - width/2, cost_correlations, width, label='Cost Sensitivity', color='skyblue', alpha=0.7)
        bars2 = ax.bar(x + width/2, edge_correlations, width, label='Edge Sensitivity', color='lightgreen', alpha=0.7)
        
        ax.set_ylabel('Correlation')
        ax.set_title('Cost vs Edge Sensitivity Correlation Comparison')
        ax.set_xticks(x)
        ax.set_xticklabels(models)
        ax.legend()
        ax.set_ylim(0, 1.0)
        
        # Add value labels
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{height:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # Add reference lines
        ax.axhline(y=0.8, color='green', linestyle='--', alpha=0.5, label='Good (0.8)')
        ax.axhline(y=0.5, color='orange', linestyle='--', alpha=0.5, label='Moderate (0.5)')
        
        plt.tight_layout()
        plt.savefig("cost_vs_edge_sensitivity_comparison.png", dpi=300, bbox_inches='tight')
        plt.close()
        print("📊 Cost vs Edge comparison plot saved as 'cost_vs_edge_sensitivity_comparison.png'")

else:
    print("⚠️ No sensitivity results available for plotting")

print("\n=== 🎉 ALL ANALYSIS AND PLOTTING COMPLETE! ===")
print("Generated files:")
print("📊 performance_comparison_20_30_agents.png")
if have_cost_results or have_edge_results:
    print("📊 comprehensive_sensitivity_results.png")
if have_cost_results and have_edge_results:
    print("📊 cost_vs_edge_sensitivity_comparison.png")
print("📊 training_curves.png (from training)")
print("📊 prediction_visualization_game_*.png (from visualizations)")
print("\nDownload these PNG files to view the comprehensive results!")

# %%