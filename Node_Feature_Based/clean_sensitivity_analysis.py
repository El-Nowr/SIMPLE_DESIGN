"""
Clean Sensitivity Analysis - Compares GNN vs True Best Response Sensitivities
This file combines the best parts and creates a working sensitivity analysis.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from torch_geometric.data import Data

# Import the best response dynamics (use the basic one that definitely works)
from BestResponse import BR_dynamics

# Replace the compute_true_sensitivities_robust function in clean_sensitivity_analysis.py with this version

def compute_true_sensitivities_robust(X, c, num_perturbations=5, epsilon_base=1e-5, show_progress=False):
    """
    Compute true sensitivities using multiple perturbations and averaging
    
    Args:
        X: Dependency matrix [n, n] 
        c: Cost parameters [n, 1]
        num_perturbations: Number of perturbations for averaging
        epsilon_base: Base epsilon for finite differences
        show_progress: Whether to show progress for cost parameters
    
    Returns:
        cost_sensitivities: [n, n] matrix of de_i/dc_j
    """
    n = c.shape[0]
    cost_sensitivities = torch.zeros((n, n))
    
    if show_progress:
        print(f"Computing true sensitivities: {n} cost parameters")
    
    # For each cost parameter c_j
    for j in range(n):
        sensitivities_runs = []
        
        # Multiple perturbations for stability
        for run in range(num_perturbations):
            # Randomize epsilon slightly for robustness
            epsilon = epsilon_base * (0.8 + 0.4 * torch.rand(1).item())
            
            # Forward perturbation
            c_forward = c.clone()
            c_forward[j, 0] += epsilon
            e_forward = BR_dynamics(X, c_forward)
            
            # Backward perturbation
            c_backward = c.clone()
            c_backward[j, 0] -= epsilon
            e_backward = BR_dynamics(X, c_backward)
            
            # Central difference: de/dc_j for all agents
            sensitivity = (e_forward - e_backward) / (2 * epsilon)
            sensitivities_runs.append(sensitivity.squeeze())
        
        # Average across runs and store
        avg_sensitivity = torch.stack(sensitivities_runs).mean(dim=0)
        cost_sensitivities[:, j] = avg_sensitivity
        
        # Show progress for cost parameters
        if show_progress and (j + 1) % max(1, n // 5) == 0:
            progress_pct = int(((j + 1) / n) * 100)
            print(f"   Cost sensitivity progress: {progress_pct}% ({j + 1}/{n} parameters)")
    
    return cost_sensitivities

def compute_gnn_sensitivities(model, game_data, device='cuda'):
    """
    Compute GNN sensitivities for a single game instance
    
    Args:
        model: Trained GNN model
        game_data: Game dictionary with 'A', 'c', 'data' keys
        device: Device to run on
    
    Returns:
        gnn_cost_sensitivities: [n_agents, n_agents] 
    """
    model.eval()
    
    # Prepare data - game_data should have the PyTorch Geometric data
    if hasattr(game_data, 'data'):
        data = game_data['data'].clone().to(device)
    else:
        # If it's a raw game dict, create the data object
        n = len(game_data['c'])
        node_features = torch.tensor(game_data['c'], dtype=torch.float).reshape(-1, 1)
        A = torch.tensor(game_data['A'], dtype=torch.float)
        edge_index = torch.nonzero(A, as_tuple=False).t()
        edge_attr = torch.ones((edge_index.shape[1], 1), dtype=torch.float)
        data = Data(x=node_features, edge_index=edge_index, edge_attr=edge_attr).to(device)
    
    # Enable gradients for node features (costs)
    data.x.requires_grad_(True)
    
    # Forward pass
    predictions = model(data.x, data.edge_index, data.edge_attr)
    
    n_agents = predictions.shape[0]
    gnn_cost_sensitivities = torch.zeros((n_agents, n_agents))
    
    # Compute gradients for each agent's output
    for agent_idx in range(n_agents):
        # Clear gradients
        model.zero_grad()
        if data.x.grad is not None:
            data.x.grad.zero_()
        
        # Backward pass for this agent's output
        predictions[agent_idx].backward(retain_graph=True)
        
        # Store node feature gradients (cost sensitivities)
        if data.x.grad is not None:
            # data.x.grad is [n_agents, 1] since node features are just costs
            for j in range(n_agents):
                gnn_cost_sensitivities[agent_idx, j] = data.x.grad[j, 0].cpu().detach()
    
    return gnn_cost_sensitivities

def compare_sensitivities(true_sens, gnn_sens, game_idx=0):
    """
    Compare true vs GNN sensitivities and compute metrics
    
    Args:
        true_sens: [n, n] true sensitivity matrix
        gnn_sens: [n, n] GNN sensitivity matrix  
        game_idx: Game index for logging
    
    Returns:
        comparison_results: Dictionary with metrics
    """
    # Compute comparison metrics
    mse = torch.mean((true_sens - gnn_sens)**2).item()
    mae = torch.mean(torch.abs(true_sens - gnn_sens)).item()
    
    # Correlation (flatten and compute)
    true_flat = true_sens.flatten()
    gnn_flat = gnn_sens.flatten()
    correlation = torch.corrcoef(torch.stack([true_flat, gnn_flat]))[0,1].item()
    
    # Max difference
    max_diff = torch.max(torch.abs(true_sens - gnn_sens)).item()
    
    print(f"\n🎯 Game {game_idx} Sensitivity Comparison:")
    print(f"   MSE: {mse:.6f}")
    print(f"   MAE: {mae:.6f}")
    print(f"   Correlation: {correlation:.4f}")
    print(f"   Max Difference: {max_diff:.6f}")
    
    # Element-wise comparison (show a few examples)
    n = true_sens.shape[0]
    print(f"\n   Sample Sensitivities:")
    for i in range(min(3, n)):
        for j in range(min(3, n)):
            true_val = true_sens[i, j].item()
            gnn_val = gnn_sens[i, j].item()
            diff = abs(true_val - gnn_val)
            print(f"   dE{i}/dc{j}: True={true_val:8.4f}, GNN={gnn_val:8.4f}, |Diff|={diff:8.4f}")
    
    return {
        'mse': mse,
        'mae': mae, 
        'correlation': correlation,
        'max_diff': max_diff,
        'true_sens': true_sens,
        'gnn_sens': gnn_sens
    }

# def run_sensitivity_analysis_on_games(model, test_games, device='cuda', num_games=5):
#     """
#     Main function to run sensitivity analysis on multiple games
    
#     Args:
#         model: Trained GNN model
#         test_games: List of game dictionaries
#         device: Device to run on
#         num_games: Number of games to analyze
    
#     Returns:
#         results: Dictionary with aggregated results
#     """
#     print("🔍 Running Sensitivity Analysis")
#     print("=" * 50)
    
#     model.eval()
#     device = torch.device(device) if isinstance(device, str) else device
    
#     num_games = min(num_games, len(test_games))
#     print(f"Analyzing {num_games} games...")
    
#     all_results = []
    
#     for game_idx in range(num_games):
#         print(f"\n📊 Processing game {game_idx + 1}/{num_games}")
        
#         game = test_games[game_idx]
        
#         try:
#             # Extract game parameters
#             A = torch.tensor(game['A'], dtype=torch.float)
#             c = torch.tensor(game['c'], dtype=torch.float).reshape(-1, 1)
            
#             print(f"   Game size: {len(c)} agents")
            
#             # Compute true sensitivities using robust method
#             true_sens = compute_true_sensitivities_robust(A, c, num_perturbations=3)
            
#             # Compute GNN sensitivities
#             gnn_sens = compute_gnn_sensitivities(model, game, device)
            
#             # Compare them
#             comparison = compare_sensitivities(true_sens, gnn_sens, game_idx)
#             all_results.append(comparison)
            
#         except Exception as e:
#             print(f"   ❌ Error processing game {game_idx}: {e}")
#             continue
    
#     if not all_results:
#         print("❌ No games processed successfully!")
#         return None
    
#     # Aggregate results
#     avg_mse = np.mean([r['mse'] for r in all_results])
#     avg_mae = np.mean([r['mae'] for r in all_results])
#     avg_corr = np.mean([r['correlation'] for r in all_results])
#     avg_max_diff = np.mean([r['max_diff'] for r in all_results])
    
#     print(f"\n{'='*50}")
#     print(f"📊 AGGREGATE RESULTS ({len(all_results)} games)")
#     print(f"{'='*50}")
#     print(f"Average MSE: {avg_mse:.6f}")
#     print(f"Average MAE: {avg_mae:.6f}")
#     print(f"Average Correlation: {avg_corr:.4f}")
#     print(f"Average Max Difference: {avg_max_diff:.6f}")
    
#     # Interpretation
#     if avg_corr > 0.8:
#         print(f"✅ HIGH CORRELATION: GNN learned sensitivity patterns well!")
#     elif avg_corr > 0.5:
#         print(f"⚠️  MODERATE CORRELATION: GNN partially learned sensitivities")
#     else:
#         print(f"❌ LOW CORRELATION: GNN did not learn sensitivity patterns")
    
#     return {
#         'avg_mse': avg_mse,
#         'avg_mae': avg_mae,
#         'avg_correlation': avg_corr,
#         'avg_max_diff': avg_max_diff,
#         'num_games': len(all_results),
#         'individual_results': all_results
#     }
# Replace the run_sensitivity_analysis_on_games_quiet function in clean_sensitivity_analysis.py

def run_sensitivity_analysis_on_games_quiet(model, test_games, device='cuda', num_games=None):
    """
    Quiet version with compact progress tracking
    
    Args:
        model: Trained GNN model
        test_games: List of game dictionaries
        device: Device to run on
        num_games: Number of games to analyze (None = all games)
    
    Returns:
        results: Dictionary with aggregated results
    """
    model.eval()
    device = torch.device(device) if isinstance(device, str) else device
    
    if num_games is None:
        num_games = len(test_games)
    else:
        num_games = min(num_games, len(test_games))
    
    print(f"🔍 Running Cost Sensitivity Analysis on {num_games} games...")
    
    all_results = []
    progress_checkpoints = [int(num_games * p) for p in [0.2, 0.4, 0.6, 0.8, 1.0]]
    
    for game_idx in range(num_games):
        game = test_games[game_idx]
        
        try:
            # Extract game parameters
            A = torch.tensor(game['A'], dtype=torch.float)
            c = torch.tensor(game['c'], dtype=torch.float).reshape(-1, 1)
            
            # Show which game we're processing at checkpoints
            if (game_idx + 1) in progress_checkpoints:
                progress_pct = int(((game_idx + 1) / num_games) * 100)
                print(f"   📊 Game {game_idx + 1}/{num_games} ({progress_pct}%): {len(c)} agents, {torch.sum(A > 0)} edges")
            
            # Compute true sensitivities (no extra progress messages)
            true_sens = compute_true_sensitivities_robust(A, c, num_perturbations=3, show_progress=False)
            
            # Compute GNN sensitivities (quietly)  
            gnn_sens = compute_gnn_sensitivities(model, game, device)
            
            # Compare them (quietly)
            mse = torch.mean((true_sens - gnn_sens)**2).item()
            mae = torch.mean(torch.abs(true_sens - gnn_sens)).item()
            
            # Correlation
            true_flat = true_sens.flatten()
            gnn_flat = gnn_sens.flatten()
            correlation = torch.corrcoef(torch.stack([true_flat, gnn_flat]))[0,1].item()
            
            # Max difference
            max_diff = torch.max(torch.abs(true_sens - gnn_sens)).item()
            
            comparison = {
                'mse': mse,
                'mae': mae, 
                'correlation': correlation,
                'max_diff': max_diff
            }
            
            all_results.append(comparison)
            
        except Exception as e:
            # Show errors at checkpoints
            if (game_idx + 1) in progress_checkpoints:
                print(f"   ❌ Error in game {game_idx + 1}: {str(e)[:50]}...")
            continue
    
    if not all_results:
        print("❌ No games processed successfully!")
        return None
    
    # Aggregate results
    avg_mse = np.mean([r['mse'] for r in all_results])
    avg_mae = np.mean([r['mae'] for r in all_results])
    avg_corr = np.mean([r['correlation'] for r in all_results])
    avg_max_diff = np.mean([r['max_diff'] for r in all_results])
    
    print(f"\n{'='*50}")
    print(f"📊 COST SENSITIVITY RESULTS ({len(all_results)}/{num_games} games successful)")
    print(f"{'='*50}")
    print(f"Average MSE: {avg_mse:.6f}")
    print(f"Average MAE: {avg_mae:.6f}")
    print(f"Average Correlation: {avg_corr:.4f}")
    print(f"Average Max Difference: {avg_max_diff:.6f}")
    
    # Interpretation
    if avg_corr > 0.8:
        print(f"✅ HIGH CORRELATION: GNN learned cost sensitivity patterns well!")
    elif avg_corr > 0.5:
        print(f"⚠️  MODERATE CORRELATION: GNN partially learned cost sensitivities")
    else:
        print(f"❌ LOW CORRELATION: GNN did not learn cost sensitivity patterns")
    
    return {
        'avg_mse': avg_mse,
        'avg_mae': avg_mae,
        'avg_correlation': avg_corr,
        'avg_max_diff': avg_max_diff,
        'num_games': len(all_results),
        'individual_results': all_results
    }
# Simple wrapper function that matches your current usage
def run_full_sensitivity_analysis(model, test_games, device='cuda'):
    """
    Simple wrapper for the main sensitivity analysis function
    This matches the function name you're trying to import
    """
    return run_sensitivity_analysis_on_games(model, test_games, device, num_games=5)
# Add this function to the END of your clean_sensitivity_analysis.py file

def run_sensitivity_analysis_on_games_quiet(model, test_games, device='cuda', num_games=None):
    """
    Quiet version of run_sensitivity_analysis_on_games - only shows progress and final results
    
    Args:
        model: Trained GNN model
        test_games: List of game dictionaries
        device: Device to run on
        num_games: Number of games to analyze (None = all games)
    
    Returns:
        results: Dictionary with aggregated results
    """
    model.eval()
    device = torch.device(device) if isinstance(device, str) else device
    
    if num_games is None:
        num_games = len(test_games)
    else:
        num_games = min(num_games, len(test_games))
    
    print(f"🔍 Running Cost Sensitivity Analysis on {num_games} games...")
    
    all_results = []
    progress_checkpoints = [int(num_games * p) for p in [0.2, 0.4, 0.6, 0.8, 1.0]]
    
    for game_idx in range(num_games):
        game = test_games[game_idx]
        
        try:
            # Extract game parameters
            A = torch.tensor(game['A'], dtype=torch.float)
            c = torch.tensor(game['c'], dtype=torch.float).reshape(-1, 1)
            
            # Compute true sensitivities using existing function (quietly)
            true_sens = compute_true_sensitivities_robust(A, c, num_perturbations=3)
            
            # Compute GNN sensitivities (quietly)  
            gnn_sens = compute_gnn_sensitivities(model, game, device)
            
            # Compare them (quietly) - reuse existing logic but without printing
            mse = torch.mean((true_sens - gnn_sens)**2).item()
            mae = torch.mean(torch.abs(true_sens - gnn_sens)).item()
            
            # Correlation
            true_flat = true_sens.flatten()
            gnn_flat = gnn_sens.flatten()
            correlation = torch.corrcoef(torch.stack([true_flat, gnn_flat]))[0,1].item()
            
            # Max difference
            max_diff = torch.max(torch.abs(true_sens - gnn_sens)).item()
            
            comparison = {
                'mse': mse,
                'mae': mae, 
                'correlation': correlation,
                'max_diff': max_diff
            }
            
            all_results.append(comparison)
            
        except Exception as e:
            # Silently continue on errors
            continue
        
        # Show progress at checkpoints only
        if (game_idx + 1) in progress_checkpoints:
            progress_pct = int(((game_idx + 1) / num_games) * 100)
            print(f"   Progress: {progress_pct}% ({game_idx + 1}/{num_games} games)")
    
    if not all_results:
        print("❌ No games processed successfully!")
        return None
    
    # Aggregate results
    avg_mse = np.mean([r['mse'] for r in all_results])
    avg_mae = np.mean([r['mae'] for r in all_results])
    avg_corr = np.mean([r['correlation'] for r in all_results])
    avg_max_diff = np.mean([r['max_diff'] for r in all_results])
    
    print(f"\n{'='*50}")
    print(f"📊 COST SENSITIVITY RESULTS ({len(all_results)} games)")
    print(f"{'='*50}")
    print(f"Average MSE: {avg_mse:.6f}")
    print(f"Average MAE: {avg_mae:.6f}")
    print(f"Average Correlation: {avg_corr:.4f}")
    print(f"Average Max Difference: {avg_max_diff:.6f}")
    
    # Interpretation
    if avg_corr > 0.8:
        print(f"✅ HIGH CORRELATION: GNN learned cost sensitivity patterns well!")
    elif avg_corr > 0.5:
        print(f"⚠️  MODERATE CORRELATION: GNN partially learned cost sensitivities")
    else:
        print(f"❌ LOW CORRELATION: GNN did not learn cost sensitivity patterns")
    
    return {
        'avg_mse': avg_mse,
        'avg_mae': avg_mae,
        'avg_correlation': avg_corr,
        'avg_max_diff': avg_max_diff,
        'num_games': len(all_results),
        'individual_results': all_results
    }
# Example usage and testing
if __name__ == "__main__":
    print("🧪 Testing Sensitivity Analysis...")
    
    # This would test the functions if run directly
    # You can add test code here if needed
    pass