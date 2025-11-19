"""
Edge Weight Sensitivity Analysis - Compares GNN vs True Best Response Edge Sensitivities
This file focuses specifically on sensitivities with respect to edge weights (adjacency matrix entries).
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from torch_geometric.data import Data

# Import the best response dynamics (use the basic one that definitely works)
from BestResponse import BR_dynamics
"""
Debug Edge Sensitivity Analysis - Let's understand what's happening
Add this to your edge_sensitivity_analysis.py file
"""

def debug_edge_sensitivity_single_game(model, game, device='cuda'):
    """
    Debug edge sensitivity for a single game to understand what's happening
    """
    print("🔍 DEBUGGING EDGE SENSITIVITY FOR SINGLE GAME")
    print("=" * 60)
    
    # Extract game parameters
    A = torch.tensor(game['A'], dtype=torch.float)
    c = torch.tensor(game['c'], dtype=torch.float).reshape(-1, 1)
    n = len(c)
    
    print(f"Game size: {n} agents")
    print(f"Adjacency matrix shape: {A.shape}")
    print(f"Number of non-zero edges: {torch.sum(A > 0)}")
    print(f"Adjacency matrix range: [{A.min():.4f}, {A.max():.4f}]")
    print(f"Cost range: [{c.min():.4f}, {c.max():.4f}]")
    
    # Show sample of adjacency matrix
    print(f"\nSample adjacency matrix (first 5x5):")
    print(A[:5, :5])
    
    # Prepare PyTorch Geometric data
    if hasattr(game, 'data'):
        data = game['data'].clone().to(device)
    else:
        node_features = torch.tensor(game['c'], dtype=torch.float).reshape(-1, 1)
        A_tensor = torch.tensor(game['A'], dtype=torch.float)
        edge_index = torch.nonzero(A_tensor, as_tuple=False).t()
        edge_attr = A_tensor[edge_index[0], edge_index[1]].unsqueeze(-1)
        data = Data(x=node_features, edge_index=edge_index, edge_attr=edge_attr).to(device)
    
    print(f"\nPyTorch Geometric data:")
    print(f"  Node features shape: {data.x.shape}")
    print(f"  Edge index shape: {data.edge_index.shape}")
    print(f"  Edge attr shape: {data.edge_attr.shape}")
    print(f"  Edge attr range: [{data.edge_attr.min():.4f}, {data.edge_attr.max():.4f}]")
    
    # Show mapping between edge_index and adjacency matrix
    print(f"\nEdge Index to Adjacency Matrix Mapping (first 10 edges):")
    print("Edge_idx | (i,j) | edge_attr | A[i,j]")
    print("-" * 40)
    for edge_idx in range(min(10, data.edge_attr.shape[0])):
        i = data.edge_index[0, edge_idx].item()
        j = data.edge_index[1, edge_idx].item()
        edge_val = data.edge_attr[edge_idx, 0].item()
        adj_val = A[i, j].item()
        print(f"{edge_idx:8} | ({i},{j}) | {edge_val:9.4f} | {adj_val:6.4f}")
    
    # Test GNN forward pass
    model.eval()
    data.edge_attr.requires_grad_(True)
    
    predictions = model(data.x, data.edge_index, data.edge_attr)
    print(f"\nGNN predictions shape: {predictions.shape}")
    print(f"GNN predictions range: [{predictions.min():.4f}, {predictions.max():.4f}]")
    print(f"Sample predictions (first 5): {predictions[:5].squeeze()}")
    
    # Test gradient computation for one agent
    model.zero_grad()
    if data.edge_attr.grad is not None:
        data.edge_attr.grad.zero_()
    
    # Backward pass for first agent
    predictions[0].backward(retain_graph=True)
    
    if data.edge_attr.grad is not None:
        print(f"\nGradient computation successful!")
        print(f"Edge gradients shape: {data.edge_attr.grad.shape}")
        print(f"Edge gradients range: [{data.edge_attr.grad.min():.6f}, {data.edge_attr.grad.max():.6f}]")
        print(f"Non-zero gradients: {torch.sum(torch.abs(data.edge_attr.grad) > 1e-10)}/{data.edge_attr.grad.shape[0]}")
        print(f"Sample gradients (first 10): {data.edge_attr.grad[:10].squeeze()}")
        
        # Check if gradients are too small
        grad_magnitudes = torch.abs(data.edge_attr.grad.squeeze())
        print(f"\nGradient magnitude statistics:")
        print(f"  Mean: {grad_magnitudes.mean():.8f}")
        print(f"  Std:  {grad_magnitudes.std():.8f}")
        print(f"  Max:  {grad_magnitudes.max():.8f}")
        print(f"  Min:  {grad_magnitudes.min():.8f}")
        
        if grad_magnitudes.max() < 1e-6:
            print("⚠️  WARNING: Very small gradients detected!")
        
    else:
        print("❌ No gradients computed!")
    
    # Compare with true sensitivity for one edge
    print(f"\n🔍 COMPARING TRUE vs GNN SENSITIVITY FOR ONE EDGE")
    
    # Pick the first edge
    test_edge_idx = 0
    i = data.edge_index[0, test_edge_idx].item()
    j = data.edge_index[1, test_edge_idx].item()
    
    print(f"Testing edge {test_edge_idx}: X[{i},{j}] = {A[i,j]:.4f}")
    
    # Compute true sensitivity using finite differences
    epsilon = 1e-5
    A_forward = A.clone()
    A_forward[i, j] += epsilon
    e_forward = BR_dynamics(A_forward, c)
    
    A_backward = A.clone()
    A_backward[i, j] -= epsilon
    e_backward = BR_dynamics(A_backward, c)
    
    true_sensitivity = (e_forward - e_backward) / (2 * epsilon)
    
    print(f"True sensitivity (∂e/∂X[{i},{j}]): {true_sensitivity.squeeze()}")
    
    # Get GNN sensitivity for this edge
    if data.edge_attr.grad is not None:
        gnn_sensitivity_single = torch.zeros(n)
        
        # We need to recompute gradients for all agents
        for agent_idx in range(n):
            model.zero_grad()
            if data.edge_attr.grad is not None:
                data.edge_attr.grad.zero_()
            
            predictions[agent_idx].backward(retain_graph=True)
            gnn_sensitivity_single[agent_idx] = data.edge_attr.grad[test_edge_idx, 0].cpu().detach()
        
        print(f"GNN sensitivity (∂e/∂X[{i},{j}]):  {gnn_sensitivity_single}")
        
        # Compare
        diff = torch.abs(true_sensitivity.squeeze() - gnn_sensitivity_single)
        print(f"Absolute difference:              {diff}")
        print(f"Max difference: {diff.max():.6f}")
        print(f"Mean difference: {diff.mean():.6f}")
        
        # Correlation for this single edge
        if len(true_sensitivity.squeeze()) > 1:
            correlation = torch.corrcoef(torch.stack([true_sensitivity.squeeze(), gnn_sensitivity_single]))[0,1]
            print(f"Correlation for this edge: {correlation:.4f}")
    
    return {
        'adjacency_matrix': A,
        'edge_index': data.edge_index,
        'edge_attr': data.edge_attr,
        'gradients': data.edge_attr.grad.clone() if data.edge_attr.grad is not None else None,
        'predictions': predictions.detach()
    }

def debug_adjacency_vs_pytorch_geometric(game):
    """
    Debug the conversion between adjacency matrix and PyTorch Geometric format
    """
    print("🔍 DEBUGGING ADJACENCY MATRIX vs PYTORCH GEOMETRIC CONVERSION")
    print("=" * 70)
    
    A = torch.tensor(game['A'], dtype=torch.float)
    c = torch.tensor(game['c'], dtype=torch.float).reshape(-1, 1)
    n = len(c)
    
    print(f"Original adjacency matrix ({n}x{n}):")
    print(f"  Non-zero entries: {torch.sum(A > 0)}")
    print(f"  Total entries: {n * n}")
    print(f"  Sparsity: {(1 - torch.sum(A > 0) / (n * n)):.2%}")
    
    # Convert to PyTorch Geometric
    edge_index = torch.nonzero(A, as_tuple=False).t()
    edge_attr = A[edge_index[0], edge_index[1]].unsqueeze(-1)
    
    print(f"\nPyTorch Geometric conversion:")
    print(f"  Edge index shape: {edge_index.shape}")
    print(f"  Edge attr shape: {edge_attr.shape}")
    print(f"  Number of edges: {edge_index.shape[1]}")
    
    # Verify the conversion is correct
    print(f"\nVerification (reconstructing adjacency matrix):")
    A_reconstructed = torch.zeros_like(A)
    for edge_idx in range(edge_index.shape[1]):
        i = edge_index[0, edge_idx]
        j = edge_index[1, edge_idx]
        A_reconstructed[i, j] = edge_attr[edge_idx, 0]
    
    reconstruction_error = torch.sum(torch.abs(A - A_reconstructed))
    print(f"  Reconstruction error: {reconstruction_error:.10f}")
    
    if reconstruction_error < 1e-10:
        print("  ✅ Conversion is correct!")
    else:
        print("  ❌ Conversion has errors!")
        print(f"  Original A[0:3, 0:3]:\n{A[:3, :3]}")
        print(f"  Reconstructed A[0:3, 0:3]:\n{A_reconstructed[:3, :3]}")
    
    # Check for potential issues
    print(f"\nPotential issues:")
    
    # 1. Zero edge weights
    zero_edges = torch.sum(edge_attr == 0)
    print(f"  Zero-weight edges: {zero_edges}")
    
    # 2. Very small edge weights
    small_edges = torch.sum(torch.abs(edge_attr) < 1e-6)
    print(f"  Very small edges (< 1e-6): {small_edges}")
    
    # 3. Self-loops
    self_loops = torch.sum(edge_index[0] == edge_index[1])
    print(f"  Self-loops: {self_loops}")
    
    # 4. Directed vs undirected
    symmetric_edges = 0
    for edge_idx in range(edge_index.shape[1]):
        i, j = edge_index[0, edge_idx], edge_index[1, edge_idx]
        if i != j:  # Skip self-loops
            reverse_exists = torch.any((edge_index[0] == j) & (edge_index[1] == i))
            if reverse_exists:
                symmetric_edges += 1
    
    print(f"  Edges with reverse counterpart: {symmetric_edges}")
    print(f"  Graph appears to be: {'undirected' if symmetric_edges > edge_index.shape[1] * 0.8 else 'directed'}")
    
    return A, edge_index, edge_attr

# Test function to run all debugging
def run_edge_sensitivity_debug(model, test_games, device='cuda'):
    """
    Run comprehensive debugging of edge sensitivity analysis
    """
    print("🚀 STARTING COMPREHENSIVE EDGE SENSITIVITY DEBUG")
    print("=" * 80)
    
    # Pick the first test game
    game = test_games[0]
    
    # Debug 1: Adjacency matrix conversion
    debug_adjacency_vs_pytorch_geometric(game)
    
    print("\n" + "=" * 80)
    
    # Debug 2: Single game edge sensitivity
    debug_results = debug_edge_sensitivity_single_game(model, game, device)
    
    print("\n" + "=" * 80)
    print("🎯 DEBUG SUMMARY")
    print("=" * 80)
    
    print("Key questions to answer:")
    print("1. Is the adjacency matrix → PyTorch Geometric conversion correct?")
    print("2. Are the gradients being computed correctly?")
    print("3. Are the gradient magnitudes reasonable?")
    print("4. Do the true vs GNN sensitivities make sense for individual edges?")
    
    return debug_results
def compute_true_edge_sensitivities_robust(X, c, num_perturbations=5, epsilon_base=1e-5):
    """
    Compute true edge weight sensitivities using multiple perturbations and averaging
    
    Args:
        X: Adjacency matrix [n, n] 
        c: Cost parameters [n, 1]
        num_perturbations: Number of perturbations for averaging
        epsilon_base: Base epsilon for finite differences
    
    Returns:
        edge_sensitivities: Dictionary with (i,j) as keys and sensitivity vectors as values
                           edge_sensitivities[(i,j)] = [∂e_0/∂X_ij, ∂e_1/∂X_ij, ..., ∂e_n/∂X_ij]
    """
    n = X.shape[0]
    edge_sensitivities = {}
    
    # Find all edges to analyze (non-zero entries in X)
    # We can also include zero entries if we want to see potential new edge effects
    edges_to_analyze = []
    
    # Option 1: Only existing edges (X[i,j] != 0)
    for i in range(n):
        for j in range(n):
            if X[i, j] != 0:  # Only perturb existing edges
                edges_to_analyze.append((i, j))
    
    # For each edge X[i,j]
    for edge_idx, (i, j) in enumerate(edges_to_analyze):
        sensitivities_runs = []
        
        # Multiple perturbations for stability
        for run in range(num_perturbations):
            # Randomize epsilon slightly for robustness
            epsilon = epsilon_base * (0.8 + 0.4 * torch.rand(1).item())
            
            # Forward perturbation
            X_forward = X.clone()
            X_forward[i, j] += epsilon
            e_forward = BR_dynamics(X_forward, c)
            
            # Backward perturbation
            X_backward = X.clone()
            X_backward[i, j] -= epsilon
            e_backward = BR_dynamics(X_backward, c)
            
            # Central difference: ∂e/∂X_ij for all agents
            sensitivity = (e_forward - e_backward) / (2 * epsilon)
            sensitivities_runs.append(sensitivity.squeeze())
        
        # Average across runs and store
        avg_sensitivity = torch.stack(sensitivities_runs).mean(dim=0)
        edge_sensitivities[(i, j)] = avg_sensitivity
    
    return edge_sensitivities

def compute_gnn_edge_sensitivities(model, game_data, device='cuda'):
    """
    Compute GNN edge weight sensitivities for a single game instance
    
    Args:
        model: Trained GNN model
        game_data: Game dictionary with 'A', 'c', 'data' keys
        device: Device to run on
    
    Returns:
        gnn_edge_sensitivities: Dictionary with (i,j) as keys and sensitivity vectors as values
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
        edge_attr = A[edge_index[0], edge_index[1]].unsqueeze(-1)
        data = Data(x=node_features, edge_index=edge_index, edge_attr=edge_attr).to(device)
    
    # Enable gradients for edge attributes (edge weights)
    data.edge_attr.requires_grad_(True)
    
    # Forward pass
    predictions = model(data.x, data.edge_index, data.edge_attr)
    
    n_agents = predictions.shape[0]
    n_edges = data.edge_attr.shape[0]
    
    # We need to map edge_index back to adjacency matrix format
    # Create mapping from edge_index to (i,j) pairs
    edge_to_ij = {}
    for edge_idx in range(n_edges):
        i = data.edge_index[0, edge_idx].item()  # target node
        j = data.edge_index[1, edge_idx].item()  # source node
        edge_to_ij[edge_idx] = (i, j)
    
    gnn_edge_sensitivities = {}
    
    # Compute gradients for each agent's output w.r.t. each edge
    for agent_idx in range(n_agents):
        # Clear gradients
        model.zero_grad()
        if data.edge_attr.grad is not None:
            data.edge_attr.grad.zero_()
        
        # Backward pass for this agent's output
        predictions[agent_idx].backward(retain_graph=True)
        
        # Store edge gradients
        if data.edge_attr.grad is not None:
            for edge_idx in range(n_edges):
                i, j = edge_to_ij[edge_idx]
                
                # Initialize if first time seeing this edge
                if (i, j) not in gnn_edge_sensitivities:
                    gnn_edge_sensitivities[(i, j)] = torch.zeros(n_agents)
                
                # Store gradient: ∂(agent_output)/∂X_ij
                gnn_edge_sensitivities[(i, j)][agent_idx] = data.edge_attr.grad[edge_idx, 0].cpu().detach()
    
    return gnn_edge_sensitivities

def compare_edge_sensitivities(true_edge_sens, gnn_edge_sens, game_idx=0):
    """
    Compare true vs GNN edge sensitivities and compute metrics
    
    Args:
        true_edge_sens: Dictionary with (i,j) as keys and true sensitivity vectors as values
        gnn_edge_sens: Dictionary with (i,j) as keys and GNN sensitivity vectors as values
        game_idx: Game index for logging
    
    Returns:
        comparison_results: Dictionary with metrics
    """
    
    # Find common edges
    common_edges = set(true_edge_sens.keys()) & set(gnn_edge_sens.keys())
    
    if len(common_edges) == 0:
        print("❌ No common edges found between true and GNN sensitivities!")
        return None
    
    # Compute metrics across all edges
    all_true_vals = []
    all_gnn_vals = []
    
    for (i, j) in common_edges:
        true_vals = true_edge_sens[(i, j)]
        gnn_vals = gnn_edge_sens[(i, j)]
        
        all_true_vals.extend(true_vals.tolist())
        all_gnn_vals.extend(gnn_vals.tolist())
    
    all_true_vals = torch.tensor(all_true_vals)
    all_gnn_vals = torch.tensor(all_gnn_vals)
    
    # Compute comparison metrics
    mse = torch.mean((all_true_vals - all_gnn_vals)**2).item()
    mae = torch.mean(torch.abs(all_true_vals - all_gnn_vals)).item()
    
    # Correlation
    if len(all_true_vals) > 1:
        correlation = torch.corrcoef(torch.stack([all_true_vals, all_gnn_vals]))[0,1].item()
    else:
        correlation = 0.0
    
    # Max difference
    max_diff = torch.max(torch.abs(all_true_vals - all_gnn_vals)).item()
    
    return {
        'mse': mse,
        'mae': mae, 
        'correlation': correlation,
        'max_diff': max_diff,
        'num_edges': len(common_edges),
        'true_edge_sens': true_edge_sens,
        'gnn_edge_sens': gnn_edge_sens
    }

# Replace the run_edge_sensitivity_analysis_on_games function in edge_sensitivity_analysis.py

# Replace the run_edge_sensitivity_analysis_on_games function in edge_sensitivity_analysis.py

def run_edge_sensitivity_analysis_on_games(model, test_games, device='cuda', num_games=3):
    """
    Main function to run edge sensitivity analysis with compact progress
    
    Args:
        model: Trained GNN model
        test_games: List of game dictionaries
        device: Device to run on
        num_games: Number of games to analyze (keep small due to computational cost)
    
    Returns:
        results: Dictionary with aggregated results
    """
    print("🔍 Running Edge Weight Sensitivity Analysis")
    print("=" * 60)
    
    model.eval()
    device = torch.device(device) if isinstance(device, str) else device
    
    num_games = min(num_games, len(test_games))
    print(f"Analyzing {num_games} games (computationally intensive)...")
    
    all_results = []
    
    for game_idx in range(num_games):
        game = test_games[game_idx]
        
        try:
            # Extract game parameters
            A = torch.tensor(game['A'], dtype=torch.float)
            c = torch.tensor(game['c'], dtype=torch.float).reshape(-1, 1)
            n_edges = torch.sum(A > 0).item()
            
            print(f"📊 Game {game_idx + 1}/{num_games}: {len(c)} agents, {n_edges} edges")
            
            # Compute true edge sensitivities (fewer perturbations for speed)
            true_edge_sens = compute_true_edge_sensitivities_robust(A, c, num_perturbations=2)
            
            # Compute GNN edge sensitivities
            gnn_edge_sens = compute_gnn_edge_sensitivities(model, game, device)
            
            # Compare them
            comparison = compare_edge_sensitivities(true_edge_sens, gnn_edge_sens, game_idx)
            if comparison:
                print(f"   ✅ Edge correlation: {comparison['correlation']:.4f}, MSE: {comparison['mse']:.6f}")
                all_results.append(comparison)
            else:
                print(f"   ❌ Comparison failed")
            
        except Exception as e:
            print(f"   ❌ Error: {str(e)[:60]}...")
            continue
    
    if not all_results:
        print("❌ No games processed successfully!")
        return None
    
    # Aggregate results
    avg_mse = np.mean([r['mse'] for r in all_results])
    avg_mae = np.mean([r['mae'] for r in all_results])
    avg_corr = np.mean([r['correlation'] for r in all_results])
    avg_max_diff = np.mean([r['max_diff'] for r in all_results])
    total_edges = sum([r['num_edges'] for r in all_results])
    
    print(f"\n{'='*60}")
    print(f"📊 EDGE SENSITIVITY RESULTS ({len(all_results)}/{num_games} games successful)")
    print(f"{'='*60}")
    print(f"Total edges analyzed: {total_edges}")
    print(f"Average MSE: {avg_mse:.6f}")
    print(f"Average MAE: {avg_mae:.6f}")
    print(f"Average Correlation: {avg_corr:.4f}")
    print(f"Average Max Difference: {avg_max_diff:.6f}")
    
    # Interpretation
    if avg_corr > 0.7:
        print(f"✅ HIGH CORRELATION: GNN learned edge sensitivity patterns well!")
    elif avg_corr > 0.4:
        print(f"⚠️  MODERATE CORRELATION: GNN partially learned edge sensitivities")
    else:
        print(f"❌ LOW CORRELATION: GNN did not learn edge sensitivity patterns")
    
    return {
        'avg_mse': avg_mse,
        'avg_mae': avg_mae,
        'avg_correlation': avg_corr,
        'avg_max_diff': avg_max_diff,
        'total_edges': total_edges,
        'num_games': len(all_results),
        'individual_results': all_results
    }
# Example usage and testing
if __name__ == "__main__":
    print("🧪 Testing Edge Sensitivity Analysis...")
    
    # This would test the functions if run directly
    # You can add test code here if needed
    pass