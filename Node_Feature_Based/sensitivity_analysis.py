import torch
import numpy as np
import matplotlib.pyplot as plt
from torch_geometric.data import Data
import copy

# Import your BR dynamics functions
from BestResponse_mod import compute_true_sensitivities_comprehensive, BR_dynamics

def compute_true_sensitivities_for_game(game_data, num_perturbations=5):
    """
    Compute true sensitivities for a single game instance
    
    Args:
        game_data: Dictionary containing 'A', 'L', 'c', 'data' keys (your game format)
        num_perturbations: Number of perturbations for stability
    
    Returns:
        cost_sensitivities: [n_agents x n_agents] matrix of de_i/dc_j
        edge_sensitivities: [n_agents x n_edges] matrix of de_i/dX_edge
    """
    # Extract game parameters
    A = torch.tensor(game_data['A'], dtype=torch.float)  # Adjacency matrix
    c = torch.tensor(game_data['c'], dtype=torch.float).unsqueeze(-1)  # Costs
    n = len(c)
    
    # 1. Compute cost sensitivities (de_i/dc_j)
    cost_sensitivities = torch.zeros((n, n))
    
    for j in range(n):  # For each cost parameter c_j
        sensitivities_runs = []
        
        for _ in range(num_perturbations):
            epsilon = 1e-5 * (0.8 + 0.4 * torch.rand(1).item())
            
            # Forward perturbation
            c_forward = c.clone()
            c_forward[j, 0] = c_forward[j, 0] + epsilon
            e_forward = BR_dynamics(A, c_forward)
            
            # Backward perturbation
            c_backward = c.clone()
            c_backward[j, 0] = c_backward[j, 0] - epsilon
            e_backward = BR_dynamics(A, c_backward)
            
            # Central difference
            sensitivity = (e_forward - e_backward) / (2 * epsilon)
            sensitivities_runs.append(sensitivity.squeeze())
        
        # Average and store
        avg_sensitivity = torch.stack(sensitivities_runs).mean(dim=0)
        cost_sensitivities[:, j] = avg_sensitivity
    
    # 2. Skip edge sensitivities for now to avoid size mismatch issues
    # We'll focus on cost sensitivities which are the main comparison
    edge_sensitivities = None
    
    return cost_sensitivities, edge_sensitivities

def compute_gnn_sensitivities_for_game(model, game_data, device='cuda'):
    """
    Compute GNN sensitivities for a single game instance
    
    Args:
        model: Your trained GNN model
        game_data: Dictionary containing game data
        device: Device to run on
    
    Returns:
        gnn_cost_sensitivities: [n_agents x n_agents] 
        gnn_edge_sensitivities: [n_agents x n_edges]
    """
    model.eval()
    
    # Prepare data
    data = game_data['data'].clone().to(device)
    data.x.requires_grad_(True)      # Enable gradients for node features (costs)
    data.edge_attr.requires_grad_(True)  # Enable gradients for edge weights
    
    # Forward pass
    predictions = model(data.x, data.edge_index, data.edge_attr)
    
    n_agents = predictions.shape[0]
    n_edges = data.edge_attr.shape[0]
    
    gnn_cost_sensitivities = torch.zeros((n_agents, n_agents))
    gnn_edge_sensitivities = None  # Skip edge sensitivities for now
    
    # Compute gradients for each agent's output
    for agent_idx in range(n_agents):
        # Clear gradients
        model.zero_grad()
        if data.x.grad is not None:
            data.x.grad.zero_()
        if data.edge_attr.grad is not None:
            data.edge_attr.grad.zero_()
        
        # Backward pass for this agent's output
        predictions[agent_idx].backward(retain_graph=True)
        
        # Store node feature gradients (cost sensitivities)
        if data.x.grad is not None:
            # data.x.grad is [n_agents, 1] since node features are just costs
            for j in range(n_agents):
                gnn_cost_sensitivities[agent_idx, j] = data.x.grad[j, 0].cpu().detach()
    
    return gnn_cost_sensitivities, gnn_edge_sensitivities


def run_full_sensitivity_analysis(model, test_games, device='cuda'):
    """
    Main function to run the complete sensitivity analysis
    """
    
    print("Starting comprehensive sensitivity analysis...")
    
    # Run the analysis with fewer games for initial testing
    results = comprehensive_sensitivity_analysis(
        model=model,
        test_games=test_games,
        device=device,
        num_games=5  # Start small
    )
    
    # Print results
    print_sensitivity_results(results)
    
    if results is not None:
        print(f"\nKey Findings:")
        print(f"Cost Sensitivity MSE: {results['cost_mse']:.6f}")
        
        if results['cost_mse'] < 0.01:
            print("✅ Excellent agreement between GNN and true cost sensitivities!")
        elif results['cost_mse'] < 0.1:
            print("⚠️  Good agreement, but room for improvement")
        else:
            print("❌ Poor agreement - GNN needs more training or architecture changes")
    
    return results