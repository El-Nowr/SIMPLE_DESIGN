"""
Debug version to find the bug in true sensitivity calculation
The problem: 20-agent gets huge values, 30-agent works fine
"""

import torch
import numpy as np
from BestResponse import BR_dynamics

def debug_br_dynamics(X, c, debug_info=""):
    """
    Debug version of BR_dynamics to catch issues
    """
    print(f"  [DEBUG {debug_info}] Input shapes: X={X.shape}, c={c.shape}")
    print(f"  [DEBUG {debug_info}] X range: [{X.min():.4f}, {X.max():.4f}]")
    print(f"  [DEBUG {debug_info}] c range: [{c.min():.4f}, {c.max():.4f}]")
    
    # Check for problematic values
    if torch.any(c <= 0):
        print(f"  [WARNING {debug_info}] Negative or zero costs detected!")
        print(f"    c values: {c.squeeze()}")
    
    if torch.any(X < 0):
        print(f"  [WARNING {debug_info}] Negative X values detected!")
    
    # Run BR_dynamics
    try:
        result = BR_dynamics(X, c)
        print(f"  [DEBUG {debug_info}] Output range: [{result.min():.4f}, {result.max():.4f}]")
        
        # Check for extreme values
        if torch.any(result > 100) or torch.any(result < -100):
            print(f"  [WARNING {debug_info}] EXTREME OUTPUT VALUES!")
            print(f"    Output: {result.squeeze()}")
            
        return result
    except Exception as e:
        print(f"  [ERROR {debug_info}] BR_dynamics failed: {e}")
        return None

def compute_true_sensitivities_debug(X, c, num_perturbations=3, epsilon_base=1e-5):
    """
    Debug version of sensitivity computation
    """
    n = c.shape[0]
    cost_sensitivities = torch.zeros((n, n))
    
    print(f"\n🔍 DEBUG: Computing sensitivities for {n}x{n} game")
    print(f"   Original c: {c.squeeze()}")
    print(f"   X diagonal: {torch.diag(X)}")
    
    # Check base equilibrium first
    print(f"\n📊 Computing base equilibrium...")
    e_base = debug_br_dynamics(X, c, "BASE")
    if e_base is None:
        print("❌ Base equilibrium failed!")
        return cost_sensitivities
    
    # For each cost parameter c_j
    for j in range(n):
        print(f"\n📊 Processing cost parameter c_{j} (original value: {c[j,0]:.4f})")
        
        sensitivities_runs = []
        
        # Multiple perturbations for stability
        for run in range(num_perturbations):
            # Randomize epsilon slightly
            epsilon = epsilon_base * (0.8 + 0.4 * torch.rand(1).item())
            print(f"   Run {run+1}: epsilon = {epsilon:.2e}")
            
            # Forward perturbation
            c_forward = c.clone()
            c_forward[j, 0] += epsilon
            print(f"   Forward: c_{j} = {c_forward[j,0]:.6f} (Δ = +{epsilon:.2e})")
            e_forward = debug_br_dynamics(X, c_forward, f"FWD_{j}_{run}")
            
            # Backward perturbation
            c_backward = c.clone()
            c_backward[j, 0] -= epsilon
            print(f"   Backward: c_{j} = {c_backward[j,0]:.6f} (Δ = -{epsilon:.2e})")
            e_backward = debug_br_dynamics(X, c_backward, f"BWD_{j}_{run}")
            
            if e_forward is None or e_backward is None:
                print(f"   ❌ Run {run+1} failed - skipping")
                continue
            
            # Central difference
            sensitivity = (e_forward - e_backward) / (2 * epsilon)
            print(f"   Sensitivity: {sensitivity.squeeze()}")
            
            # Check for extreme sensitivities
            if torch.any(torch.abs(sensitivity) > 1000):
                print(f"   ⚠️  EXTREME SENSITIVITY DETECTED!")
                print(f"   e_forward:  {e_forward.squeeze()}")
                print(f"   e_backward: {e_backward.squeeze()}")
                print(f"   difference: {(e_forward - e_backward).squeeze()}")
                print(f"   epsilon: {epsilon}")
                print(f"   sensitivity: {sensitivity.squeeze()}")
                
                # Let's try a smaller epsilon for this case
                epsilon_small = epsilon / 10
                print(f"   🔧 Trying smaller epsilon: {epsilon_small:.2e}")
                
                c_forward_small = c.clone()
                c_forward_small[j, 0] += epsilon_small
                e_forward_small = debug_br_dynamics(X, c_forward_small, f"FWD_SMALL_{j}_{run}")
                
                c_backward_small = c.clone()
                c_backward_small[j, 0] -= epsilon_small
                e_backward_small = debug_br_dynamics(X, c_backward_small, f"BWD_SMALL_{j}_{run}")
                
                if e_forward_small is not None and e_backward_small is not None:
                    sensitivity_small = (e_forward_small - e_backward_small) / (2 * epsilon_small)
                    print(f"   Small epsilon sensitivity: {sensitivity_small.squeeze()}")
                    
                    # Use the smaller epsilon result if it's more reasonable
                    if torch.max(torch.abs(sensitivity_small)) < torch.max(torch.abs(sensitivity)):
                        print(f"   ✅ Using smaller epsilon result")
                        sensitivity = sensitivity_small
            
            sensitivities_runs.append(sensitivity.squeeze())
        
        if sensitivities_runs:
            # Average across runs and store
            avg_sensitivity = torch.stack(sensitivities_runs).mean(dim=0)
            cost_sensitivities[:, j] = avg_sensitivity
            print(f"   Final average sensitivity for c_{j}: {avg_sensitivity}")
        else:
            print(f"   ❌ All runs failed for c_{j}")
    
    return cost_sensitivities

def debug_single_game(game_data, game_idx=0):
    """
    Debug a single problematic game
    """
    print(f"\n{'='*60}")
    print(f"🔍 DEBUGGING GAME {game_idx}")
    print(f"{'='*60}")
    
    # Extract game parameters
    A = torch.tensor(game_data['A'], dtype=torch.float)
    c = torch.tensor(game_data['c'], dtype=torch.float).reshape(-1, 1)
    
    print(f"Game parameters:")
    print(f"  Agents: {len(c)}")
    print(f"  Cost range: [{c.min():.4f}, {c.max():.4f}]")
    print(f"  Network density: {(A > 0).float().mean():.3f}")
    print(f"  Max edge weight: {A.max():.4f}")
    
    # Compute sensitivities with debug info
    true_sens = compute_true_sensitivities_debug(A, c, num_perturbations=2)
    
    print(f"\n📊 Final sensitivity matrix:")
    print(true_sens)
    
    # Check for extreme values
    max_val = torch.max(torch.abs(true_sens))
    print(f"\n📈 Max absolute sensitivity: {max_val:.2f}")
    
    if max_val > 1000:
        print("⚠️  EXTREME VALUES DETECTED - LIKELY BUG!")
    elif max_val > 10:
        print("⚠️  Large values - might be problematic")
    else:
        print("✅ Reasonable sensitivity values")
    
    return true_sens

# Quick test function
def test_debug():
    """
    Test the debug functions
    """
    print("🧪 Testing debug functions with synthetic data...")
    
    # Create a simple test case
    n = 3
    X = torch.eye(n) + 0.1 * torch.ones(n, n)
    c = torch.tensor([[0.5], [0.8], [0.6]])
    
    print(f"Test game: {n} agents")
    print(f"X matrix:\n{X}")
    print(f"Cost vector: {c.squeeze()}")
    
    # Test debug computation
    result = compute_true_sensitivities_debug(X, c, num_perturbations=2)
    print(f"\nTest result:\n{result}")

if __name__ == "__main__":
    test_debug()