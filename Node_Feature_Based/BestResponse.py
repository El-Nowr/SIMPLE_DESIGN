#%%
import torch
import math

def f(x: float = 0):
    return math.sin(math.log10(x**2+1))

def derivative(f, x: float = 0):
    epsilon = 1e-8
    return  (f(x+epsilon)-f(x))/epsilon

def BR(X,e,c,i):
    tmp = (1/X[i,i])*((X[i,i]/c[i,0])-(torch.sum(X[i,:]*e.squeeze(-1)) - X[i,i]*e[i])) 
    # FIXED: Bound the response to prevent explosions
    return max(0.0, min(tmp.item(), 10.0))

def BR_dynamics(X,c):
    T = 100
    n, _ = c.shape
    e = torch.rand((n,1)) * 0.1  # FIXED: Start with smaller values
    e_temp = torch.zeros_like(e)
    damping = 0.3  # FIXED: Add damping for stability
    
    for ite in range(T):
        for i in range(n):
            e_temp[i,0] = BR(X,e,c,i)
        
        # FIXED: Apply damping to prevent oscillations
        e = (1 - damping) * e + damping * e_temp
        
    return e

# Original sensitivity computation with finite differences (for compatibility)
if __name__ == "__main__":
    #%%
    n=2
    X = torch.tensor([[1.0,0.5],[0.2,1.0]])
    c = torch.tensor([1.0,2.0]).unsqueeze(-1)

    equilibrium = BR_dynamics(X,c)
    print(f"Equilibrium: {equilibrium.squeeze()}")

    # Test sensitivity computation
    epsilon = 1e-5
    c2 = c.clone()
    c3 = c.clone()
    c2[0,0] = c2[0,0] + epsilon
    c3[0,0] = c3[0,0] - epsilon
    #c3[0,0] = c2[0,0] - epsilon

    de = (BR_dynamics(X,c2) - BR_dynamics(X,c3))/(2*epsilon)
    print(f"Sensitivity de/dc_0: {de.squeeze()}")
    print(f"Max sensitivity magnitude: {torch.max(torch.abs(de)):.3f}")
    # Should now be reasonable (< 10) instead of extreme values (> 1000)