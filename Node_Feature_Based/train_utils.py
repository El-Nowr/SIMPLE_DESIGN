import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import copy
from torch_geometric.loader import DataLoader

def evaluate_model_with_sensitivity_mse(model, test_dataset, device=None, num_sensitivity_samples=500):
    """
    Evaluate model with both standard MSE and sensitivity MSE
    
    Returns:
        dict with 'standard_mse' and 'sensitivity_mse'
    """
    from sensitivity_analysis import full_sensitivity_analysis
    
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.eval()
    
    # 1. Standard MSE (existing evaluation)
    predictions, targets = [], []
    with torch.no_grad():
        for batch in DataLoader(test_dataset, batch_size=32):
            batch = batch.to(device)
            predictions.append(model(batch.x, batch.edge_index, batch.edge_attr).cpu().numpy())
            targets.append(batch.y.cpu().numpy())
    
    predictions = np.vstack(predictions)
    targets = np.vstack(targets)
    standard_mse = np.mean((predictions - targets) ** 2)
    
    # 2. Sensitivity MSE (with gradient computation)
    sensitivity_predictions, sensitivity_targets = [], []
    
    # Get the raw games from test_dataset 
    test_games = test_dataset.games  # Access the games from RPIDSDatasetNew
    
    print(f"Computing sensitivity MSE on {min(num_sensitivity_samples, len(test_games))} samples...")
    for i in range(min(num_sensitivity_samples, len(test_games))):
        sample_game = test_games[i]
        
        # Compute sensitivity (this requires gradients)
        try:
            sensitivities = full_sensitivity_analysis(model, sample_game, device)
            
            # Get prediction for this sample
            data = sample_game['data'].clone().to(device)
            with torch.no_grad():
                pred = model(data.x, data.edge_index, data.edge_attr).cpu().numpy().flatten()
            true = sample_game['E']
            
            sensitivity_predictions.extend(pred)
            sensitivity_targets.extend(true)
        except:
            continue
    
    sensitivity_predictions = np.array(sensitivity_predictions)
    sensitivity_targets = np.array(sensitivity_targets)
    sensitivity_mse = np.mean((sensitivity_predictions - sensitivity_targets) ** 2)
    
    print(f"Standard MSE: {standard_mse:.6f}")
    print(f"Sensitivity MSE: {sensitivity_mse:.6f}")
    
    return {
        'standard_mse': standard_mse,
        'sensitivity_mse': sensitivity_mse,
        'standard_predictions': predictions,
        'standard_targets': targets,
        'sensitivity_predictions': sensitivity_predictions,
        'sensitivity_targets': sensitivity_targets
    }
# Replace the train_model_new function in train_utils.py with this:

def train_model_new(train_dataset, val_dataset, model, hidden_dim=64, num_iterations=10,
                    epochs=200, batch_size=32, lr=0.001, patience=20):
    """Train GNN model with early stopping to prevent overfitting."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)

    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    train_losses, val_losses = [], []
    best_val_loss = float('inf')
    best_model_state = None
    patience_counter = 0

    print(f"Training with early stopping (patience={patience})")

    for epoch in range(epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            out = model(batch.x, batch.edge_index, batch.edge_attr)
            loss = F.mse_loss(out, batch.y)
            loss.backward()
            
            # Prevent gradient explosion
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            train_loss += loss.item() * batch.num_graphs

        train_loss /= len(train_dataset)
        train_losses.append(train_loss)

        # Validation phase
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                out = model(batch.x, batch.edge_index, batch.edge_attr)
                val_loss += F.mse_loss(out, batch.y).item() * batch.num_graphs

        val_loss /= len(val_dataset)
        val_losses.append(val_loss)

        # Early stopping logic
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        # Print progress periodically
        if (epoch + 1) % 20 == 0:
            status = "🎯" if val_loss == best_val_loss else ""
            print(f'Epoch {epoch + 1}/{epochs}: Train Loss = {train_loss:.6f}, Val Loss = {val_loss:.6f} {status}')

        # Stop if no improvement for 'patience' epochs
        if patience_counter >= patience:
            print(f"\n⏹️  Early stopping at epoch {epoch + 1}")
            print(f"   Best validation loss: {best_val_loss:.6f}")
            print(f"   Restoring best model weights")
            break

    # Load best model weights
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    # Plot training curves
    plt.figure(figsize=(10, 4))
    plt.plot(train_losses, label='Train')
    plt.plot(val_losses, label='Validation')
    
    # Mark best point
    best_epoch = val_losses.index(best_val_loss)
    plt.plot(best_epoch, best_val_loss, 'r*', markersize=15, label=f'Best ({best_val_loss:.6f})')
    
    plt.xlabel('Epoch'), plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

    final_epoch = len(train_losses)
    print(f"\n📊 Training completed in {final_epoch} epochs (saved {epochs - final_epoch} epochs)")

    return model, train_losses, val_losses

# def evaluate_model_new(model, test_dataset, device=None):
#     """Evaluate the trained model on the test dataset."""
#     device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#     model.eval()

#     predictions, targets = [], []
#     with torch.no_grad():
#         for batch in DataLoader(test_dataset, batch_size=32):
#             batch = batch.to(device)
#             predictions.append(model(batch.x, batch.edge_index, batch.edge_attr).cpu().numpy())
#             targets.append(batch.y.cpu().numpy())

#     predictions = np.vstack(predictions)
#     targets = np.vstack(targets)

#     # Calculate metrics
#     mse = np.mean((predictions - targets) ** 2)
#     rel_error = np.mean(np.abs(predictions - targets) / np.maximum(np.abs(targets), 1e-10)) * 100

#     print(f"Test Results:\n  MSE: {mse:.6f}\n  Mean Relative Error: {rel_error:.2f}%")
#     return rel_error, predictions, targets
def evaluate_model_new(model, test_dataset, device=None):
    """Evaluate the trained model on the test dataset."""
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.eval()

    predictions, targets = [], []
    with torch.no_grad():
        for batch in DataLoader(test_dataset, batch_size=32):
            batch = batch.to(device)
            predictions.append(model(batch.x, batch.edge_index, batch.edge_attr).cpu().numpy())
            targets.append(batch.y.cpu().numpy())

    predictions = np.vstack(predictions)
    targets = np.vstack(targets)

    # Calculate metrics
    mse = np.mean((predictions - targets) ** 2)
    mae = np.mean(np.abs(predictions - targets))  # Mean Absolute Error
    
    # Better relative error: only for targets > 0.1
    mask = np.abs(targets) > 0.1
    if np.sum(mask) > 0:
        rel_error = np.mean(np.abs(predictions[mask] - targets[mask]) / np.abs(targets[mask])) * 100
    else:
        rel_error = 0.0

    print(f"Test Results:")
    print(f"  MSE: {mse:.6f}")
    print(f"  MAE: {mae:.6f}")
    print(f"  Relative Error (targets > 0.1): {rel_error:.2f}%")
    print(f"  Target range: [{np.min(targets):.3f}, {np.max(targets):.3f}]")
    print(f"  Prediction range: [{np.min(predictions):.3f}, {np.max(predictions):.3f}]")
    
    return rel_error, predictions, targets

def visualize_predictions_new(model, test_games, num_samples=5, device=None):
    """Visualize predictions on some test instances."""
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Select random instances
    indices = np.random.choice(len(test_games), min(num_samples, len(test_games)), replace=False)
    model.eval()

    for idx in indices:
        game = test_games[idx]
        data = copy.deepcopy(game['data']).to(device)

        # Get prediction and true values
        with torch.no_grad():
            pred = model(data.x, data.edge_index, data.edge_attr).cpu().numpy().flatten()
        true = game['E']

        # Plot comparison
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        ax1.bar(range(game['n']), true, alpha=0.6, label='True')
        ax1.bar(range(game['n']), pred, alpha=0.6, label='Predicted')
        ax1.set_xlabel('Agent Index')
        ax1.set_ylabel('Total Effort')
        ax1.set_title(f'Game {idx}: Predicted vs True Efforts')
        ax1.legend()

        im = ax2.imshow(game['A'], cmap='viridis')
        ax2.set_title('Adjacency Matrix')
        fig.colorbar(im, ax=ax2, label='Connection (0 or 1)')

        plt.tight_layout()
        plt.show()