import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers, 
            batch_first=True, dropout=0.2
        )
        self.bn1 = nn.BatchNorm1d(hidden_size)
        self.fc = nn.Linear(hidden_size, output_size)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        # LSTM layer
        out, _ = self.lstm(x)
        
        # Pegar apenas a última saída da sequência
        out = out[:, -1, :]
        
        # Batch normalization
        out = self.bn1(out)
        
        # Camada fully connected
        out = self.fc(out)
        out = self.relu(out)  # ReLU para previsão não negativa
        
        return out

def train_pytorch_model(X_train, y_train, X_val, y_val, epochs=100):
    """Treina o modelo PyTorch"""
    print("Treinando modelo PyTorch...")
    
    # Converter para tensores PyTorch
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.FloatTensor(y_train).view(-1, 1)
    X_val_tensor = torch.FloatTensor(X_val)
    y_val_tensor = torch.FloatTensor(y_val).view(-1, 1)
    
    # Criar DataLoader
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    
    # Inicializar modelo
    n_features = X_train.shape[2]
    model = LSTMModel(
        input_size=n_features, 
        hidden_size=64, 
        num_layers=2, 
        output_size=1
    )
    
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # Loop de treinamento
    train_losses = []
    val_losses = []
    
    for epoch in range(epochs):
        # Treinamento
        model.train()
        epoch_loss = 0
        
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        
        train_losses.append(epoch_loss / len(train_loader))
        
        # Validação
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val_tensor)
            val_loss = criterion(val_outputs, y_val_tensor)
            val_losses.append(val_loss.item())
        
        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{epochs}], Train Loss: {train_losses[-1]:.4f}, Val Loss: {val_losses[-1]:.4f}')
    
    return model, train_losses, val_losses

if __name__ == "__main__":
    # Exemplo de uso
    # from preprocess import load_data, create_features, prepare_sequences
    
    # Carregar e preparar dados
    # df = load_data('../data/raw/superstore_sales.csv')
    # df_processed = create_features(df)
    # X, y = prepare_sequences(df_processed)
    
    # Dividir dados (exemplo)
    # split_idx = int(len(X) * 0.8)
    # X_train, X_val = X[:split_idx], X[split_idx:]
    # y_train, y_val = y[:split_idx], y[split_idx:]
    
    # Treinar modelo
    # model, train_losses, val_losses = train_pytorch_model(X_train, y_train, X_val, y_val)
    # torch.save(model.state_dict(), '../models/pytorch_model.pth')
    print("Modelo PyTorch definido. Execute o código de treinamento com seus dados.")
