import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error

def wmape(y_true, y_pred):
    """Calcula Weighted Mean Absolute Percentage Error"""
    return np.sum(np.abs(y_true - y_pred)) / np.sum(y_true) * 100

def calculate_metrics(y_true, y_pred):
    """Calcula todas as métricas de avaliação"""
    metrics = {
        'WMAPE': wmape(y_true, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
        'MAE': mean_absolute_error(y_true, y_pred),
        'MSE': mean_squared_error(y_true, y_pred)
    }
    return metrics

def plot_predictions(y_true, y_pred, title="Previsão vs Real"):
    """Plota valores reais vs previstos"""
    plt.figure(figsize=(10, 6))
    plt.plot(y_true, label='Real', alpha=0.7)
    plt.plot(y_pred, label='Previsto', alpha=0.7)
    plt.title(title)
    plt.xlabel('Amostras')
    plt.ylabel('Quantidade')
    plt.legend()
    plt.grid(True)
    plt.savefig('../docs/predictions_plot.png')
    plt.close()

def plot_loss_curves(train_loss, val_loss, model_name):
    """Plota curvas de perda do treinamento"""
    plt.figure(figsize=(10, 6))
    plt.plot(train_loss, label='Train Loss')
    plt.plot(val_loss, label='Validation Loss')
    plt.title(f'Curva de Perda - {model_name}')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(f'../docs/{model_name}_loss_curve.png')
    plt.close()

if __name__ == "__main__":
    # Exemplo de uso
    y_true = np.array([10, 20, 30, 40, 50])
    y_pred = np.array([12, 18, 28, 42, 48])
    
    metrics = calculate_metrics(y_true, y_pred)
    print("Métricas de avaliação:")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")
    
    plot_predictions(y_true, y_pred)