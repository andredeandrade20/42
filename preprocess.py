import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def load_data(file_path):
    """Carrega os dados do dataset"""
    print("Carregando dados...")
    df = pd.read_csv(file_path, parse_dates=['Order Date'])
    return df

def create_features(df):
    """Cria features para o modelo"""
    print("Criando features...")
    
    # Agregar vendas por produto e semana
    df_agg = df.groupby(['Product ID', pd.Grouper(key='Order Date', freq='W')])['Quantity'].sum().reset_index()
    
    # Features temporais
    df_agg['week_of_year'] = df_agg['Order Date'].dt.isocalendar().week
    df_agg['month'] = df_agg['Order Date'].dt.month
    df_agg['year'] = df_agg['Order Date'].dt.year
    
    # Feriados (lista simplificada)
    holiday_dates = [
        '2022-01-01', '2022-04-21', '2022-05-01', '2022-09-07', 
        '2022-10-12', '2022-11-02', '2022-11-15', '2022-12-25'
    ]
    holiday_dates = pd.to_datetime(holiday_dates)
    df_agg['is_holiday'] = df_agg['Order Date'].isin(holiday_dates).astype(int)
    
    # Lag features
    df_agg['lag_1'] = df_agg.groupby('Product ID')['Quantity'].shift(1)
    df_agg['lag_2'] = df_agg.groupby('Product ID')['Quantity'].shift(2)
    df_agg['lag_3'] = df_agg.groupby('Product ID')['Quantity'].shift(3)
    
    # Média móvel
    df_agg['rolling_mean_4'] = df_agg.groupby('Product ID')['Quantity'].transform(
        lambda x: x.rolling(4, min_periods=1).mean()
    )
    
    # Preencher valores NaN
    df_agg.fillna(0, inplace=True)
    
    return df_agg

def prepare_sequences(df, sequence_length=8):
    """Prepara sequências para modelos de série temporal"""
    print("Preparando sequências...")
    
    products = df['Product ID'].unique()
    sequences = []
    targets = []
    
    for product in products:
        product_data = df[df['Product ID'] == product].sort_values('Order Date')
        
        # Features para o modelo
        features = product_data[['lag_1', 'lag_2', 'lag_3', 'rolling_mean_4', 
                                'week_of_year', 'month', 'is_holiday']].values
        
        # Alvo
        quantity = product_data['Quantity'].values
        
        # Criar sequências
        for i in range(len(product_data) - sequence_length):
            sequences.append(features[i:i+sequence_length])
            targets.append(quantity[i+sequence_length])
    
    return np.array(sequences), np.array(targets)

if __name__ == "__main__":
    # Exemplo de uso
    df = load_data('../data/raw/superstore_sales.csv')
    df_processed = create_features(df)
    sequences, targets = prepare_sequences(df_processed)
    
    print(f"Sequências: {sequences.shape}")
    print(f"Alvos: {targets.shape}")