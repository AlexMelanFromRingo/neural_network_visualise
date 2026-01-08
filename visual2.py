import torch
import torch.nn as nn
import torch.optim as optim
import plotly.graph_objects as go
import numpy as np
from dash import Dash, dcc, html, Input, Output

# --- 1. ОПРЕДЕЛЕНИЕ МОДЕЛИ ---
class DeepNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Архитектура: 784 -> 256 -> 128 -> 64 -> 10
        self.layers = nn.ModuleList([
            nn.Linear(784, 256),
            nn.Linear(256, 128),
            nn.Linear(128, 64),
            nn.Linear(64, 10)
        ])
        self.relu = nn.ReLU()
        self.activations = {} # Сюда будем сохранять значения нейронов

    def forward(self, x):
        val = x
        self.activations['input'] = val.detach().numpy().flatten()
        
        # Проход по слоям
        for i, layer in enumerate(self.layers):
            val = layer(val)
            if i < len(self.layers) - 1: # ReLU для всех, кроме последнего
                val = self.relu(val)
            self.activations[f'layer_{i}'] = val.detach().numpy().flatten()
            
        return val

# Инициализация
model = DeepNet()
optimizer = optim.SGD(model.parameters(), lr=0.1)
criterion = nn.MSELoss()

# Фейковые данные (одна "картинка" и один "ответ")
# В реальности сюда можно подгружать батчи из MNIST
dummy_input = torch.randn(1, 784)
dummy_target = torch.randn(1, 10).softmax(dim=1) # Случайный таргет (one-hot like)

# --- 2. ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ ДЛЯ 3D ---

def get_grid_coords(n_nodes, layer_x, rows=None):
    """Генерирует координаты (y, z) в виде сетки, чтобы слои выглядели красиво"""
    if rows is None:
        # Пытаемся сделать квадратную сетку
        rows = int(np.sqrt(n_nodes))
    
    cols = n_nodes // rows + (1 if n_nodes % rows != 0 else 0)
    
    y = np.linspace(-10, 10, cols)
    z = np.linspace(-10, 10, rows)
    yy, zz = np.meshgrid(y, z)
    
    # Центрируем и выпрямляем
    y_flat = yy.flatten()[:n_nodes]
    z_flat = zz.flatten()[:n_nodes]
    x_flat = np.full(n_nodes, layer_x)
    
    return x_flat, y_flat, z_flat

# Рассчитываем координаты узлов один раз (они не меняются)
coords = {}
# Input (28x28)
coords['input'] = get_grid_coords(784, 0, rows=28)
# Hidden 1 (256 -> 16x16)
coords['layer_0'] = get_grid_coords(256, 15, rows=16)
# Hidden 2 (128 -> 8x16)
coords['layer_1'] = get_grid_coords(128, 30, rows=16) 
# Hidden 3 (64 -> 8x8)
coords['layer_2'] = get_grid_coords(64, 45, rows=8)
# Output (10 -> Линия)
coords['layer_3'] = get_grid_coords(10, 60, rows=10) # Вертикальная линия

# --- 3. DASH ПРИЛОЖЕНИЕ ---

app = Dash(__name__)

app.layout = html.Div([
    html.H2("Neural Network Training Visualizer", style={'color': 'white', 'font-family': 'Arial'}),
    
    html.Div([
        html.Button("Сделать шаг обучения (Backprop)", id='btn-train', n_clicks=0, 
                    style={'fontSize': '20px', 'padding': '10px', 'background-color': '#4CAF50', 'color': 'white', 'border': 'none', 'cursor': 'pointer'}),
        html.Span(id='loss-text', style={'margin-left': '20px', 'color': 'white', 'fontSize': '18px'})
    ], style={'margin-bottom': '10px'}),

    dcc.Graph(id='3d-network', style={'height': '85vh'})
], style={'backgroundColor': '#111111', 'padding': '20px'})

@app.callback(
    [Output('3d-network', 'figure'),
     Output('loss-text', 'children')],
    Input('btn-train', 'n_clicks')
)
def update_graph(n_clicks):
    # 1. ШАГ ОБУЧЕНИЯ
    # Обнуляем градиенты, делаем проход, считаем ошибку, обновляем веса
    optimizer.zero_grad()
    output = model(dummy_input)
    loss = criterion(output, dummy_target)
    loss.backward()
    optimizer.step()
    
    current_loss = loss.item()

    # 2. ПОСТРОЕНИЕ ГРАФИКА
    fig = go.Figure()
    
    # Рисуем узлы (Nodes)
    # Определяем порядок ключей для цикла
    layer_keys = ['input', 'layer_0', 'layer_1', 'layer_2', 'layer_3']
    names = ['Input (784)', 'Hidden 1 (256)', 'Hidden 2 (128)', 'Hidden 3 (64)', 'Output (10)']
    
    for key, name in zip(layer_keys, names):
        x, y, z = coords[key]
        vals = model.activations[key]
        
        # Нормализация цвета для красоты
        if vals.max() - vals.min() > 0:
            colors = (vals - vals.min()) / (vals.max() - vals.min())
        else:
            colors = vals

        fig.add_trace(go.Scatter3d(
            x=x, y=y, z=z, mode='markers', name=name,
            marker=dict(size=4, color=colors, colorscale='Viridis', opacity=0.9),
            hoverinfo='text', text=[f"Val: {v:.2f}" for v in vals]
        ))

    # Рисуем связи (Edges) - САМАЯ СЛОЖНАЯ ЧАСТЬ
    # Чтобы не убить браузер, рисуем только ТОП сильных связей
    
    # Пары слоев: (Откуда, Куда, Индекс слоя в модели, Порог фильтрации)
    connections = [
        ('input', 'layer_0', 0, 0.05), # Оч. высокий порог, т.к. связей 200к
        ('layer_0', 'layer_1', 1, 0.08),
        ('layer_1', 'layer_2', 2, 0.1),
        ('layer_2', 'layer_3', 3, 0.15)
    ]

    for start_key, end_key, layer_idx, threshold_percent in connections:
        weights = model.layers[layer_idx].weight.detach().numpy() # Shape: (Out, In)
        
        # Определяем абсолютный порог веса для отсечения
        # Оставляем только топ % самых сильных связей
        abs_weights = np.abs(weights)
        threshold_val = np.percentile(abs_weights, 100 - (threshold_percent * 100)) # e.g. 99th percentile
        
        # Координаты
        x_start, y_start, z_start = coords[start_key]
        x_end, y_end, z_end = coords[end_key]
        
        xe, ye, ze = [], [], []
        
        # Проходимся по весам (оптимизировано)
        # Находим индексы, где вес выше порога
        rows, cols = np.where(abs_weights > 0.15) # Статический порог 0.15 для скорости, можно менять
        
        # Чтобы не перегрузить, ограничиваем макс кол-во линий на слой (например, 3000)
        if len(rows) > 3000:
            indices = np.random.choice(len(rows), 3000, replace=False)
            rows = rows[indices]
            cols = cols[indices]

        for r, c in zip(rows, cols):
            xe.extend([x_start[c], x_end[r], None])
            ye.extend([y_start[c], y_end[r], None])
            ze.extend([z_start[c], z_end[r], None])
            
        fig.add_trace(go.Scatter3d(
            x=xe, y=ye, z=ze, mode='lines',
            line=dict(color='rgba(200,200,200,0.15)', width=1),
            hoverinfo='none', showlegend=False
        ))

    fig.update_layout(
        scene=dict(
            xaxis=dict(showbackground=False, showticklabels=False, title='Layers'),
            yaxis=dict(showbackground=False, showticklabels=False, title=''),
            zaxis=dict(showbackground=False, showticklabels=False, title=''),
            bgcolor='black'
        ),
        paper_bgcolor='#111111',
        margin=dict(l=0, r=0, b=0, t=0),
        legend=dict(font=dict(color='white'))
    )
    
    return fig, f"Loss: {current_loss:.6f} (Step {n_clicks})"

if __name__ == '__main__':
    # В новых версиях Dash используем .run() вместо .run_server()
    print("Сервер запущен! Открой в браузере Windows: http://localhost:8050")
    print("Не закрывай это окно, пока работаешь с графиком.")
    app.run(debug=True, host='0.0.0.0', port=8050)