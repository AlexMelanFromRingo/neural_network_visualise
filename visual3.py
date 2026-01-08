import torch
import torch.nn as nn
import torch.optim as optim
import plotly.graph_objects as go
import numpy as np
from dash import Dash, dcc, html, Input, Output, State

# --- 1. МОДЕЛЬ (Та же архитектура) ---
class DeepNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Linear(784, 256),
            nn.Linear(256, 128),
            nn.Linear(128, 64),
            nn.Linear(64, 10)
        ])
        self.relu = nn.ReLU()
        self.activations = {}

    def forward(self, x):
        val = x
        self.activations['input'] = val.detach().numpy().flatten()
        for i, layer in enumerate(self.layers):
            val = layer(val)
            if i < len(self.layers) - 1:
                val = self.relu(val)
            self.activations[f'layer_{i}'] = val.detach().numpy().flatten()
        return val

# Инициализация
model = DeepNet()
optimizer = optim.SGD(model.parameters(), lr=0.15) # Чуть повысил LR для наглядности
criterion = nn.MSELoss()
dummy_input = torch.randn(1, 784)
dummy_target = torch.randn(1, 10).softmax(dim=1)

# --- 2. КООРДИНАТЫ ---
def get_grid_coords(n_nodes, layer_x, rows=None):
    if rows is None: rows = int(np.sqrt(n_nodes))
    cols = n_nodes // rows + (1 if n_nodes % rows != 0 else 0)
    y = np.linspace(-10, 10, cols)
    z = np.linspace(-10, 10, rows)
    yy, zz = np.meshgrid(y, z)
    return np.full(n_nodes, layer_x), yy.flatten()[:n_nodes], zz.flatten()[:n_nodes]

coords = {
    'input': get_grid_coords(784, 0, rows=28),
    'layer_0': get_grid_coords(256, 15, rows=16),
    'layer_1': get_grid_coords(128, 30, rows=16), 
    'layer_2': get_grid_coords(64, 45, rows=8),
    'layer_3': get_grid_coords(10, 60, rows=10)
}

# --- 3. DASH ИНТЕРФЕЙС ---
app = Dash(__name__)

# Стили
SIDEBAR_STYLE = {
    "position": "fixed", "top": 0, "left": 0, "bottom": 0, "width": "20rem",
    "padding": "2rem 1rem", "background-color": "#1a1a1a", "color": "white", "overflow": "auto"
}
CONTENT_STYLE = {
    "margin-left": "21rem", "margin-right": "1rem", "padding": "1rem", "height": "95vh"
}

app.layout = html.Div([
    # Боковая панель
    html.Div([
        html.H2("Neural Vis", style={'margin-bottom': '20px'}),
        
        html.Button("Сделать шаг обучения", id='btn-train', n_clicks=0, 
                    style={'width': '100%', 'padding': '10px', 'background': '#4CAF50', 'color': 'white', 'border': 'none', 'cursor': 'pointer', 'margin-bottom': '20px'}),
        
        html.Div(id='loss-text', style={'margin-bottom': '20px', 'font-weight': 'bold'}),
        
        html.Label("Отображение слоёв:"),
        dcc.Checklist(
            id='layer-visibility',
            options=[
                {'label': ' Вход (Input)', 'value': 'input'},
                {'label': ' Скрытый 1 (256)', 'value': 'layer_0'},
                {'label': ' Скрытый 2 (128)', 'value': 'layer_1'},
                {'label': ' Скрытый 3 (64)', 'value': 'layer_2'},
                {'label': ' Выход (Output)', 'value': 'layer_3'},
            ],
            value=['input', 'layer_0', 'layer_1', 'layer_2', 'layer_3'], # Все включены по умолчанию
            style={'display': 'flex', 'flex-direction': 'column', 'gap': '5px', 'margin-top': '10px'}
        ),
        
        html.Hr(style={'border-color': '#555'}),
        html.P("Управление:", style={'color': '#aaa', 'font-size': '0.9em'}),
        html.Ul([
            html.Li("ЛКМ: Вращение"),
            html.Li("ПКМ: Панорама"),
            html.Li("Колесо: Зум"),
        ], style={'color': '#aaa', 'font-size': '0.9em', 'padding-left': '20px'})
        
    ], style=SIDEBAR_STYLE),

    # Основной контент (График)
    html.Div([
        dcc.Graph(id='3d-network', style={'height': '100%'}, config={'displayModeBar': False})
    ], style=CONTENT_STYLE)
], style={'background-color': 'black'})

@app.callback(
    [Output('3d-network', 'figure'),
     Output('loss-text', 'children')],
    [Input('btn-train', 'n_clicks'),
     Input('layer-visibility', 'value')] # Слушаем изменения чеклиста
)
def update_graph(n_clicks, visible_layers):
    # 1. ШАГ ОБУЧЕНИЯ (только если был клик)
    # В Dash колбэк вызывается при старте, поэтому проверяем n_clicks
    loss_val = 0
    if n_clicks > 0:
        optimizer.zero_grad()
        out = model(dummy_input)
        loss = criterion(out, dummy_target)
        loss.backward()
        optimizer.step()
        loss_val = loss.item()
    else:
        # Первый прогон для инициализации активаций
        with torch.no_grad():
            model(dummy_input)

    # 2. ПОСТРОЕНИЕ СЦЕНЫ
    fig = go.Figure()

    # Словари для маппинга названий
    layer_map = {
        'input': 'Input', 'layer_0': 'Hidden 1', 
        'layer_1': 'Hidden 2', 'layer_2': 'Hidden 3', 'layer_3': 'Output'
    }

    # --- РИСУЕМ УЗЛЫ ---
    for key in visible_layers:
        if key not in coords: continue
        
        x, y, z = coords[key]
        vals = model.activations[key]
        
        # Цвет
        c_min, c_max = vals.min(), vals.max()
        colors = (vals - c_min) / (c_max - c_min + 1e-6) if c_max > c_min else vals
        
        fig.add_trace(go.Scatter3d(
            x=x, y=y, z=z, mode='markers', name=layer_map[key],
            marker=dict(size=4, color=colors, colorscale='Viridis', opacity=0.9),
            hoverinfo='text', text=[f"Val: {v:.2f}" for v in vals]
        ))

    # --- РИСУЕМ СВЯЗИ ---
    # Список соединений: (Start Layer, End Layer, Model Layer Index, Threshold %)
    # Снизил порог (threshold_percent), чтобы линий было больше
    connections = [
        ('input', 'layer_0', 0, 0.2),   # Input -> Hidden 1
        ('layer_0', 'layer_1', 1, 0.3), # Hidden 1 -> Hidden 2
        ('layer_1', 'layer_2', 2, 0.4), # Hidden 2 -> Hidden 3
        ('layer_2', 'layer_3', 3, 0.5)  # Hidden 3 -> Output
    ]

    for start, end, l_idx, thresh_pct in connections:
        # Рисуем связи ТОЛЬКО если оба слоя включены в чеклисте
        if start in visible_layers and end in visible_layers:
            w = model.layers[l_idx].weight.detach().numpy()
            abs_w = np.abs(w)
            
            # Фильтр: берем топ N% самых сильных связей
            # Если связей мало, показываем больше
            limit = np.percentile(abs_w, 100 - (thresh_pct * 100)) # e.g. 99.8 percentile
            
            rows, cols = np.where(abs_w > limit)
            
            # Лимит линий на слой для производительности
            max_lines = 2000
            if len(rows) > max_lines:
                idx = np.random.choice(len(rows), max_lines, replace=False)
                rows, cols = rows[idx], cols[idx]

            if len(rows) > 0:
                xs, ys, zs = coords[start]
                xe, ye, ze = coords[end]
                
                # Массивы координат линий с разрывами (None)
                x_lines, y_lines, z_lines = [], [], []
                
                # Векторизация для скорости (вместо цикла)
                # Создаем массивы с тройками [start, end, None]
                # Это работает быстрее, чем extend в цикле
                empty = np.full(len(rows), None)
                x_lines = np.column_stack((xs[cols], xe[rows], empty)).flatten()
                y_lines = np.column_stack((ys[cols], ye[rows], empty)).flatten()
                z_lines = np.column_stack((zs[cols], ze[rows], empty)).flatten()

                fig.add_trace(go.Scatter3d(
                    x=x_lines, y=y_lines, z=z_lines,
                    mode='lines',
                    # Увеличил прозрачность (0.3) и толщину (2)
                    line=dict(color='rgba(200,200,200,0.3)', width=2),
                    hoverinfo='none', showlegend=False
                ))

    # --- НАСТРОЙКИ КАМЕРЫ И ЛАЯУТА ---
    fig.update_layout(
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            bgcolor='black'
        ),
        paper_bgcolor='black',
        margin=dict(l=0, r=0, b=0, t=0),
        # МАГИЯ: 'dataset' сохраняет камеру при изменении данных
        uirevision='dataset' 
    )
    
    return fig, f"Loss: {loss_val:.5f} (Step {n_clicks})"

if __name__ == '__main__':
    print("Запуск... Перейди на http://localhost:8050")
    app.run(debug=True, host='0.0.0.0', port=8050)