import torch
import torch.nn as nn
import torch.optim as optim
import plotly.graph_objects as go
import numpy as np
from dash import Dash, dcc, html, Input, Output, State, callback_context

# --- 1. МОДЕЛЬ ---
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

model = DeepNet()
optimizer = optim.SGD(model.parameters(), lr=0.1)
criterion = nn.MSELoss()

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

# --- 3. DASH ПРИЛОЖЕНИЕ ---
app = Dash(__name__)

SIDEBAR_STYLE = {
    "position": "fixed", "top": 0, "left": 0, "bottom": 0, "width": "22rem",
    "padding": "2rem 1rem", "background-color": "#1a1a1a", "color": "white", "overflow": "auto"
}
CONTENT_STYLE = {
    "margin-left": "23rem", "margin-right": "1rem", "padding": "1rem", "height": "95vh"
}

app.layout = html.Div([
    # Таймер для авто-обучения (по умолчанию отключен)
    dcc.Interval(id='auto-stepper', interval=200, n_intervals=0, disabled=True),

    html.Div([
        html.H2("Neural Vis v6", style={'margin-bottom': '20px'}),
        
        # Кнопка ручного шага
        html.Button("Сделать шаг (Ручной)", id='btn-train', n_clicks=0, 
                    style={'width': '100%', 'padding': '12px', 'background': '#2196F3', 'color': 'white', 'border': 'none', 'cursor': 'pointer', 'font-size': '16px', 'border-radius': '5px', 'margin-bottom': '10px'}),
        
        # Галочка Авто-обучения
        dcc.Checklist(
            id='auto-check',
            options=[{'label': ' Авто-обучение (Run)', 'value': 'on'}],
            value=[],
            style={'font-size': '18px', 'color': '#4CAF50', 'margin-bottom': '15px'}
        ),

        html.Div(id='loss-text', style={'margin': '15px 0', 'font-weight': 'bold', 'color': '#ccc'}),
        
        html.Hr(style={'border-color': '#444'}),
        
        html.Label("Количество связей (Топ %):"),
        dcc.Slider(
            id='conn-slider',
            min=0.1, max=5.0, step=0.1,
            value=0.5,
            marks={0.1: '0.1%', 1: '1%', 2.5: '2.5%', 5: '5%'},
            tooltip={"placement": "bottom", "always_visible": True}
        ),
        
        html.Br(),
        html.Label("Видимость слоёв:"),
        dcc.Checklist(
            id='layer-visibility',
            options=[
                {'label': ' Вход (Input)', 'value': 'input'},
                {'label': ' Скрытый 1 (256)', 'value': 'layer_0'},
                {'label': ' Скрытый 2 (128)', 'value': 'layer_1'},
                {'label': ' Скрытый 3 (64)', 'value': 'layer_2'},
                {'label': ' Выход (Output)', 'value': 'layer_3'},
            ],
            value=['input', 'layer_0', 'layer_1', 'layer_2', 'layer_3'],
            style={'display': 'flex', 'flex-direction': 'column', 'gap': '8px'}
        ),

    ], style=SIDEBAR_STYLE),

    html.Div([
        dcc.Graph(id='3d-network', style={'height': '100%'}, config={'displayModeBar': False})
    ], style=CONTENT_STYLE)
], style={'background-color': 'black'})

# Колбэк для включения/выключения таймера
@app.callback(
    Output('auto-stepper', 'disabled'),
    Input('auto-check', 'value')
)
def toggle_interval(value):
    return not ('on' in value) # Если галочка есть, disabled = False

# Главный колбэк
@app.callback(
    [Output('3d-network', 'figure'), Output('loss-text', 'children')],
    [Input('btn-train', 'n_clicks'),
     Input('auto-stepper', 'n_intervals'), # Триггер от таймера
     Input('layer-visibility', 'value'),
     Input('conn-slider', 'value')],
    [State('3d-network', 'relayoutData')]
)
def update_graph(n_clicks, n_intervals, visible_layers, conn_percent, relayout_data):
    
    # Определяем, кто вызвал обновление
    ctx = callback_context
    trigger_id = ctx.triggered[0]['prop_id'].split('.')[0] if ctx.triggered else None
    
    # Генерируем новые данные каждый раз для живой картинки
    current_input = torch.randn(1, 784)
    current_target = torch.randn(1, 10).softmax(dim=1)
    
    loss_val = 0
    
    # Обучаем (optimizer.step) ТОЛЬКО если нажат "Шаг" или тикает таймер
    # Если мы просто двигаем слайдеры, мы не меняем веса, только прогоняем данные
    if trigger_id in ['btn-train', 'auto-stepper']:
        optimizer.zero_grad()
        out = model(current_input)
        loss = criterion(out, current_target)
        loss.backward()
        optimizer.step()
        loss_val = loss.item()
        status_text = f"Loss: {loss_val:.4f} (Training...)"
    else:
        # Просто Forward pass для отрисовки при смене настроек
        with torch.no_grad():
            model(current_input)
        status_text = "Loss: -- (Paused / Viewing)"

    # 2. ПОСТРОЕНИЕ ГРАФИКА (Standard Plotly Logic)
    fig = go.Figure()
    layer_names = {'input': 'Input', 'layer_0': 'L1', 'layer_1': 'L2', 'layer_2': 'L3', 'layer_3': 'Out'}

    # Узлы
    for key in visible_layers:
        if key not in coords: continue
        x, y, z = coords[key]
        vals = model.activations[key]
        c_min, c_max = vals.min(), vals.max()
        colors = (vals - c_min) / (c_max - c_min) if c_max > c_min else vals

        fig.add_trace(go.Scatter3d(
            x=x, y=y, z=z, mode='markers', name=layer_names[key],
            marker=dict(size=4, color=colors, colorscale='Plasma', opacity=1.0),
            hoverinfo='text', text=[f"{v:.2f}" for v in vals]
        ))

    # Связи
    connections = [
        ('input', 'layer_0', 0), ('layer_0', 'layer_1', 1),
        ('layer_1', 'layer_2', 2), ('layer_2', 'layer_3', 3)
    ]

    for start, end, l_idx in connections:
        if start in visible_layers and end in visible_layers:
            w = model.layers[l_idx].weight.detach().numpy()
            abs_w = np.abs(w)
            limit = np.percentile(abs_w, 100 - conn_percent)
            rows, cols = np.where(abs_w > limit)
            
            if len(rows) > 5000:
                idx = np.random.choice(len(rows), 5000, replace=False)
                rows, cols = rows[idx], cols[idx]

            if len(rows) > 0:
                xs, ys, zs = coords[start]
                xe, ye, ze = coords[end]
                empty = np.full(len(rows), None)
                x_lines = np.column_stack((xs[cols], xe[rows], empty)).flatten()
                y_lines = np.column_stack((ys[cols], ye[rows], empty)).flatten()
                z_lines = np.column_stack((zs[cols], ze[rows], empty)).flatten()

                fig.add_trace(go.Scatter3d(
                    x=x_lines, y=y_lines, z=z_lines,
                    mode='lines',
                    line=dict(color='rgba(255, 255, 255, 0.2)', width=1),
                    hoverinfo='none', showlegend=False
                ))

    # Камера
    camera = dict(eye=dict(x=1.5, y=0.1, z=0.5))
    if relayout_data and 'scene.camera' in relayout_data:
        camera = relayout_data['scene.camera']

    fig.update_layout(
        scene=dict(
            xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False),
            bgcolor='black',
            aspectmode='data',
            camera=camera
        ),
        paper_bgcolor='black',
        margin=dict(l=0, r=0, b=0, t=0),
        uirevision='True'
    )
    
    return fig, status_text

if __name__ == '__main__':
    print("Запуск v6 (Auto-mode). http://localhost:8050")
    app.run(debug=True, host='0.0.0.0', port=8050)