import torch
import torch.nn as nn
import plotly.graph_objects as go
import numpy as np

# 1. Создаем простую модель (Input -> Hidden -> Output)
class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Вход 784 (28*28), Скрытый 16, Выход 10
        self.fc1 = nn.Linear(784, 16)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(16, 10)

    def forward(self, x):
        # Нам нужно сохранить промежуточные значения (активации)
        self.a1 = self.fc1(x)       # Линейный выход скрытого слоя
        self.h1 = self.relu(self.a1)# Активация скрытого слоя
        self.out = self.fc2(self.h1)# Выходной слой
        return self.out

# Инициализируем сеть и создаем фейковые данные (имитация картинки MNIST)
model = SimpleNet()
fake_image = torch.rand(1, 784) # Случайный шум от 0 до 1

# Прогоняем данные (Forward pass)
with torch.no_grad():
    output = model(fake_image)

# --- ПОДГОТОВКА КООРДИНАТ ДЛЯ 3D ---

# Функция для генерации координат узлов
def get_layer_coords(layer_idx, n_nodes, grid_shape=None):
    # X координата - это "глубина" слоя
    x_vals = [layer_idx * 2] * n_nodes # Растягиваем по оси X
    
    if grid_shape: # Если хотим сетку (например, для картинки 28x28)
        rows, cols = grid_shape
        y_vals = np.linspace(-5, 5, rows)
        z_vals = np.linspace(-5, 5, cols)
        yy, zz = np.meshgrid(y_vals, z_vals)
        return x_vals, yy.flatten(), zz.flatten()
    else: # Линейное расположение (для скрытых слоев)
        y_vals = np.zeros(n_nodes)
        z_vals = np.linspace(-4, 4, n_nodes)
        return x_vals, y_vals, z_vals

# Координаты слоев
# Слой 0 (Input): 28x28 сетка
x0, y0, z0 = get_layer_coords(0, 784, grid_shape=(28, 28))
# Слой 1 (Hidden): 16 нейронов в линию
x1, y1, z1 = get_layer_coords(1, 16)
# Слой 2 (Output): 10 нейронов в линию
x2, y2, z2 = get_layer_coords(2, 10)

# --- СБОР ДАННЫХ ОБ АКТИВАЦИЯХ И ВЕСАХ ---

# Нормализуем цвета (0..1) для отрисовки
input_vals = fake_image.numpy().flatten()
hidden_vals = model.h1.numpy().flatten()
# Для скрытого слоя нормализуем, чтобы было красиво (от 0 до 1)
hidden_vals = (hidden_vals - hidden_vals.min()) / (hidden_vals.max() - hidden_vals.min() + 1e-5)
output_vals = output.softmax(dim=1).numpy().flatten() # Softmax для вероятностей

# --- ВИЗУАЛИЗАЦИЯ (PLOTLY) ---

fig = go.Figure()

# Хелпер для рисования нейронов
def add_nodes(fig, x, y, z, val, name):
    fig.add_trace(go.Scatter3d(
        x=x, y=y, z=z,
        mode='markers',
        name=name,
        marker=dict(
            size=5,
            color=val,
            colorscale='Viridis', # Цветовая схема (от фиолетового к желтому)
            opacity=0.8
        ),
        hoverinfo='text',
        text=[f"Val: {v:.2f}" for v in val]
    ))

add_nodes(fig, x0, y0, z0, input_vals, "Input Layer")
add_nodes(fig, x1, y1, z1, hidden_vals, "Hidden Layer")
add_nodes(fig, x2, y2, z2, output_vals, "Output Layer")

# Хелпер для рисования связей (оптимизировано)
def add_edges(fig, x_start, y_start, z_start, x_end, y_end, z_end, weights, threshold=0.1):
    # Plotly тормозит, если добавлять линии по одной. 
    # Трюк: создать один длинный массив с None между сегментами.
    xe, ye, ze = [], [], []
    colors = []
    
    w_np = weights.detach().numpy()
    
    # Проходимся по связям
    # w_np shape: (out_features, in_features)
    rows, cols = w_np.shape
    
    for r in range(rows): # index in next layer
        for c in range(cols): # index in current layer
            w = abs(w_np[r][c])
            if w > threshold: # Рисуем только сильные связи!
                xe.extend([x_start[c], x_end[r], None])
                ye.extend([y_start[c], y_end[r], None])
                ze.extend([z_start[c], z_end[r], None])
                # Просто красим все связи в серый для примера
    
    if xe:
        fig.add_trace(go.Scatter3d(
            x=xe, y=ye, z=ze,
            mode='lines',
            line=dict(color='rgba(100,100,100,0.1)', width=1), # Прозрачные линии
            hoverinfo='none',
            name='Connections'
        ))

# Рисуем связи Input -> Hidden
add_edges(fig, x0, y0, z0, x1, y1, z1, model.fc1.weight, threshold=0.15)
# Рисуем связи Hidden -> Output
add_edges(fig, x1, y1, z1, x2, y2, z2, model.fc2.weight, threshold=0.1)

# Настройки камеры и сцены
fig.update_layout(
    scene=dict(
        xaxis=dict(showbackground=False, showticklabels=False, title='Layers'),
        yaxis=dict(showbackground=False, showticklabels=False, title=''),
        zaxis=dict(showbackground=False, showticklabels=False, title=''),
    ),
    margin=dict(l=0, r=0, b=0, t=0),
    paper_bgcolor='black',
    title="Simple NN 3D Visualization"
)

fig.show()
