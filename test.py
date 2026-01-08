import torch
import time

def stress_test_vram(size_gb=12, iterations=5):
    """
    size_gb: Сколько ГБ памяти выделить (у тебя 16 ГБ, давай проверим 12-14, 
             чтобы оставить место под систему и не упасть сразу).
    iterations: Сколько циклов записи/чтения сделать.
    """
    
    if not torch.cuda.is_available():
        print("❌ CUDA недоступна. Проверь драйверы или установку PyTorch.")
        return

    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(device)
    print(f"🖥️ GPU: {props.name} | VRAM Total: {props.total_memory / 1024**3:.2f} GB")

    # Вычисляем размер тензора (float32 = 4 байта на число)
    # size_gb * 1024^3 байт / 4 байта = количество элементов
    num_elements = int(size_gb * (1024**3) / 4)
    
    print(f"⏳ Выделение {size_gb} GB VRAM...")
    
    try:
        # 1. Аллокация памяти
        x = torch.empty(num_elements, dtype=torch.float32, device=device)
        y = torch.empty(num_elements, dtype=torch.float32, device=device)
        
        print("✅ Память выделена. Начинаем стресс-тест...")
        
        for i in range(iterations):
            print(f"🔄 Итерация {i+1}/{iterations}...", end="")
            
            # 2. Запись паттерна (случайные числа)
            # Используем разные операции, чтобы нагрузить шину
            x.normal_(mean=0.0, std=1.0) 
            y.copy_(x) # Копирование (проверка шины внутри GPU)
            
            # 3. Математическая нагрузка (проверка ALU/Tensor Cores)
            # Легкая операция, чтобы проверить стабильность значений
            y = y * 1.000001 
            y = y / 1.000001
            
            # 4. Проверка целостности
            # Сравниваем x и y. Должны быть (почти) равны с учетом погрешности float
            if not torch.allclose(x, y, atol=1e-5):
                print("\n❌ ОШИБКА: Данные повреждены! Возможна проблема с VRAM или GPU.")
                # Выводим разницу для диагностики
                diff = (x - y).abs().max().item()
                print(f"Максимальное отклонение: {diff}")
                del x, y
                torch.cuda.empty_cache()
                return
            
            print(" OK")
            
        print("\n🎉 ТЕСТ ПРОЙДЕН: Ошибок памяти и вычислений не обнаружено.")
        
    except RuntimeError as e:
        print(f"\n💥 Runtime Error (часто OOM - Out Of Memory, если переборщил с объемом): {e}")
    except Exception as e:
        print(f"\n💥 Неизвестная ошибка: {e}")
    finally:
        # Очистка
        if 'x' in locals(): del x
        if 'y' in locals(): del y
        torch.cuda.empty_cache()

# Запуск: тестируем 12 ГБ (безопасно для 16 ГБ карты с работающим GUI винды)
if __name__ == "__main__":
    stress_test_vram(size_gb=6, iterations=10)
