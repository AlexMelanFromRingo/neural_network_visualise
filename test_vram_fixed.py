import torch
import gc

def stress_test_vram(size_gb=5, iterations=10):
    """
    size_gb=5: Создаст два тензора по 5 ГБ. Итого 10 ГБ.
    Это оставит ~6 ГБ свободными для Windows, браузера и WSL, 
    чтобы система не зависла.
    """
    
    if not torch.cuda.is_available():
        print("❌ CUDA недоступна.")
        return

    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(device)
    print(f"🖥️ GPU: {props.name} | VRAM Total: {props.total_memory / 1024**3:.2f} GB")

    # Чистим мусор от прошлых падений
    gc.collect()
    torch.cuda.empty_cache()

    num_elements = int(size_gb * (1024**3) / 4)
    
    print(f"⏳ Выделение {size_gb*2} GB VRAM (2 тензора по {size_gb} GB)...")
    
    try:
        # 1. Аллокация (займет 10 ГБ)
        x = torch.empty(num_elements, dtype=torch.float32, device=device)
        y = torch.empty(num_elements, dtype=torch.float32, device=device)
        
        print(f"✅ Память выделена. Занято: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
        
        for i in range(iterations):
            print(f"🔄 Итерация {i+1}/{iterations}...", end="")
            
            # 2. Заполнение (In-place)
            x.normal_(mean=0.0, std=1.0) 
            y.copy_(x) 
            
            # 3. Математика (СТРОГО In-place, через mul_ и div_)
            # Это не создает новые тензоры, а меняет ячейки памяти в существующем y
            y.mul_(1.000001) 
            y.div_(1.000001)
            
            # 4. Проверка
            if not torch.allclose(x, y, atol=1e-5):
                print("\n❌ ОШИБКА: Данные повреждены!")
                return
            
            print(" OK")
            
        print("\n🎉 ТЕСТ ПРОЙДЕН: VRAM работает идеально.")
        
    except RuntimeError as e:
        print(f"\n💥 Ошибка: {e}")
    finally:
        del x
        del y
        torch.cuda.empty_cache()

if __name__ == "__main__":
    stress_test_vram(size_gb=5, iterations=20)
