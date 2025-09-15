## Классификация лиц персонажей (PyTorch + Torchvision)

Датасет взят с платформы kaggle: https://www.kaggle.com/competitions/one-punch-man/overview

Поддерживаемые модели: `resnet18`, `resnet34`, `mobilenet_v3_small`, `efficientnet_b0`.

### Ключевые возможности
- Бенчмарк нескольких моделей: `--benchmark a,b,c`
- Авто-выбор лучшей модели и финальное дообучение: `--auto_select`
- Размораживание бэкбона, CosineAnnealingLR, label smoothing, early stopping
- Графики: `plots/class_distribution.png`, `plots/loss_acc_<model>.png`
- Сводка: `results.csv`

### Установка (GPU CUDA 12.1)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1  # если политика запрещает, используйте: powershell -ExecutionPolicy Bypass -File .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### Запуск одной модели
```powershell
python neiro_fase.py --model resnet34 --epochs 20
```

### Авто-выбор лучшей модели и длинное обучение
Сначала сравнить несколько моделей, затем дообучить лучшую дольше и сделать сабмишн:
```powershell
python neiro_fase.py --auto_select --benchmark resnet18,resnet34,mobilenet_v3_small,efficientnet_b0 --epochs 3 --epochs_long 20
```
Флаги тонкой настройки:
- `--label_smoothing 0.05`
- `--unfreeze_epoch 1` (когда размораживать бэкбон)
- `--patience 5` (ранняя остановка по валидации)

### Быстрый бенчмарк (sanity check)
```powershell
python neiro_fase.py --benchmark resnet18,resnet34,mobilenet_v3_small --epochs 2 --quick
```

### Результаты и графики
- `results.csv` — сравнение моделей (best_val_acc, last_* метрики)
- `plots/loss_acc_<model>.png` — кривые обучения
- `plots/class_distribution.png` — распределение классов
- Лучший чекпоинт: `model_best_<model>.pth`

### Как добиться высокой точности
- Увеличьте `--epochs_long` (например, 30–50) и/или `--img_size` (256–320)
- Проверьте баланс классов; при сильном дисбалансе используйте `WeightedRandomSampler`
- Используйте GPU и увеличьте `batch_size` до максимально возможного
- Для более высоких результатов попробуйте более мощные модели (`resnet34`, `efficientnet_b0`)

### Лицензия
MIT
