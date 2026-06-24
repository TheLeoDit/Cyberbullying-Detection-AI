# 🛡️ Жасанды интеллект негізінде кибербуллингті анықтау жүйесі

> Система автоматического обнаружения кибербуллинга на основе Multilingual BERT  
> Дипломный проект · Алматинский университет энергетики и связи (АУЭС) · 2025

---

## 📌 О проекте

Веб-система которая анализирует текст на русском и английском языке и определяет наличие кибербуллинга. Текст разбивается на предложения и каждое классифицируется отдельно с помощью обученной модели BERT.

**Интерфейс доступен на трёх языках:** Русский · English · Қазақша

> ⚠️ Казахский язык доступен только в интерфейсе. Модель обучена на русских и английских данных.

---

## 🏗️ Структура проекта

```
project/
├── train.py              ← обучение модели BERT
├── app.py                ← Flask веб-сервер
├── requirements.txt      ← зависимости Python
├── static/
│   └── index.html        ← веб-интерфейс (RU/EN/KZ)
├── model/                ← создаётся после обучения
└── results/
    ├── plots/            ← confusion matrix, ROC-кривая
    └── training_summary.json
```

---

## ⚙️ Установка и запуск

### 1. Клонируй репозиторий

```bash
git clone https://github.com/YOUR_USERNAME/cyberbullying-detector.git
cd cyberbullying-detector
```

### 2. Создай виртуальное окружение

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### 3. Установи зависимости

```bash
pip install -r requirements.txt
```

### 4. Скачай датасеты (положи в папку проекта)

| Файл | Ссылка | Язык |
|------|--------|------|
| `labeled.csv` | [Kaggle — Russian Toxic Comments](https://www.kaggle.com/datasets/blackmoon/russian-language-toxic-comments) | 🇷🇺 Русский |
| `cyberbullying_tweets.csv` | [Kaggle — Cyberbullying Classification](https://www.kaggle.com/datasets/andrewmvd/cyberbullying-classification) | 🇬🇧 Английский |

### 5. Обучи модель

```bash
python train.py
```

Время обучения: ~2-3 часа на CPU, ~20-30 минут на GPU.

### 6. Запусти сайт

```bash
python app.py
```

Открой в браузере: **http://localhost:5000**

---

## 🤖 Модель и технологии

### Архитектура

```
Пользователь вводит текст
        ↓
Flask (app.py) разбивает на предложения
        ↓
BERT токенизатор → до 128 токенов
        ↓
bert-base-multilingual-cased → вероятность [0..1]
        ↓
Порог 0.85 → Буллинг / Безопасно
        ↓
Итоговый вердикт + % буллинга
```

### Стек технологий

| Компонент | Технология |
|---|---|
| Модель | `bert-base-multilingual-cased` |
| Фреймворк | PyTorch + HuggingFace Transformers |
| Веб-сервер | Python Flask |
| Фронтенд | HTML + CSS + JavaScript |
| Датасеты | Kaggle (RU + EN) |

---

## 📊 Датасеты

| Датасет | Язык | Строк |
|---|---|---|
| Russian Toxic Comments (`labeled.csv`) | 🇷🇺 Русский | ~14 000 |
| Cyberbullying Tweets (`cyberbullying_tweets.csv`) | 🇬🇧 Английский | ~47 000 |

После балансировки итоговая обучающая выборка: **~21 600 примеров** (50% безопасных / 50% буллинг)

---

## 📈 Метрики модели

| Метрика | Значение |
|---|---|
| Accuracy | ~87% |
| F1-score | ~0.87 |
| ROC-AUC | ~0.93 |
| Порог классификации | 0.85 |

---

## 🌐 Функциональность сайта

- ✅ Анализ текста по предложениям
- ✅ Поддержка русского и английского языков
- ✅ Интерфейс на трёх языках (RU / EN / ҚАЗ)
- ✅ Четыре уровня вердикта (безопасно / внимание / опасно / критично)
- ✅ Вероятность буллинга для каждого предложения
- ✅ Мгновенное переключение языка интерфейса

---

## 📚 Использованная литература

1. Goodfellow I., Bengio Y., Courville A. Deep Learning. – MIT Press, 2016.
2. Devlin J. et al. BERT: Pre-training of Deep Bidirectional Transformers. – Google AI, 2019.
3. Wolf T. et al. HuggingFace Transformers: State-of-the-Art NLP. – EMNLP, 2020.
4. Чио Ч., Фримэн Д. Машинное обучение и безопасность. – 2020.
5. Kaggle Inc. Russian Language Toxic Comments Dataset. – 2019.

---

## 👨‍💻 Автор

Дипломный проект · АУЭС · 2025
