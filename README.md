# Детектор кибербуллинга

Дипломный проект — Алматинский университет энергетики и связи (АУЭС), 2025

Веб-система для автоматического обнаружения кибербуллинга в тексте на основе модели BERT. Текст разбивается на предложения, каждое анализируется отдельно. Интерфейс доступен на русском, английском и казахском языках. Казахский язык поддерживается только в интерфейсе — модель обучена на русских и английских данных.

---

## Структура проекта

```
project/
├── train.py            обучение модели
├── app.py              Flask сервер
├── requirements.txt    зависимости
├── static/
│   └── index.html      веб-интерфейс
├── model/              создаётся после обучения
└── results/            метрики и графики
```

---

## Установка и запуск

Клонировать репозиторий:

```bash
git clone https://github.com/YOUR_USERNAME/cyberbullying-detector.git
cd cyberbullying-detector
```

Создать виртуальное окружение:

```bash
python -m venv venv
venv\Scripts\activate
```

Установить зависимости:

```bash
pip install -r requirements.txt
```

Скачать датасеты с Kaggle и положить в папку проекта:

- `labeled.csv` — https://www.kaggle.com/datasets/blackmoon/russian-language-toxic-comments
- `cyberbullying_tweets.csv` — https://www.kaggle.com/datasets/andrewmvd/cyberbullying-classification

Обучить модель:

```bash
python train.py
```

Запустить сайт:

```bash
python app.py
```

Открыть в браузере: http://localhost:5000

---

## Технологии

| Компонент | Технология |
|---|---|
| Модель | bert-base-multilingual-cased |
| Фреймворк | PyTorch, HuggingFace Transformers |
| Веб-сервер | Python, Flask |
| Фронтенд | HTML, CSS, JavaScript |
| Датасеты | Kaggle |

---

## Датасеты

| Файл | Язык | Строк |
|---|---|---|
| labeled.csv | Русский | ~14 000 |
| cyberbullying_tweets.csv | Английский | ~47 000 |

Итоговая обучающая выборка после балансировки: ~21 600 примеров.

---

## Метрики модели

| Метрика | Значение |
|---|---|
| Accuracy | ~87% |
| F1-score | ~0.87 |
| ROC-AUC | ~0.93 |
| Порог классификации | 0.85 |

---

## Использованная литература

1. Goodfellow I., Bengio Y., Courville A. Deep Learning. MIT Press, 2016.
2. Devlin J. et al. BERT: Pre-training of Deep Bidirectional Transformers. Google AI, 2019.
3. Wolf T. et al. HuggingFace Transformers: State-of-the-Art NLP. EMNLP, 2020.
4. Чио Ч., Фримэн Д. Машинное обучение и безопасность. 2020.
5. Kaggle Inc. Russian Language Toxic Comments Dataset. 2019.

---

## 👨‍💻 Автор

Дипломный проект · АУЭС · 2025
