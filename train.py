import os
import re
import sys
import json
import time
import random
import logging
import warnings
from datetime import datetime
from typing import List, Tuple, Dict, Optional

warnings.filterwarnings("ignore")


import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
from torch.utils.data import Dataset

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


MODEL_NAME      = "bert-base-multilingual-cased"
MODEL_SAVE_PATH = "./model"
RESULTS_PATH    = "./results"
PLOTS_PATH      = os.path.join(RESULTS_PATH, "plots")
LOGS_PATH       = os.path.join(RESULTS_PATH, "logs")

MAX_LEN         = 128
BATCH_SIZE      = 16
EVAL_BATCH_SIZE = 32
EPOCHS          = 3
LEARNING_RATE   = 2e-5
WEIGHT_DECAY    = 0.01
WARMUP_RATIO    = 0.1
DROPOUT_RATE    = 0.1

SEED            = 42
TEST_SIZE       = 0.20
VAL_SIZE        = 0.10
MAX_SAMPLES_RU  = 7000
MAX_SAMPLES_EN  = 6000

DECISION_THRESHOLD = 0.50


HF_RUSSIAN_DATASETS = [
    {
        "name":      "tatiana-merz/russian-hate-speech",
        "text_col":  "text",
        "label_col": "label",
        "positive":  [1, "1", "hate", "toxic", "True", "true"],
    },
    {
        "name":      "Den4ikAI/russian_toxicity_classifier",
        "text_col":  "text",
        "label_col": "toxic",
        "positive":  [1, "1", "true", "True", "toxic"],
    },
    {
        "name":      "IlyaGusev/ru_stackoverflow",
        "text_col":  "body",
        "label_col": None,
        "positive":  [],
    },
]



def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def create_directories() -> None:
    for path in [RESULTS_PATH, PLOTS_PATH, LOGS_PATH, MODEL_SAVE_PATH]:
        os.makedirs(path, exist_ok=True)



RU_SAFE_EVERYDAY = [
    "Привет, как дела?", "Надеюсь у тебя всё хорошо!", "Увидимся завтра на встрече.",
    "Спасибо за помощь, очень выручил.", "Ты отлично справился с задачей!",
    "Давай встретимся в кафе в пятницу?", "Как прошёл твой день?",
    "Сегодня отличная погода, давай погуляем.", "Поздравляю с днём рождения!",
    "Ты очень талантливый человек.", "Рад тебя видеть снова.",
    "Спокойной ночи, увидимся завтра.", "Ты хорошо выглядишь сегодня.",
    "Молодец, продолжай в том же духе!", "Как твои родители поживают?",
    "Отличная работа, горжусь тобой!", "Давай помогу тебе с этим.",
    "Ты всегда можешь на меня рассчитывать.", "Всё получится, не переживай.",
    "Вместе мы справимся с любой задачей.", "Сегодня у нас собрание в 15:00.",
    "Не забудь взять документы с собой.", "Завтра сдаём проект, всё готово?",
    "Пожалуйста, перезвони мне когда будет время.", "Удачи на экзамене!",
    "Ты умный и способный, всё сдашь.", "Кстати, слышал новость о проекте?",
    "Встреча перенесена на следующую неделю.", "Пришли мне файл когда будет готово.",
    "Как тебе новый фильм? Мне понравился.", "Давно не виделись, как ты?",
    "Сегодня интересная лекция была.", "Ты правильно всё понял, молодец.",
    "Помогите пожалуйста разобраться с заданием.", "Спасибо за понимание.",
    "Желаю тебе успехов в учёбе!", "Хорошего тебе дня!",
    "Береги себя и будь здоров.", "Ты лучший друг, что у меня есть.",
    "Рад что мы познакомились.", "Пойдём вместе на концерт?",
    "Отдохни, ты заслужил это.", "Всё будет хорошо, обещаю.",
    "Позвони маме, она беспокоится.", "Ты справишься, я в тебя верю.",
    "Давай обсудим это спокойно.", "Мне нравится как ты думаешь.",
    "Ты очень внимательный человек.", "Не торопись, всё успеешь.",
    "Как твой новый проект продвигается?", "Сегодня приготовил ужин, приходи.",
]

RU_SAFE_WORK = [
    "Ты хорошо разбираешься в этой теме.", "Уважаю твою точку зрения.",
    "Давай договоримся на выходных встретиться.", "Слушай, у тебя есть время поговорить?",
    "Поддерживаю тебя в этом решении.", "Ты принял правильное решение.",
    "Не беспокойся, я помогу тебе.", "Звони в любое время, я рядом.",
    "Твоя работа очень впечатляет!", "Рад слышать тебя снова.",
    "Как прошёл отпуск? Расскажи!", "Всё готово к презентации.",
    "Спасибо что остался рядом в трудный момент.", "Ты очень добрый человек.",
    "Надеюсь на нашу дальнейшую дружбу.", "Жду тебя завтра в офисе.",
    "Отправил тебе письмо, проверь почту.", "Сегодня хорошо поработали!",
    "Ты сделал всё правильно.", "Продолжай работать в этом направлении.",
    "Отличный результат за такое короткое время!", "Горжусь твоими успехами.",
    "Нужно обсудить детали проекта на встрече.", "Отчёт готов, можем презентовать.",
    "Спасибо за оперативный ответ!", "Коллеги высоко оценили твою работу.",
    "Ты профессионально подошёл к задаче.", "Предлагаю рассмотреть альтернативный вариант.",
    "Давай запланируем звонок на завтра.", "Документация оформлена корректно.",
    "Результаты тестирования превзошли ожидания.", "Клиент доволен финальным продуктом.",
    "Хорошая идея, стоит её проработать.", "Приятно работать с таким профессионалом.",
    "Твой вклад в проект неоценим.", "Рекомендую тебя как отличного специалиста.",
    "Продуктивная получилась встреча.", "Задача выполнена в срок, отличная работа.",
    "Команда справилась лучше всех ожиданий.", "Ты грамотно расставил приоритеты.",
    "Система работает стабильно после твоих правок.", "Баг исправлен, спасибо за быстрый фикс.",
    "Интерфейс интуитивно понятен, UX на высоте.", "Архитектура решения выглядит надёжно.",
    "Хорошая документация облегчает поддержку.", "Задачи распределены, начинаем спринт.",
    "Тесты проходят, деплой можно запускать.", "Ревью кода займёт немного времени.",
    "Пул-реквест одобрен, мержим в мастер.", "Без тебя этот проект не получился бы.",
]

RU_SAFE_SOCIAL = [
    "Вчера посмотрел интересный документальный фильм.",
    "Книга оказалась захватывающей, рекомендую.",
    "В выходные ездили на природу, отдохнули хорошо.",
    "Новый ресторан в центре очень понравился.",
    "Концерт был замечательным, артисты постарались.",
    "Погода наконец-то улучшилась, можно гулять.",
    "Выставка в музее произвела большое впечатление.",
    "Спортзал помогает снять стресс после работы.",
    "Готовлю новый рецепт, получается вкусно.",
    "Утренняя пробежка заряжает энергией на весь день.",
    "Изучаю новый язык программирования, интересно.",
    "Курс очень структурированный и понятный.",
    "Преподаватель объясняет доступно и интересно.",
    "Библиотека рядом с домом, удобно брать книги.",
    "Волонтёрство даёт ощущение нужности.",
    "Путешествие расширяет кругозор и меняет взгляды.",
    "Семейный ужин — лучшее время для общения.",
    "Дети растут так быстро, надо ценить каждый момент.",
    "Друзья поддержали в трудную минуту.",
    "Маленькие радости делают жизнь лучше.",
    "Утренний кофе — маленькое удовольствие каждого дня.",
    "Соседи попросили помочь с переездом, не отказал.",
    "Пёс каждый раз встречает с радостью.",
    "Новый альбом любимой группы вышел отличным.",
    "Спасибо всем кто поздравил с праздником.",
    "Хобби помогает переключиться от рабочих дел.",
    "Лето — время новых впечатлений и знакомств.",
    "Зима красива когда лежит свежий снег.",
    "Осень — моё любимое время года.",
    "Весна пришла, настроение сразу поднялось.",
]

RU_BULLY_INSULTS = [
    "Ты полный идиот и неудачник.", "Тебя никто не любит и не уважает.",
    "Убирайся отсюда, ты здесь лишний.", "Ты самый тупой человек которого я знаю.",
    "Все смеются над тобой за спиной.", "Ты позоришь всю нашу группу.",
    "Лучше бы ты вообще не рождался.", "Ты ни на что не способен.",
    "Твоя жизнь ничего не стоит.", "Все тебя ненавидят в нашем классе.",
    "Ты жирный урод, посмотри на себя.", "Никто не хочет с тобой общаться.",
    "Ты отвратительный и противный человек.", "Таких как ты надо гнать отовсюду.",
    "Ты тупица и будешь неудачником всю жизнь.", "Заткнись уже, никому не интересно.",
    "Ты выглядишь как бомж, одень нормально.", "Тебе незачем здесь находиться.",
    "Все видят что ты ничтожество.", "Лузер по жизни, ничего не добьёшься.",
    "Ты безнадёжный дурак.", "Такие как ты не заслуживают уважения.",
    "Ты жалкий и слабый человечишка.", "Все давно поняли что ты ноль.",
    "Пора бы осознать что ты никчёмен.", "Ты отстой и всегда им был.",
    "Заткнись навсегда, твоё мнение никому не важно.", "Ты омерзителен своим поведением.",
    "Ты вечно всё делаешь неправильно.", "Посмотри на себя — полное убожество.",
    "Ты самый отвратительный тип что я видел.", "Все вокруг обсуждают как ты ужасен.",
    "Ты неудача которая тянет всех вниз.", "Твоя тупость не знает границ.",
    "Урод, убирайся из нашей компании.", "Ты не человек, а недоразумение.",
    "Все жалеют что знают тебя.", "Ты злобный и противный тип.",
    "Никто не берёт тебя в расчёт.", "Ты несёшь только проблемы своим присутствием.",
    "Ты хуже всех в этой группе.", "Твоё место — на помойке.",
    "Ты трус, боишься всего на свете.", "Все осуждают тебя и смеются.",
    "Убогий лузер без будущего.", "Ты отброс общества.",
    "Никто не хочет тебя слышать и видеть.", "Ты червяк а не человек.",
    "Проваливай и не возвращайся.", "Ты ничтожество без малейших перспектив.",
]

RU_BULLY_THREATS = [
    "Мы напишем всем какой ты на самом деле.",
    "Я расскажу всем твои секреты.",
    "Тебя скоро выгонят за твою тупость.",
    "Удали свои аккаунты, ты позоришь себя.",
    "Смотри что будет если расскажешь.",
    "Никто не придёт на твой день рождения.",
    "Над тобой смеётся весь интернет.",
    "Твои родители стыдятся тебя.",
    "Подобных тебе нужно изолировать.",
    "Гореть тебе в аду за твои поступки.",
    "Унижать таких как ты — одно удовольствие.",
    "Ты мразь и все об этом знают.",
    "Тварь, не смей мне писать.",
    "Позор на твою голову.",
    "Мы все против тебя, ты один.",
    "Скоро тебе будет очень плохо.",
    "Пожалеешь что вообще сюда пришёл.",
    "Тебя выгонят из группы за поведение.",
    "Расскажем директору что ты за человек.",
    "Опубликуем твои личные фото везде.",
    "Ты пожалеешь что связался с нами.",
    "Скинем всем твою переписку.",
    "Будешь делать что говорим или пожалеешь.",
    "Твоя репутация будет уничтожена.",
    "Мы найдём способ тебе отомстить.",
    "Не думай что тебе это сойдёт с рук.",
    "Все узнают что ты за личность.",
    "Ты сам виноват в том что сейчас происходит.",
    "Следующий раз будет хуже, предупреждаю.",
    "Знаем где ты живёшь, имей в виду.",
]

RU_BULLY_EXCLUSION = [
    "Ты всегда всё портишь своим присутствием.",
    "Ты трус и слабак, все это знают.",
    "Ты мусор и так тебя все воспринимают.",
    "Ты недостоин находиться среди нормальных людей.",
    "Убогий нытик, надоело тебя слушать.",
    "Тебя нигде не хотят видеть.",
    "Мы не хотим тебя видеть в нашей компании.",
    "Иди играй один, ты нам мешаешь.",
    "С тобой никто не хочет сидеть рядом.",
    "Тебя не позовут на нашу вечеринку.",
    "В нашей группе тебе не место.",
    "Все специально избегают тебя.",
    "Никто не отвечает тебе намеренно.",
    "Тебя игнорируют потому что ты раздражаешь.",
    "Скинулись и не позвали тебя специально.",
    "На твои сообщения никто не будет отвечать.",
    "Тебя вычеркнули из всех списков.",
    "Ты изгой и все так считают.",
    "Никто не скучает когда тебя нет.",
    "Твой уход никто не заметил бы.",
    "Без тебя всем было лучше.",
    "Ты лишний в любой компании.",
    "Тебя терпят только из вежливости.",
    "Никто не считает тебя своим другом.",
    "Все притворяются что ты им нравишься.",
    "На самом деле ты никому не нужен.",
    "Твои так называемые друзья смеются над тобой.",
    "Тебя жалеют а не уважают.",
    "Ты обуза для всех вокруг.",
    "Все рады когда ты наконец уходишь.",
]

RU_SAFE_ALL  = RU_SAFE_EVERYDAY + RU_SAFE_WORK + RU_SAFE_SOCIAL
RU_BULLY_ALL = RU_BULLY_INSULTS + RU_BULLY_THREATS + RU_BULLY_EXCLUSION


def get_builtin_russian_data() -> Tuple[List[str], List[int]]:
    """
    Возвращает встроенную коллекцию русскоязычных размеченных примеров.
    Используется как резервный источник данных.
    """
    texts, labels = [], []
    for t in RU_SAFE_ALL:
        texts.append(t); labels.append(0)
    for t in RU_BULLY_ALL:
        texts.append(t); labels.append(1)

    multiplier = max(1, 2000 // len(texts))
    texts  = texts  * multiplier
    labels = labels * multiplier

    combined = list(zip(texts, labels))
    random.seed(SEED)
    random.shuffle(combined)
    combined = combined[:2000]
    texts, labels = zip(*combined)
    return list(texts), list(labels)




def clean_text(text: str) -> str:
    """Предобработка текста: удаление HTML, URL, нормализация пробелов."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:512] if len(text) > 512 else text


def load_russian_hf_dataset() -> Tuple[List[str], List[int]]:
    
    csv_path = "labeled.csv"
    if os.path.exists(csv_path):
        logger.info(f"[+] Найден русский датасет: {csv_path}")
        try:
            df = pd.read_csv(csv_path, encoding="utf-8")
        except UnicodeDecodeError:
            df = pd.read_csv(csv_path, encoding="cp1251")

        logger.info(f"  Колонки: {df.columns.tolist()}")

        # Определяем колонки
        text_col  = "comment" if "comment" in df.columns else df.columns[0]
        label_col = "toxic"   if "toxic"   in df.columns else df.columns[1]

        df = df[[text_col, label_col]].dropna().copy()
        df.columns = ["text", "label"]
        df["text"]  = df["text"].apply(clean_text)
        df = df[df["text"].str.len() >= 5]

        try:
            df["label"] = df["label"].astype(float).astype(int)
        except Exception:
            positive = {"1", "true", "True", "toxic", "yes", "1.0"}
            df["label"] = df["label"].astype(str).str.strip().isin(positive).astype(int)

        safe_n  = (df["label"] == 0).sum()
        bully_n = (df["label"] == 1).sum()
        n = min(safe_n, bully_n, MAX_SAMPLES_RU)

        logger.info(f"  Безопасных: {safe_n} | Токсичных: {bully_n}")

        if n >= 100:
            df_bal = pd.concat([
                df[df["label"] == 0].sample(n, random_state=SEED),
                df[df["label"] == 1].sample(n, random_state=SEED),
            ]).sample(frac=1, random_state=SEED).reset_index(drop=True)
            logger.info(f"[+] Русский датасет (labeled.csv): {len(df_bal)} строк ({n} + {n})")
            return df_bal["text"].tolist(), df_bal["label"].tolist()
        else:
            logger.warning("  Мало данных в labeled.csv, пробуем HuggingFace.")

    
    try:
        from datasets import load_dataset
    except ImportError:
        logger.warning("Библиотека 'datasets' не установлена. Запусти: pip install datasets")
        logger.warning("Используем встроенный русский датасет.")
        return get_builtin_russian_data()

    
    dataset_configs = [
        ("s-nlp/russian_toxicity_classifier", "train", "text", "toxic"),
        ("tatiana-merz/russian-hate-speech",  "train", "text", "label"),
        ("IlyaGusev/pikabu",                  "train", "body", None),
    ]

    for ds_name, split, text_col, label_col in dataset_configs:
        try:
            logger.info(f"  Пробуем датасет: {ds_name}")
            dataset = load_dataset(ds_name, split=split, trust_remote_code=True)
            df = dataset.to_pandas()
            logger.info(f"  Загружено {len(df)} строк. Колонки: {df.columns.tolist()}")

            
            if text_col not in df.columns:
                for c in df.columns:
                    if c.lower() in ("text", "comment", "message", "body", "content"):
                        text_col = c
                        break

            if label_col and label_col not in df.columns:
                for c in df.columns:
                    if c.lower() in ("toxic", "label", "class", "target", "is_toxic"):
                        label_col = c
                        break

            if text_col not in df.columns:
                logger.warning(f"  Колонка текста не найдена, пропускаем {ds_name}")
                continue

            if label_col is None or label_col not in df.columns:
                logger.warning(f"  Колонка меток не найдена, пропускаем {ds_name}")
                continue

            df = df[[text_col, label_col]].dropna().copy()
            df.columns = ["text", "label"]
            df["text"] = df["text"].apply(clean_text)
            df = df[df["text"].str.len() >= 5]

            
            unique_vals = df["label"].unique()
            logger.info(f"  Уникальные метки: {unique_vals[:10]}")

            try:
                df["label"] = df["label"].astype(float).astype(int)
            except Exception:
                positive = {"1", "true", "True", "toxic", "yes", "hate", "1.0", "TOXIC"}
                df["label"] = df["label"].astype(str).str.strip().isin(positive).astype(int)

            safe_n  = (df["label"] == 0).sum()
            bully_n = (df["label"] == 1).sum()
            logger.info(f"  Безопасных: {safe_n} | Токсичных: {bully_n}")

            if min(safe_n, bully_n) < 100:
                logger.warning(f"  Мало данных в {ds_name}, пробуем следующий.")
                continue

            
            n = min(safe_n, bully_n, MAX_SAMPLES_RU)
            df_bal = pd.concat([
                df[df["label"] == 0].sample(n, random_state=SEED),
                df[df["label"] == 1].sample(n, random_state=SEED),
            ]).sample(frac=1, random_state=SEED).reset_index(drop=True)

            logger.info(f"[+] Русский датасет (HF): {len(df_bal)} строк ({n} + {n})")
            return df_bal["text"].tolist(), df_bal["label"].tolist()

        except Exception as e:
            logger.warning(f"  Не удалось загрузить {ds_name}: {e}")
            continue

    logger.warning("Все HF датасеты недоступны. Используем встроенный датасет.")
    return get_builtin_russian_data()


def load_kaggle_english_dataset() -> Tuple[List[str], List[int]]:
    csv_path = "cyberbullying_tweets.csv"

    if not os.path.exists(csv_path):
        logger.warning("cyberbullying_tweets.csv не найден — английские данные пропущены.")
        return [], []

    logger.info(f"[+] Загружаем английский датасет: {csv_path}")
    df = pd.read_csv(csv_path)
    logger.info(f"  Всего строк: {len(df)}")

    text_col  = "tweet_text"         if "tweet_text"         in df.columns else df.columns[0]
    label_col = "cyberbullying_type" if "cyberbullying_type" in df.columns else df.columns[1]

    df = df[[text_col, label_col]].dropna().copy()
    df.columns = ["text", "label_str"]
    df["text"]  = df["text"].apply(clean_text)
    df = df[df["text"].str.len() >= 5]
    df["label"] = (df["label_str"].str.strip() != "not_cyberbullying").astype(int)

    safe_n  = (df["label"] == 0).sum()
    bully_n = (df["label"] == 1).sum()
    n = min(safe_n, bully_n, MAX_SAMPLES_EN)

    df_bal = pd.concat([
        df[df["label"] == 0].sample(n, random_state=SEED),
        df[df["label"] == 1].sample(n, random_state=SEED),
    ]).sample(frac=1, random_state=SEED).reset_index(drop=True)

    logger.info(f"[+] Английский датасет: {len(df_bal)} строк ({n} + {n})")
    return df_bal["text"].tolist(), df_bal["label"].tolist()


def print_dataset_statistics(
    texts: List[str], labels: List[int],
    ru_count: int, en_count: int,
) -> None:
    
    total       = len(texts)
    safe_count  = labels.count(0)
    bully_count = labels.count(1)
    lengths     = [len(t.split()) for t in texts]

    logger.info("=" * 55)
    logger.info("  СТАТИСТИКА ДАТАСЕТА")
    logger.info("=" * 55)
    logger.info(f"  Всего примеров:        {total:>8,}")
    logger.info(f"  Русских:               {ru_count:>8,}")
    logger.info(f"  Английских:            {en_count:>8,}")
    logger.info(f"  Безопасных (класс 0):  {safe_count:>8,}  ({safe_count/total*100:.1f}%)")
    logger.info(f"  Буллинг    (класс 1):  {bully_count:>8,}  ({bully_count/total*100:.1f}%)")
    logger.info(f"  Средняя длина (слов):  {np.mean(lengths):>8.1f}")
    logger.info(f"  Медиана длины (слов):  {np.median(lengths):>8.1f}")
    logger.info("=" * 55)




class CyberbullyingDataset(Dataset):
    

    def __init__(self, texts: List[str], labels: List[int], tokenizer, max_len: int = MAX_LEN):
        self.encodings = tokenizer(
            texts, truncation=True, padding=True,
            max_length=max_len, return_tensors="pt",
        )
        self.label_tensor = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.label_tensor)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = {key: val[idx] for key, val in self.encodings.items()}
        item["labels"] = self.label_tensor[idx]
        return item




def compute_metrics(eval_pred) -> Dict[str, float]:
    """Вычисляет Accuracy, F1, Precision, Recall для Trainer."""
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=1)
    return {
        "accuracy":  round(float(accuracy_score(labels, predictions)), 4),
        "f1":        round(float(f1_score(labels, predictions, average="weighted")), 4),
        "precision": round(float(precision_score(labels, predictions, average="weighted", zero_division=0)), 4),
        "recall":    round(float(recall_score(labels, predictions,    average="weighted", zero_division=0)), 4),
    }


def evaluate_model_on_test(trainer, test_dataset, y_test: List[int]) -> Dict:
    """Полная оценка модели на тестовой выборке с сохранением отчёта."""
    logger.info("Оцениваем модель на тестовой выборке...")
    predictions_output = trainer.predict(test_dataset)
    logits  = predictions_output.predictions
    y_pred  = np.argmax(logits, axis=1)
    y_proba = torch.softmax(torch.tensor(logits), dim=1).numpy()[:, 1]

    report_str = classification_report(
        y_test, y_pred,
        target_names=["Безопасно", "Буллинг"],
        digits=4,
    )
    logger.info("\n" + report_str)

    try:
        auc = roc_auc_score(y_test, y_proba)
        logger.info(f"ROC-AUC Score: {auc:.4f}")
    except Exception:
        auc = None

    report_path = os.path.join(RESULTS_PATH, "classification_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"Дата: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Модель: {MODEL_NAME}\n\n")
        f.write(report_str)
        if auc:
            f.write(f"\nROC-AUC: {auc:.4f}\n")

    return {"y_pred": y_pred, "y_proba": y_proba, "y_test": y_test, "auc": auc}




def plot_confusion_matrix(y_test, y_pred, save_path: str) -> None:
    
    cm = confusion_matrix(y_test, y_pred)
    labels = ["Безопасно", "Буллинг"]
    fig, ax = plt.subplots(figsize=(7, 6))
    cax = ax.matshow(cm, cmap="Blues")
    fig.colorbar(cax)
    ax.set_xticklabels([""] + labels, fontsize=12)
    ax.set_yticklabels([""] + labels, fontsize=12)
    ax.set_xlabel("Предсказанный класс", fontsize=13, labelpad=10)
    ax.set_ylabel("Истинный класс",      fontsize=13, labelpad=10)
    ax.set_title("Матрица ошибок (Confusion Matrix)", fontsize=14, pad=15)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    fontsize=16, fontweight="bold",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Confusion matrix: {save_path}")


def plot_roc_curve(y_test, y_proba, auc_score: float, save_path: str) -> None:
    
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, color="#4C72B0", lw=2, label=f"ROC-кривая (AUC = {auc_score:.4f})")
    ax.plot([0, 1], [0, 1], color="grey", lw=1.5, linestyle="--", label="Случайный классификатор")
    ax.fill_between(fpr, tpr, alpha=0.08, color="#4C72B0")
    ax.set_xlim([0.0, 1.0]); ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate",  fontsize=12)
    ax.set_title("ROC-кривая классификатора кибербуллинга", fontsize=13)
    ax.legend(loc="lower right", fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"ROC-кривая: {save_path}")


def plot_class_distribution(y_train, y_val, y_test, save_path: str) -> None:
    
    splits = {"Train": y_train, "Validation": y_val, "Test": y_test}
    names  = list(splits.keys())
    safe_c  = [s.count(0) for s in splits.values()]
    bully_c = [s.count(1) for s in splits.values()]
    x = np.arange(len(names)); width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    bars1 = ax.bar(x - width/2, safe_c,  width, label="Безопасно (0)", color="#5BA85F", alpha=0.85)
    bars2 = ax.bar(x + width/2, bully_c, width, label="Буллинг (1)",   color="#C44E52", alpha=0.85)
    ax.set_xlabel("Выборка", fontsize=12); ax.set_ylabel("Количество примеров", fontsize=12)
    ax.set_title("Распределение классов по выборкам", fontsize=13)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=11)
    ax.legend(fontsize=11); ax.grid(axis="y", alpha=0.3)
    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        ax.annotate(f"{h:,}", xy=(bar.get_x() + bar.get_width()/2, h),
                    xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"График распределения: {save_path}")


def save_training_summary(results, ru_count, en_count, train_size, val_size, test_size) -> None:
    
    y_test = results["y_test"]; y_pred = results["y_pred"]
    summary = {
        "timestamp":  datetime.now().isoformat(),
        "model_name": MODEL_NAME,
        "hyperparameters": {
            "max_len": MAX_LEN, "batch_size": BATCH_SIZE,
            "epochs": EPOCHS, "learning_rate": LEARNING_RATE, "seed": SEED,
        },
        "dataset": {
            "ru_samples": ru_count, "en_samples": en_count,
            "total": ru_count + en_count,
            "train": train_size, "val": val_size, "test": test_size,
        },
        "metrics": {
            "accuracy":  round(float(accuracy_score(y_test, y_pred)), 4),
            "f1":        round(float(f1_score(y_test, y_pred, average="weighted")), 4),
            "precision": round(float(precision_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
            "recall":    round(float(recall_score(y_test, y_pred,    average="weighted", zero_division=0)), 4),
            "roc_auc":   round(float(results["auc"]), 4) if results["auc"] else None,
        },
    }
    path = os.path.join(RESULTS_PATH, "training_summary.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    logger.info(f"Итоговый отчёт: {path}")




def main() -> None:
    
    set_seed(SEED)
    create_directories()
    start_time = time.time()

    logger.info("=" * 55)
    logger.info("  Детектор кибербуллинга — multilingual BERT (RU+EN)")
    logger.info("=" * 55)
    logger.info(f"  Устройство: {'GPU (CUDA)' if torch.cuda.is_available() else 'CPU'}")
    logger.info(f"  Время запуска: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 55)

    
    logger.info("\n[1/6] Загружаем датасеты...")
    ru_texts, ru_labels = load_russian_hf_dataset()  
    en_texts, en_labels = load_kaggle_english_dataset()

    all_texts  = ru_texts  + en_texts
    all_labels = ru_labels + en_labels

    combined = list(zip(all_texts, all_labels))
    random.seed(SEED); random.shuffle(combined)
    all_texts, all_labels = zip(*combined)
    all_texts, all_labels = list(all_texts), list(all_labels)

    print_dataset_statistics(all_texts, all_labels, len(ru_texts), len(en_texts))

    
    logger.info("\n[2/6] Разбиваем на train / val / test...")
    X_tv, X_test, y_tv, y_test = train_test_split(
        all_texts, all_labels, test_size=TEST_SIZE, random_state=SEED, stratify=all_labels)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv, test_size=VAL_SIZE, random_state=SEED, stratify=y_tv)

    logger.info(f"  Train: {len(X_train):,}  |  Val: {len(X_val):,}  |  Test: {len(X_test):,}")

    
    logger.info(f"\n[3/6] Токенизатор: {MODEL_NAME}")
    tokenizer    = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_ds     = CyberbullyingDataset(X_train, y_train, tokenizer)
    val_ds       = CyberbullyingDataset(X_val,   y_val,   tokenizer)
    test_ds      = CyberbullyingDataset(X_test,  y_test,  tokenizer)

    plot_class_distribution(
        y_train, y_val, y_test,
        save_path=os.path.join(PLOTS_PATH, "class_distribution.png"))

    
    logger.info(f"\n[4/6] Загружаем модель: {MODEL_NAME}")
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2,
        hidden_dropout_prob=DROPOUT_RATE,
        attention_probs_dropout_prob=DROPOUT_RATE,
    )
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"  Обучаемых параметров: {trainable:,}")

    
    logger.info("\n[5/6] Настраиваем TrainingArguments...")
    total_steps  = (len(train_ds) // BATCH_SIZE) * EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)

    training_args = TrainingArguments(
        output_dir=MODEL_SAVE_PATH,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        warmup_steps=warmup_steps,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        logging_dir=LOGS_PATH,
        logging_steps=50,
        save_total_limit=2,
        seed=SEED,
        fp16=torch.cuda.is_available(),
        report_to="none",
        dataloader_num_workers=0,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    logger.info("\n[6/6] Начинаем обучение...\n")
    trainer.train()

    
    logger.info("\n" + "=" * 55)
    logger.info("  РЕЗУЛЬТАТЫ НА ТЕСТОВОЙ ВЫБОРКЕ")
    logger.info("=" * 55)

    eval_results = evaluate_model_on_test(trainer, test_ds, y_test)

    plot_confusion_matrix(
        eval_results["y_test"], eval_results["y_pred"],
        save_path=os.path.join(PLOTS_PATH, "confusion_matrix.png"))

    if eval_results["auc"] is not None:
        plot_roc_curve(
            eval_results["y_test"], eval_results["y_proba"], eval_results["auc"],
            save_path=os.path.join(PLOTS_PATH, "roc_curve.png"))

    save_training_summary(
        eval_results, len(ru_texts), len(en_texts),
        len(X_train), len(X_val), len(X_test))

    
    logger.info(f"\nСохраняем модель в: {MODEL_SAVE_PATH}")
    trainer.save_model(MODEL_SAVE_PATH)
    tokenizer.save_pretrained(MODEL_SAVE_PATH)

    with open(os.path.join(MODEL_SAVE_PATH, "training_config.json"), "w", encoding="utf-8") as f:
        json.dump({
            "model_name": MODEL_NAME, "max_len": MAX_LEN,
            "decision_threshold": DECISION_THRESHOLD,
            "num_labels": 2, "label_map": {"0": "safe", "1": "bullying"},
        }, f, ensure_ascii=False, indent=2)

    total_time = time.time() - start_time
    logger.info("\n" + "=" * 55)
    logger.info("  ОБУЧЕНИЕ ЗАВЕРШЕНО УСПЕШНО")
    logger.info("=" * 55)
    logger.info(f"  Общее время:  {total_time/60:.1f} минут")
    logger.info(f"  Модель:       {MODEL_SAVE_PATH}/")
    logger.info(f"  Графики:      {PLOTS_PATH}/")
    logger.info("\n  Следующий шаг: python app.py")
    logger.info("  Затем открыть: http://localhost:5000\n")


if __name__ == "__main__":
    main()
