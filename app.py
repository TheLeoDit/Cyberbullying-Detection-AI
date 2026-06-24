from flask import Flask, request, jsonify, send_from_directory
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import os
import re

app = Flask(__name__, static_folder='static')

MODEL_PATH = './model'
tokenizer = None
model = None
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def load_model():
    global tokenizer, model
    if not os.path.exists(MODEL_PATH):
        print("[-] Папка model/ не найдена. Сначала запусти train.py")
        return False
    try:
        print(f"[+] Загружаем модель из: {MODEL_PATH}")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
        model.to(device)
        model.eval()
        print("[+] Модель загружена успешно!")
        return True
    except Exception as e:
        print(f"[-] Ошибка загрузки модели: {e}")
        return False

def predict_text(text):
    
    inputs = tokenizer(
        text,
        return_tensors='pt',
        truncation=True,
        max_length=128,
        padding=True
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1).squeeze()

    prob_safe = probs[0].item()
    prob_bully = probs[1].item()
    label = 1 if prob_bully > 0.80 else 0
    return label, prob_bully, prob_safe

def split_sentences(text):
    
    sentences = re.split(r'(?<=[.!?])\s+|(?<=\n)', text.strip())
   
    sentences = [s.strip() for s in sentences if len(s.strip()) >= 5]
    return sentences

@app.route('/')
def index():
    return send_from_directory('static', 'index.html')

@app.route('/api/analyze', methods=['POST'])
def analyze():
    if model is None:
        return jsonify({'error': 'Модель не загружена. Запусти train.py'}), 503

    data = request.get_json()
    text = data.get('text', '').strip()

    if not text:
        return jsonify({'error': 'Пустой текст'}), 400

    
    sentences = split_sentences(text)

    if not sentences:
        return jsonify({'error': 'Не удалось разбить текст на предложения'}), 400

    results = []
    bullying_count = 0

    for sentence in sentences:
        label, prob_bully, prob_safe = predict_text(sentence)
        is_bully = label == 1
        if is_bully:
            bullying_count += 1

        results.append({
            'text': sentence,
            'is_bullying': is_bully,
            'prob_bullying': round(prob_bully * 100, 1),
            'prob_safe': round(prob_safe * 100, 1),
        })

    total = len(sentences)
    bully_percent = round((bullying_count / total) * 100, 1)

    
    if bully_percent == 0:
        verdict = 'safe'
        verdict_text = 'Текст безопасен'
    elif bully_percent <= 20:
        verdict = 'warning'
        verdict_text = 'Есть отдельные признаки буллинга'
    elif bully_percent <= 50:
        verdict = 'danger'
        verdict_text = 'Значительная доля буллинга'
    else:
        verdict = 'critical'
        verdict_text = 'Высокий уровень кибербуллинга'

    return jsonify({
        'verdict': verdict,
        'verdict_text': verdict_text,
        'bully_percent': bully_percent,
        'total_sentences': total,
        'bullying_sentences': bullying_count,
        'sentences': results
    })

@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'model_loaded': model is not None})

if __name__ == '__main__':
    load_model()
    app.run(host='0.0.0.0', port=5000, debug=False)
