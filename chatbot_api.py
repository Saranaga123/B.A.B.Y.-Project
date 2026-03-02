import json
import os
from flask import Flask, request, jsonify
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import re

app = Flask(__name__)

DATA_PATH = "Agents/BYV1.json"
THRESHOLD = 0.5

model = SentenceTransformer('all-MiniLM-L6-v2')

qa_pairs = []
index = None

def load_qa_data():
    global qa_pairs, index
    with open(DATA_PATH, 'r', encoding='utf-8') as f:
        qa_pairs = json.load(f)
    
    questions = [q["question"] for q in qa_pairs]
    vectors = model.encode(questions)
    index = faiss.IndexFlatL2(vectors.shape[1])
    index.add(np.array(vectors))

def save_new_pair(question, answer):
    new_pair = {"question": question, "answer": answer}
    qa_pairs.append(new_pair)
    with open(DATA_PATH, 'w', encoding='utf-8') as f:
        json.dump(qa_pairs, f, ensure_ascii=False, indent=2)
    load_qa_data()  # reload index with updated data

def looks_like_math_request(text):
    math_keywords = ["what is", "calculate", "how much", "solve", "give me", "answer", "equals"]
    return any(keyword in text.lower() for keyword in math_keywords)

def extract_math_expr(text):
    # Extract the largest math-like chunk from the input
    matches = re.findall(r'[\d\.\+\-\*/\(\)\s]+', text)
    longest = max(matches, key=len) if matches else None
    if longest and re.fullmatch(r'[\d\.\+\-\*/\(\)\s]+', longest.strip()):
        return longest.strip()
    return None

def evaluate_expression(expr):
    try:
        return str(eval(expr, {"__builtins__": {}}))
    except Exception as e:
        print("Math eval failed:", e)
        return None

def sanitize_math_expr(expr):
    # Remove any characters not allowed (digits, operators, parentheses, spaces)
    expr = re.sub(r'[^0-9\.\+\-\*/\(\)\s]', '', expr)
    # Fix common implicit multiplication patterns: e.g. ')2' -> ')*2'
    expr = re.sub(r'\)(\d)', r')*\1', expr)
    return expr

@app.route('/ask', methods=['POST'])
def ask():
    data = request.get_json()
    question = data.get("question", "").strip()

    if not question:
        return jsonify({"error": "Missing 'question'"}), 400

    if looks_like_math_request(question):
        math_expr = extract_math_expr(question)
        if math_expr:
            math_expr = sanitize_math_expr(math_expr)
            print("Sanitized math expression:", math_expr)
            result = evaluate_expression(math_expr)
            if result:
                return jsonify({"answer": f"The answer is {result}", "needs_feedback": False})

    # Semantic fallback
    input_vec = model.encode([question])
    D, I = index.search(np.array(input_vec), 1)
    distance = D[0][0]

    if distance > THRESHOLD:
        return jsonify({
            "answer": f"I'm not sure how to answer that. How should I reply to: '{question}'?",
            "needs_feedback": True
        })
    else:
        best_answer = qa_pairs[I[0][0]]["answer"]
        return jsonify({"answer": best_answer, "needs_feedback": False})





@app.route('/teach', methods=['POST'])
def teach():
    data = request.get_json()
    question = data.get("question", "").strip()
    answer = data.get("answer", "").strip()

    if not question or not answer:
        return jsonify({"error": "Missing question or answer"}), 400

    save_new_pair(question, answer)
    return jsonify({"status": "Learned new answer", "question": question, "answer": answer})

@app.route('/ping', methods=['GET'])
def ping():
    return jsonify({"status": "ok"})

if __name__ == '__main__':
    if not os.path.exists(DATA_PATH):
        with open(DATA_PATH, 'w', encoding='utf-8') as f:
            json.dump([], f)
    load_qa_data()
    app.run(port=3002)
