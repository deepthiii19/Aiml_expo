from flask import Flask, render_template, request
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize


app = Flask(__name__)

# Download NLTK data (only needs to run once)
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
    nltk.download('stopwords')

DISEASE_SYMPTOMS = {
    'Fungal infection': ['itching', 'skin_rash'],
    'Allergy': ['sneezing', 'chills'],
    'Jaundice': ['yellowish_skin', 'yellowing_of_eyes', 'fatigue'],
    'Hepatitis': ['abdominal_pain', 'yellowing_of_eyes', 'nausea', 'fatigue'],
    'Malaria': ['high_fever', 'chills', 'headache'],
    'Common Cold': ['continuous_sneezing', 'cough', 'congestion'],
    'Diabetes': ['fatigue', 'excessive_hunger', 'increased_thirst'],
}

SYMPTOM_SYNONYMS = {
    'fever': ['high_fever', 'temperature'],
    'pain': ['pain', 'ache', 'discomfort'],
    'fatigue': ['fatigue', 'tired', 'weakness'],
    'cough': ['cough'],
    'nausea': ['nausea', 'vomiting'],
    'yellowing_of_eyes': ['yellow_eyes', 'yellowing_of_eyes', 'jaundice_eyes'],
    'yellowish_skin': ['yellow_skin', 'yellowish_skin', 'jaundice'],
}

def preprocess_input(text):
    text = text.lower()
    words = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    words = [w for w in words if w not in stop_words and w.isalpha()]
    detected = []
    for group, syns in SYMPTOM_SYNONYMS.items():
        for word in words:
            if any(syn in word or word in syn for syn in syns):
                detected.append(group)
                break
    # Also check for direct matches
    for disease_symptoms in DISEASE_SYMPTOMS.values():
        for symptom in disease_symptoms:
            if symptom.replace('_', ' ') in text and symptom not in detected:
                detected.append(symptom)
    return list(set(detected))

def predict_disease(symptoms, gender=None):
    if not symptoms:
        return []
    disease_scores = {}
    for disease, dis_symptoms in DISEASE_SYMPTOMS.items():
        matching = set(symptoms) & set(dis_symptoms)
        if matching:
            score = len(matching) / len(dis_symptoms) * 100
            disease_scores[disease] = {
                'confidence': round(score, 2),
                'matching_symptoms': len(matching),
                'total_symptoms': len(dis_symptoms),
            }
    result = sorted(disease_scores.items(), key=lambda x: x[1]['confidence'], reverse=True)
    return result[:3]

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    user_input = request.form.get('symptoms', '')
    gender = request.form.get('gender', '')
    detected_symptoms = preprocess_input(user_input)
    predictions = predict_disease(detected_symptoms, gender)
    return render_template(
        'result.html', 
        user_input=user_input, 
        detected_symptoms=detected_symptoms, 
        predictions=predictions
    )

if __name__ == '__main__':
    app.run(debug=True)
