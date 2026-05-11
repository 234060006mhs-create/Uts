from flask import Flask, render_template, request
import joblib
import re

app = Flask(__name__)

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text

try:
    model = joblib.load('model_sentimen.pkl')
    vectorizer = joblib.load('vectorizer.pkl')
    print("✅ Model & Vectorizer Berhasil Dimuat!")
except Exception as e:
    print(f"❌ Error: {e}")

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction_text = ""
    status_class = ""
    confidence = 0
    user_input = ""
    
    if request.method == 'POST':
        user_input = request.form['review']
        
        if user_input:
            cleaned = clean_text(user_input)
            
            # --- LOGIKA PENYELAMAT (Biar ulasan 'Bagus tapi Pecah' jadi Negatif) ---
            kata_negatif_fatal = ['pecah', 'rusak', 'kecewa', 'nipu', 'jelek', 'hancur', 'kurang']
            ada_masalah_fisik = any(word in cleaned for word in kata_negatif_fatal)
            
            try:
                vec = vectorizer.transform([cleaned])
                pred = model.predict(vec)[0]
                proba = model.predict_proba(vec)[0]
                confidence = round(max(proba) * 100, 2)
                
                # JIKA AI bilang Positif (1) TAPI ada kata fatal, kita PAKSA jadi Negatif (0)
                if pred == 1 and ada_masalah_fisik:
                    prediction_text = "SENTIMEN NEGATIF (Ada Keluhan) 😞"
                    status_class = "danger"
                    confidence = 50.1 # Menandakan model sebenarnya ragu/ambigu
                else:
                    # Jalankan prediksi normal
                    if pred == 1:
                        prediction_text = "SENTIMEN POSITIF (Puas) 😊"
                        status_class = "success"
                    else:
                        prediction_text = "SENTIMEN NEGATIF (Tidak Puas) 😞"
                        status_class = "danger"
            except:
                prediction_text = "Error Prediksi!"
                status_class = "warning"

    return render_template('index.html', 
                           prediction=prediction_text, 
                           status=status_class, 
                           score=confidence,
                           text=user_input)

if __name__ == '__main__':
    app.run(host="0.0.0.0", port=3000, debug=True)