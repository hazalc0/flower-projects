from flask import Flask, render_template, request
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import os

app = Flask(__name__)

# MODEL
model = load_model("flower_model.h5",compile=False)

# CLASS NAMES
class_names = ['Bluebell','Buttercup','Coltsfoot','Cowslip','Crocus',
               'Daffodil','Daisy','Dandelion','Fritillary','Iris',
               'Lilyvalley','Pansy','Snowdrop','Sunflower','Tigerlily',
               'Tulip','Windflower']

# BAKIM
flower_care = {
    "Daffodil": "Bu çiçek Nergis çiçeğidir. Orta seviyede sulanmayı sever. Güneşli ortamları tercih eder. 10-20°C arasında sağlıklı gelişir. Nem oranı %40-60 civarında olmalıdır.",

    "Snowdrop": "Bu çiçek Kardelen çiçeğidir. Az su ister. Yarı gölgeli alanlarda daha iyi gelişir. 5-15°C arası sıcaklık idealdir. Nem oranı yaklaşık %50 olmalıdır.",

    "Lilyvalley": "Bu çiçek İnci çiçeğidir (Müge çiçeği). Orta seviyede sulanmalıdır. Gölge alanları sever. 10-20°C sıcaklıkta iyi gelişir. Nem oranı %60 civarında olmalıdır.",

    "Bluebell": "Bu çiçek Çan çiçeğidir. Orta düzeyde sulama yeterlidir. Yarı gölge ortamları tercih eder. 10-18°C sıcaklık idealdir. Nem oranı %50 civarında olmalıdır.",

    "Crocus": "Bu çiçek Çiğdem çiçeğidir. Az su ile yetişebilir. Güneşli alanları sever. 5-15°C sıcaklık uygundur. Nem oranı %40 civarında olmalıdır.",

    "Iris": "Bu çiçek Süsen çiçeğidir. Orta düzeyde sulama ister. Güneşli ortamlarda iyi gelişir. 15-25°C sıcaklık idealdir. Nem oranı %50 civarında olmalıdır.",

    "Tigerlily": "Bu çiçek Kaplan zambağıdır. Orta miktarda sulanmalıdır. Güneşli ortamları sever. 15-25°C sıcaklık uygundur. Nem oranı %50 civarında olmalıdır.",

    "Tulip": "Bu çiçek Lale çiçeğidir. Az su ile yetişebilir. Güneşli ortamları tercih eder. 10-20°C sıcaklık idealdir. Nem oranı %40 civarında olmalıdır.",

    "Fritillary": "Bu çiçek Fritillaria çiçeğidir. Orta seviyede sulama gerektirir. Yarı gölge alanlarda daha iyi gelişir. 10-20°C sıcaklık uygundur. Nem oranı %50 civarında olmalıdır.",

    "Sunflower": "Bu çiçek Ayçiçeğidir. Bol su ister ve tam güneş alan yerlerde yetişmelidir. 20-30°C sıcaklık idealdir. Düşük nem (%30 civarı) yeterlidir.",

    "Daisy": "Bu çiçek Papatyadır. Orta seviyede sulama yeterlidir. Güneşli ortamlarda sağlıklı büyür. 15-25°C sıcaklık uygundur. Nem oranı %40 civarında olmalıdır.",

    "Coltsfoot": "Bu çiçek Öksürük otu çiçeğidir. Orta düzeyde sulama ister. Güneşli alanları sever. 10-20°C sıcaklık idealdir. Nem oranı %50 civarında olmalıdır.",

    "Dandelion": "Bu çiçek Karahindibadır. Az su ile yetişebilir. Güneşli ortamları tercih eder. 10-25°C sıcaklık uygundur. Nem oranı %40 civarında olmalıdır.",

    "Cowslip": "Bu çiçek Primula (kuzu kulağı) çiçeğidir. Orta düzeyde sulama gerektirir. Yarı gölgeli alanları sever. 10-20°C sıcaklık idealdir. Nem oranı %50 civarında olmalıdır.",

    "Buttercup": "Bu çiçek Düğün çiçeğidir. Orta seviyede sulama ister. Güneşli ortamlarda iyi gelişir. 10-20°C sıcaklık uygundur. Nem oranı %50 civarında olmalıdır.",

    "Windflower": "Bu çiçek Anemon çiçeğidir. Orta seviyede sulama yeterlidir. Yarı gölge alanları tercih eder. 10-20°C sıcaklık idealdir. Nem oranı %50 civarında olmalıdır.",

    "Pansy": "Bu çiçek Hercai menekşedir. Orta düzeyde sulama ister. Güneşli ortamlarda iyi gelişir. 10-20°C sıcaklık uygundur. Nem oranı %50 civarında olmalıdır."
}
UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    confidence = None
    care = None
    img_path = None
    warning = None   # ✅ YENİ

    if request.method == "POST":
        file = request.files["image"]

        if file:
            path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
            file.save(path)

            # preprocess
            img = image.load_img(path, target_size=(224, 224))
            img_array = image.img_to_array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            # prediction
            prediction = model.predict(img_array)
            class_id = np.argmax(prediction)

            result = class_names[class_id]
            confidence = float(prediction[0][class_id]) * 100

            # ✅ %50 KONTROL
            if confidence < 50:
                warning = "⚠ Doğruluk oranı %50’nin altında! Bu görsel çiçek olarak tanımlanamadı veya sistemin desteklediği 17 çiçek türü içinde değildir."
                result = None
                care = None
            else:
                care = flower_care.get(result, "Bakım bilgisi yok")

            img_path = path

    return render_template(
        "index.html",
        result=result,
        confidence=confidence,
        care=care,
        img_path=img_path,
        warning=warning
    )

if __name__ == "__main__":
    app.run(debug=True)