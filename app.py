import os
import numpy as np
import librosa
import joblib
from flask import Flask, request, render_template, redirect, url_for, send_from_directory
import sqlite3
import re

app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# --------------------------
# Load models & scalers
# --------------------------
ensemble_model = joblib.load("models/ensemble.pkl")
gender_encoder = joblib.load("models/gender_encoder.pkl")
age_scaler = joblib.load("models/age_scaler.pkl")
feature_scaler = joblib.load("models/feature_scaler.pkl")

SR = 2000
SEG_SEC = 2.0

# --------------------------
# Feature extraction
# --------------------------
def extract_features(y, sr, gender_enc=0, age_scaled=0):
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_mean = mfcc.mean(axis=1)
    zcr = librosa.feature.zero_crossing_rate(y).mean()
    spec_cent = librosa.feature.spectral_centroid(y=y, sr=sr).mean()
    spec_bw = librosa.feature.spectral_bandwidth(y=y, sr=sr).mean()
    rms = librosa.feature.rms(y=y).mean()
    feat = np.hstack([mfcc_mean, zcr, spec_cent, spec_bw, rms, gender_enc, age_scaled])
    return feat

def segment_signal(y, sr=SR, win_sec=SEG_SEC):
    win_len = int(win_sec * sr)
    segments = []
    for start in range(0, len(y), win_len):
        seg = y[start:start+win_len]
        if len(seg) == 0:
            continue
        if len(seg) < win_len:
            seg = np.pad(seg, (0, win_len - len(seg)), mode="constant")
        segments.append(seg)
    return segments

# --------------------------
# Routes
# --------------------------
@app.route('/home', methods=['GET', 'POST'])
def home():
    if request.method == 'POST':
        file = request.files['file']
        gender = request.form.get('gender', 'M')
        age = int(request.form.get('age', 0))
        if file:
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(file_path)
            return redirect(url_for('predict', filename=file.filename, gender=gender, age=age))
    return render_template('home.html')

@app.route('/predict')
def predict():
    filename = request.args.get('filename')
    gender = request.args.get('gender', 'M')
    age = int(request.args.get('age', 0))
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)

    # Load audio and segment
    y, sr = librosa.load(file_path, sr=SR)
    segments = segment_signal(y, sr, SEG_SEC)

    # Encode metadata
    gender_enc = gender_encoder.transform([gender])[0]
    age_scaled = age_scaler.transform([[age]])[0][0]

    # Extract features & predict
    feats = [extract_features(seg, sr, gender_enc, age_scaled) for seg in segments]
    X_scaled = feature_scaler.transform(np.array(feats))
    y_pred = ensemble_model.predict(X_scaled)

    # Overall prediction
    pred_label = "NORMAL" if np.mean(y_pred) < 0.5 else "CHD"

    # Segment times and labels for overlay
    segments_times = [(i*SEG_SEC, (i+1)*SEG_SEC) for i in range(len(segments))]
    segments_labels = ['NORMAL' if p==0 else 'CHD' for p in y_pred]

    return render_template('result.html',
                           filename=filename,
                           prediction=pred_label,
                           segments_times=segments_times,
                           segments_labels=segments_labels)

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "GET":
        return render_template("signup.html")
    else:
        username = request.form.get('user','')
        name = request.form.get('name','')
        email = request.form.get('email','')
        number = request.form.get('mobile','')
        password = request.form.get('password','')

        # Server-side validation
        username_pattern = r'^.{6,}$'
        name_pattern = r'^[A-Za-z ]{3,}$'
        email_pattern = r'^[a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,}$'
        mobile_pattern = r'^[6-9][0-9]{9}$'
        password_pattern = r'^(?=.*\d)(?=.*[a-z])(?=.*[A-Z]).{8,}$'

        if not re.match(username_pattern, username):
            return render_template("signup.html", message="Username must be at least 6 characters.")
        if not re.match(name_pattern, name):
            return render_template("signup.html", message="Full Name must be at least 3 letters, only letters and spaces allowed.")
        if not re.match(email_pattern, email):
            return render_template("signup.html", message="Enter a valid email address.")
        if not re.match(mobile_pattern, number):
            return render_template("signup.html", message="Mobile must start with 6-9 and be 10 digits.")
        if not re.match(password_pattern, password):
            return render_template("signup.html", message="Password must be at least 8 characters, with an uppercase letter, a number, and a lowercase letter.")

        con = sqlite3.connect('signup.db')
        cur = con.cursor()
        cur.execute("SELECT 1 FROM info WHERE user = ?", (username,))
        if cur.fetchone():
            con.close()
            return render_template("signup.html", message="Username already exists. Please choose another.")
        
        cur.execute("insert into `info` (`user`,`name`, `email`,`mobile`,`password`) VALUES (?, ?, ?, ?, ?)",(username,name,email,number,password))
        con.commit()
        con.close()
        return redirect(url_for('login'))

@app.route("/signin", methods=["GET", "POST"])
def signin():
    if request.method == "GET":
        return render_template("signin.html")
    else:
        mail1 = request.form.get('user','')
        password1 = request.form.get('password','')
        con = sqlite3.connect('signup.db')
        cur = con.cursor()
        cur.execute("select `user`, `password` from info where `user` = ? AND `password` = ?",(mail1,password1,))
        data = cur.fetchone()

        if data == None:
            return render_template("signin.html", message="Invalid username or password.")    

        elif mail1 == 'admin' and password1 == 'admin':
            return render_template("home.html")

        elif mail1 == str(data[0]) and password1 == str(data[1]):
            return render_template("home.html")
        else:
            return render_template("signin.html", message="Invalid username or password.")

@app.route('/')
def index():
	return render_template('index.html')


@app.route("/about")
def about():
    return render_template("about.html")


@app.route('/logon')
def logon():
	return render_template('signup.html')

@app.route('/login')
def login():
	return render_template('signin.html')



if __name__ == '__main__':
    app.run()
