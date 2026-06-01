from flask import Flask, render_template, request, redirect, session
import sqlite3
import os
import numpy as np
import requests
import joblib
import pandas as pd
from difflib import get_close_matches
from datetime import datetime, timedelta
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

app = Flask(__name__)
# Load Yield Prediction Model
yield_model = joblib.load("model/yield_model.pkl")
crop_encoder = joblib.load("model/crop_encoder.pkl")
soil_encoder = joblib.load("model/soil_encoder.pkl")
# Load Market Price Model
market_model = joblib.load("model/market_model.pkl")
market_crop_encoder = joblib.load("model/market_crop_encoder.pkl")
# Load farming knowledge
farming_data = pd.read_csv("farming_knowledge.csv")
app.secret_key = "agrosmart_secret"

# ================= UPLOAD =================

UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ================= LOAD MODEL =================

model = load_model("model/plant_disease_model.h5")

class_names = [
    "Pepper Bacterial Spot",
    "Pepper Healthy",
    "Potato Early Blight",
    "Potato Late Blight",
    "Potato Healthy",
    "Tomato Bacterial Spot",
    "Tomato Early Blight",
    "Tomato Late Blight",
    "Tomato Leaf Mold",
    "Tomato Healthy"
]

# ================= PRODUCT DATABASE =================

PRODUCTS = [
    {"id":1,"name":"Hybrid Tomato Seeds","price":120,"image":"seeds.jpg"},
    {"id":2,"name":"Organic Fertilizer","price":450,"image":"fertilizer.jpg"},
    {"id":3,"name":"Pesticide Spray","price":300,"image":"pesticide.jpg"},
    {"id":4,"name":"Garden Tools Kit","price":850,"image":"tools.jpg"},
    {"id":5,"name":"Rice Seeds Premium","price":600,"image":"rice.jpg"},
    {"id":6,"name":"Wheat Seeds","price":500,"image":"wheat.jpg"},
    {"id":7,"name":"Power Sprayer","price":2500,"image":"sprayer.jpg"},
    {"id":8,"name":"Mini Tractor Tool","price":7500,"image":"tractor.jpg"}
]

# ================= CROPS =================

CROP_DAYS = {
"Rice":120,
"Maize":100,
"Tomato":90,
"Wheat":120,
"Sugarcane":300,
"Cotton":180,
"Potato":90,
"Onion":110,
"Groundnut":100,
"Sunflower":90,
"Soybean":95,
"Banana":300
}

SOILS = [
"Clay",
"Sandy",
"Loamy",
"Silty",
"Peaty",
"Chalky",
"Black Soil",
"Red Soil",
"Alluvial Soil",
"Laterite Soil"
]

# ================= DATABASE =================

def init_db():
    conn = sqlite3.connect("users.db")
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS users(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT,
            password TEXT
        )
    """)
    conn.commit()
    conn.close()

init_db()

def init_crop_dataset():

    conn = sqlite3.connect("users.db")
    cur = conn.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS crop_dataset(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        crop TEXT,
        soil TEXT,
        location TEXT,
        sow_date TEXT,
        irrigation_date TEXT,
        fertilizer_date TEXT,
        harvest_date TEXT,
        rainfall REAL,
        temperature REAL
    )
    """)

    conn.commit()
    conn.close()

init_crop_dataset()

# ================= AUTH =================

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/register", methods=["GET","POST"])
def register():
    if request.method == "POST":
        conn = sqlite3.connect("users.db")
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO users(username,password) VALUES (?,?)",
            (request.form["username"], request.form["password"])
        )
        conn.commit()
        conn.close()
        return redirect("/login")

    return render_template("register.html")


@app.route("/login", methods=["GET","POST"])
def login():

    if request.method == "POST":

        conn = sqlite3.connect("users.db")
        cur = conn.cursor()

        cur.execute(
            "SELECT * FROM users WHERE username=? AND password=?",
            (request.form["username"], request.form["password"])
        )

        user = cur.fetchone()
        conn.close()

        if user:
            session["username"] = request.form["username"]
            return redirect("/dashboard")

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect("/")

# ================= DASHBOARD =================

@app.route("/dashboard")
def dashboard():

    if "username" not in session:
        return redirect("/login")

    return render_template("dashboard.html",
                           username=session["username"])

# ==================================================
# 🌾 CROP
# ==================================================

@app.route("/crop", methods=["GET","POST"])
def crop():

    if "username" not in session:
        return redirect("/login")

    crop = None

    if request.method == "POST":
        if float(request.form["rainfall"]) > 200:
            crop = "🌾 Rice"
        else:
            crop = "🌽 Maize"

    return render_template("crop.html", crop=crop)

# ==================================================
# 🌿 DISEASE
# ==================================================

@app.route("/disease", methods=["GET","POST"])
def disease():

    if "username" not in session:
        return redirect("/login")

    prediction = None
    image_file = None

    if request.method == "POST":

        file = request.files["leaf_image"]

        if file.filename != "":

            path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
            file.save(path)

            img = image.load_img(path, target_size=(128,128))
            arr = image.img_to_array(img)
            arr = np.expand_dims(arr,0)/255.0

            preds = model.predict(arr)
            confidence = np.max(preds)

            if confidence > 0.6:
                prediction = class_names[np.argmax(preds)]
            else:
                prediction = "Disease not clearly detected"

            image_file = file.filename

    return render_template("disease.html",
                           prediction=prediction,
                           image_file=image_file)

# ==================================================
# ☁ WEATHER API
# ==================================================

@app.route("/weather", methods=["GET","POST"])
def weather():

    if "username" not in session:
        return redirect("/login")

    weather=None

    if request.method=="POST":

        city=request.form["city"]
        API_KEY="6f27170abd03fde526886ee758a8eb2c"

        url=f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={API_KEY}&units=metric"

        data=requests.get(url).json()

        if data.get("cod")==200:
            weather={
                "city":city,
                "temp":data["main"]["temp"],
                "humidity":data["main"]["humidity"],
                "desc":data["weather"][0]["description"],
                "icon":data["weather"][0]["icon"]
            }

    return render_template("weather.html",weather=weather)

# ==================================================
# 🛒 STORE
# ==================================================

@app.route("/store")
def store():

    if "username" not in session:
        return redirect("/login")

    return render_template("store.html", products=PRODUCTS)

# -------- ADD CART --------

@app.route("/add_cart/<int:pid>")
def add_cart(pid):

    cart=session.get("cart",[])
    cart.append(pid)
    session["cart"]=cart

    return redirect("/store")

# -------- CART PAGE --------

@app.route("/cart")
def cart():

    ids=session.get("cart",[])
    items=[p for p in PRODUCTS if p["id"] in ids]

    total=sum(p["price"] for p in items)

    return render_template("cart.html",items=items,total=total)

# -------- REMOVE CART --------

@app.route("/remove_cart/<int:pid>")
def remove_cart(pid):

    cart=session.get("cart",[])
    if pid in cart:
        cart.remove(pid)

    session["cart"]=cart
    return redirect("/cart")

# -------- WISHLIST --------

@app.route("/add_wishlist/<int:pid>")
def add_wishlist(pid):

    wishlist=session.get("wishlist",[])

    if pid not in wishlist:
        wishlist.append(pid)

    session["wishlist"]=wishlist
    return redirect("/store")


@app.route("/wishlist")
def wishlist():

    ids=session.get("wishlist",[])
    items=[p for p in PRODUCTS if p["id"] in ids]

    return render_template("wishlist.html",items=items)

# -------- PAYMENT --------

@app.route("/checkout")
def checkout():

    ids=session.get("cart",[])
    items=[p for p in PRODUCTS if p["id"] in ids]
    total=sum(p["price"] for p in items)

    return render_template("payment.html",total=total)

@app.route("/payment_success")
def payment_success():

    session["cart"]=[]
    return render_template("success.html")

# ==================================================
# 📅 CALENDAR
# ==================================================

# ==================================================
# 🌾 SMART CROP CALENDAR
# ==================================================

@app.route("/smart_calendar", methods=["GET","POST"])
def smart_calendar():

    if "username" not in session:
        return redirect("/login")

    schedule=None

    if request.method=="POST":

        crop=request.form["crop"]
        soil=request.form["soil"]
        location=request.form["location"]
        sow_date=request.form["date"]

        sow=datetime.strptime(sow_date,"%Y-%m-%d")

        irrigation=sow+timedelta(days=7)
        fertilizer=sow+timedelta(days=25)

        harvest=sow+timedelta(days=CROP_DAYS[crop])

        # Weather API
        API_KEY="6f27170abd03fde526886ee758a8eb2c"

        url=f"https://api.openweathermap.org/data/2.5/weather?q={location}&appid={API_KEY}&units=metric"

        data=requests.get(url).json()

        temp=data["main"]["temp"]
        rain=data.get("rain",{}).get("1h",0)

        # save dataset
        conn=sqlite3.connect("users.db")
        cur=conn.cursor()

        cur.execute("""
        INSERT INTO crop_dataset
        (crop,soil,location,sow_date,irrigation_date,fertilizer_date,harvest_date,rainfall,temperature)
        VALUES (?,?,?,?,?,?,?,?,?)
        """,(crop,soil,location,sow,irrigation,fertilizer,harvest,rain,temp))

        conn.commit()
        conn.close()

        schedule={
        "crop":crop,
        "soil":soil,
        "sow":sow.date(),
        "irrigation":irrigation.date(),
        "fertilizer":fertilizer.date(),
        "harvest":harvest.date(),
        "temp":temp
        }

    return render_template("smart_calendar.html",schedule=schedule)

    if "username" not in session:
        return redirect("/login")

    tasks=[
        "🌱 Seed Sowing - Monday",
        "💧 Irrigation - Wednesday",
        "🌿 Fertilizer Application - Friday",
        "🚜 Harvest Planning - Sunday"
    ]

    return render_template("calendar.html",tasks=tasks)

# ==================================================

@app.route("/yield", methods=["GET","POST"])
def yield_prediction():

    result=None

    if request.method=="POST":

        crop=request.form["crop"]
        soil=request.form["soil"]
        rainfall=float(request.form["rainfall"])
        temp=float(request.form["temp"])
        land=float(request.form["land"])

        # encode crop & soil
        crop_encoded=crop_encoder.transform([crop])[0]
        soil_encoded=soil_encoder.transform([soil])[0]

        # ML prediction
        prediction=yield_model.predict([[crop_encoded,soil_encoded,rainfall,temp,land]])

        result=round(prediction[0],2)

    return render_template("yield.html",result=result)

@app.route("/market", methods=["GET","POST"])
def market_prediction():

    result=None

    if request.method=="POST":

        crop=request.form["crop"]
        month=int(request.form["month"])
        demand=int(request.form["demand"])

        crop_encoded=market_crop_encoder.transform([crop])[0]

        prediction=market_model.predict([[crop_encoded,month,demand]])

        result=round(prediction[0],2)

    return render_template("market.html",result=result)

@app.route("/assistant", methods=["GET","POST"])
def assistant():

    question=None
    answer=None

    if request.method=="POST":

        question=request.form["question"].lower()

        questions_list = farming_data["Question"].tolist()

        match = get_close_matches(question, questions_list, n=1, cutoff=0.4)

        if match:
            answer = farming_data[farming_data["Question"]==match[0]]["Answer"].values[0]
        else:
            answer = "Sorry, I don't know the answer. Please ask another farming question."

    return render_template("assistant.html",question=question,answer=answer)

# ================= RUN =================

if __name__=="__main__":
    app.run(debug=True)
