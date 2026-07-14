from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime
import pickle
import json
import numpy as np
import os

from dotenv import load_dotenv
from groq import Groq

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

print("Groq key loaded:", GROQ_API_KEY is not None)

# ============================================================
# APP CONFIGURATION
# ============================================================
app = Flask(__name__)
app.config['SECRET_KEY'] = 'maternal_risk_futa_2026_ondo'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///maternal.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

DOCTOR_ACCESS_CODE = 'FUTA2026DOC'

HOSPITALS = [
    'Mother and Child Hospital, Akure',
    'FUTA Teaching Hospital, Akure',
    'Ondo State Specialist Hospital, Akure',
    'University of Medical Sciences Teaching Hospital (UNIMEDTH), Ondo',
    'General Hospital, Ikare',
    'General Hospital, Owo',
    'General Hospital, Akure',
    'Other'
]

db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'
login_manager.login_message = 'Please login to access this page.'
login_manager.login_message_category = 'info'

# ============================================================
# DATABASE MODELS
# ============================================================
class User(UserMixin, db.Model):
    __tablename__ = 'users'
    id = db.Column(db.Integer, primary_key=True)
    full_name = db.Column(db.String(150), nullable=False)
    email = db.Column(db.String(150), unique=True, nullable=False)
    password = db.Column(db.String(256), nullable=False)
    role = db.Column(db.String(20), nullable=False)
    phone = db.Column(db.String(20), nullable=True)
    hospital = db.Column(db.String(200), nullable=False)
    preferred_doctor_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    assessments = db.relationship('Assessment', foreign_keys='Assessment.patient_id', backref='patient', lazy=True)
    preferred_doctor = db.relationship('User', foreign_keys=[preferred_doctor_id], remote_side=[id])

class Assessment(db.Model):
    __tablename__ = 'assessments'
    id = db.Column(db.Integer, primary_key=True)
    patient_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    age = db.Column(db.Float, nullable=False)
    systolic_bp = db.Column(db.Float, nullable=False)
    diastolic_bp = db.Column(db.Float, nullable=False)
    body_temp = db.Column(db.Float, nullable=False)
    heart_rate = db.Column(db.Float, nullable=False)
    weight = db.Column(db.Float, nullable=False)
    height = db.Column(db.Float, nullable=False)
    bmi = db.Column(db.Float, nullable=False)
    risk_level = db.Column(db.String(20), nullable=False)
    submitted_at = db.Column(db.DateTime, default=datetime.utcnow)

    notes = db.relationship('DoctorNote', backref='assessment', lazy=True)

class DoctorNote(db.Model):
    __tablename__ = 'doctor_notes'
    id = db.Column(db.Integer, primary_key=True)
    assessment_id = db.Column(db.Integer, db.ForeignKey('assessments.id'), nullable=False)
    doctor_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    note = db.Column(db.Text, nullable=True)
    reviewed = db.Column(db.Boolean, default=False)
    reviewed_at = db.Column(db.DateTime, nullable=True)

    doctor = db.relationship('User', foreign_keys=[doctor_id])

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# ============================================================
# LOAD ML MODEL
# No scaler needed — Gradient Boosting is scale-invariant
# ============================================================
def load_model():
    base = os.path.join(os.path.dirname(__file__), 'model_files')
    with open(os.path.join(base, 'maternal_risk_model.pkl'), 'rb') as f:
        model = pickle.load(f)
    with open(os.path.join(base, 'label_encoder.pkl'), 'rb') as f:
        le = pickle.load(f)
    with open(os.path.join(base, 'feature_columns.json'), 'r') as f:
        feature_cols = json.load(f)
    return model, le, feature_cols

model, le, feature_cols = load_model()

# ============================================================
# EXPLAINABLE AI — RULE-BASED EXPLANATIONS
# ============================================================
def generate_explanation(age, sbp, dbp, temp, hr, bmi, risk_level):
    reasons = []
    what_to_do = []
    what_not_to_do = []
    urgent = False

    # HIGH RISK triggers
    if sbp >= 140:
        reasons.append(f"Your Systolic Blood Pressure is {sbp} mmHg, which is above the safe limit of 140 mmHg. This may indicate gestational hypertension or preeclampsia.")
    if dbp >= 90:
        reasons.append(f"Your Diastolic Blood Pressure is {dbp} mmHg, which exceeds the safe limit of 90 mmHg.")
    if bmi >= 35:
        reasons.append(f"Your BMI is {bmi:.1f}, which falls in the severely obese range (>=35). This increases pregnancy complications.")
    if age < 18:
        reasons.append(f"Your age ({int(age)}) indicates an adolescent pregnancy, which carries higher health risks for both mother and baby.")
    if age > 40:
        reasons.append(f"Your age ({int(age)}) is above 40, which is classified as advanced maternal age and carries higher pregnancy risks.")
    if temp >= 38:
        reasons.append(f"Your body temperature is {temp}°C, which indicates a fever. Fever during pregnancy requires immediate medical attention.")
    if hr >= 100:
        reasons.append(f"Your heart rate is {hr} bpm, which is above the safe range of 100 bpm. Rapid heart rate during pregnancy can indicate complications.")

    # MID RISK triggers
    if 130 <= sbp <= 139:
        reasons.append(f"Your Systolic Blood Pressure is {sbp} mmHg, which is in the pre-hypertensive range (130-139 mmHg).")
    if 85 <= dbp <= 89:
        reasons.append(f"Your Diastolic Blood Pressure is {dbp} mmHg, which is slightly elevated (85-89 mmHg).")
    if 30 <= bmi <= 34.9:
        reasons.append(f"Your BMI is {bmi:.1f}, which falls in the obese range (30-34.9). This is a risk factor during pregnancy.")
    if 36 <= age <= 40:
        reasons.append(f"Your age ({int(age)}) is between 36-40 years, which is considered elevated maternal age.")
    if 37.5 <= temp <= 37.9:
        reasons.append(f"Your body temperature is {temp}°C, which is slightly above normal (37.5-37.9°C). Monitor for developing fever.")
    if 90 <= hr <= 99:
        reasons.append(f"Your heart rate is {hr} bpm, which is slightly elevated (90-99 bpm). Rest and monitor closely.")

    if risk_level == 'High Risk':
        urgent = True
        what_to_do = [
            "Visit your nearest hospital or antenatal clinic IMMEDIATELY",
            "Call your doctor or preferred healthcare provider right away",
            "Rest completely and avoid any strenuous activity",
            "Drink plenty of water and stay hydrated",
            "Take any prescribed medications as directed",
            "Ask someone to accompany you to the hospital",
        ]
        what_not_to_do = [
            "Do NOT ignore these warning signs",
            "Do NOT drive yourself to the hospital if you feel unwell",
            "Do NOT take any unprescribed medication",
            "Do NOT engage in heavy physical activity",
            "Do NOT skip your antenatal appointment",
        ]
    elif risk_level == 'Mid Risk':
        urgent = False
        what_to_do = [
            "Schedule an antenatal appointment within the next 48 hours",
            "Monitor your blood pressure daily if possible",
            "Rest adequately — at least 8 hours of sleep per night",
            "Eat a balanced diet low in salt and sugar",
            "Stay hydrated — drink at least 8 glasses of water daily",
            "Attend all scheduled antenatal checkups",
        ]
        what_not_to_do = [
            "Do NOT skip your next antenatal appointment",
            "Do NOT consume salty or processed foods",
            "Do NOT engage in stressful activities",
            "Do NOT stand for long periods without rest",
            "Do NOT self-medicate",
        ]
    else:
        urgent = False
        what_to_do = [
            "Continue attending your regular antenatal checkups",
            "Maintain a healthy balanced diet",
            "Exercise lightly — walking is recommended",
            "Get adequate rest and sleep",
            "Stay hydrated throughout the day",
            "Keep monitoring your vitals regularly",
        ]
        what_not_to_do = [
            "Do NOT skip antenatal appointments even if you feel fine",
            "Do NOT smoke or consume alcohol",
            "Do NOT take unprescribed medications",
            "Do NOT ignore any unusual symptoms",
        ]

    if not reasons:
        if risk_level == 'Low Risk':
            reasons.append("All your vital signs are within the normal healthy range for pregnancy. Keep up the good work!")
        elif risk_level == 'Mid Risk':
            reasons.append("Some of your vital sign combinations suggest a moderate risk level requiring close monitoring.")

    return {
        'reasons': reasons,
        'what_to_do': what_to_do,
        'what_not_to_do': what_not_to_do,
        'urgent': urgent
    }

# ============================================================
# GROQ AI SUMMARY — PATIENT + DOCTOR LANGUAGE
# ============================================================
groq_client = Groq(api_key=GROQ_API_KEY)

def generate_ai_summary(age, sbp, dbp, temp, hr, bmi, risk_level, patient_name="Patient"):
    """
    Returns a dict with two AI-generated summaries:
      - patient_summary: warm, plain-language, non-clinical, addressed by name
      - doctor_summary: concise, clinical, actionable

    Falls back to a safe default if Groq is unavailable
    (missing key, rate limit, network issue, etc.)
    """
    first_name = patient_name.strip().split(" ")[0] if patient_name else "Patient"

    vitals_text = (
        f"Age: {int(age)}, Systolic BP: {sbp} mmHg, Diastolic BP: {dbp} mmHg, "
        f"Body Temperature: {temp}°C, Heart Rate: {hr} bpm, BMI: {bmi:.1f}"
    )

    fallback = {
        'patient_summary': f"Hi {first_name}, your AI summary is temporarily unavailable. Please review your results with your doctor.",
        'doctor_summary': "AI summary is temporarily unavailable. Please refer to the rule-based explanation above."
    }

    if not GROQ_API_KEY:
        return fallback

    try:
        patient_response = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a caring maternal health assistant speaking directly "
                        "to a pregnant woman in Nigeria. Explain her risk assessment in "
                        "simple, warm, reassuring, non-alarming language. Avoid medical "
                        "jargon. Keep it to 3-4 short sentences. Encourage her to see a "
                        "doctor if the risk is Mid or High, without causing panic. "
                        f"Address her by her first name, '{first_name}', naturally within "
                        f"the first sentence (e.g. 'Hi {first_name}, ...' or "
                        f"'{first_name}, based on your results...'). Do NOT use generic "
                        "letter-style greetings like 'Dear,' or 'Dear Patient,'."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Patient name: {first_name}\nVitals: {vitals_text}\nRisk Level: {risk_level}\n\nWrite a patient-friendly summary.",
                },
            ],
            temperature=0.4,
            max_tokens=250,
        )

        doctor_response = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a clinical decision-support assistant writing for a "
                        "doctor or midwife in Nigeria. Summarize the patient's maternal "
                        "risk assessment concisely and clinically. Highlight abnormal "
                        "vitals, the WHO thresholds they breach, and suggest a general "
                        "next clinical step. Keep it to 3-4 sentences, professional tone. "
                        "Refer to the patient by age and risk classification, not by name."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Vitals: {vitals_text}\nRisk Level: {risk_level}\n\nWrite a doctor-facing clinical summary.",
                },
            ],
            temperature=0.3,
            max_tokens=250,
        )

        return {
            'patient_summary': patient_response.choices[0].message.content.strip(),
            'doctor_summary': doctor_response.choices[0].message.content.strip()
        }

    except Exception as e:
        print(f"[Groq Error] {e}")
        return fallback

# ============================================================
# ROUTES — GENERAL
# ============================================================
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))

    if request.method == 'POST':
        full_name = request.form.get('full_name').strip()
        email = request.form.get('email').strip().lower()
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')
        role = request.form.get('role')
        phone = request.form.get('phone').strip()
        hospital = request.form.get('hospital').strip()
        access_code = request.form.get('access_code', '').strip()

        if not all([full_name, email, password, confirm_password, role, hospital]):
            flash('Please fill in all required fields.', 'danger')
            return render_template('register.html', hospitals=HOSPITALS)

        if password != confirm_password:
            flash('Passwords do not match.', 'danger')
            return render_template('register.html', hospitals=HOSPITALS)

        if len(password) < 6:
            flash('Password must be at least 6 characters.', 'danger')
            return render_template('register.html', hospitals=HOSPITALS)

        if role == 'doctor' and access_code != DOCTOR_ACCESS_CODE:
            flash('Invalid Doctor Access Code. Please contact your hospital administrator.', 'danger')
            return render_template('register.html', hospitals=HOSPITALS)

        existing_user = User.query.filter_by(email=email).first()
        if existing_user:
            flash('An account with this email already exists.', 'danger')
            return render_template('register.html', hospitals=HOSPITALS)

        hashed_password = generate_password_hash(password)
        new_user = User(
            full_name=full_name,
            email=email,
            password=hashed_password,
            role=role,
            phone=phone,
            hospital=hospital
        )
        db.session.add(new_user)
        db.session.commit()

        flash('Account created successfully! Please login.', 'success')
        return redirect(url_for('login'))

    return render_template('register.html', hospitals=HOSPITALS)

@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))

    if request.method == 'POST':
        email = request.form.get('email').strip().lower()
        password = request.form.get('password')

        user = User.query.filter_by(email=email).first()

        if not user or not check_password_hash(user.password, password):
            flash('Invalid email or password.', 'danger')
            return render_template('login.html')

        login_user(user)

        if user.role == 'doctor':
            return redirect(url_for('doctor_dashboard'))
        else:
            return redirect(url_for('patient_dashboard'))

    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash('You have been logged out.', 'info')
    return redirect(url_for('index'))

@app.route('/dashboard')
@login_required
def dashboard():
    if current_user.role == 'doctor':
        return redirect(url_for('doctor_dashboard'))
    return redirect(url_for('patient_dashboard'))

# ============================================================
# ROUTES — PATIENT PORTAL
# ============================================================
@app.route('/patient/dashboard')
@login_required
def patient_dashboard():
    if current_user.role != 'patient':
        flash('Access denied.', 'danger')
        return redirect(url_for('doctor_dashboard'))

    assessments = Assessment.query.filter_by(patient_id=current_user.id)\
        .order_by(Assessment.submitted_at.desc()).all()

    last_assessment = assessments[0] if assessments else None
    preferred_doctor = current_user.preferred_doctor

    return render_template('patient_dashboard.html',
                           assessments=assessments,
                           last_assessment=last_assessment,
                           preferred_doctor=preferred_doctor)

@app.route('/patient/assessment', methods=['GET', 'POST'])
@login_required
def assessment():
    if current_user.role != 'patient':
        flash('Access denied.', 'danger')
        return redirect(url_for('doctor_dashboard'))

    if request.method == 'POST':
        try:
            age = float(request.form.get('age'))
            sbp = float(request.form.get('systolic_bp'))
            dbp = float(request.form.get('diastolic_bp'))
            temp = float(request.form.get('body_temp'))
            hr = float(request.form.get('heart_rate'))
            weight = float(request.form.get('weight'))
            height_cm = float(request.form.get('height'))

            # Calculate BMI from weight and height
            height_m = height_cm / 100
            bmi = round(weight / (height_m ** 2), 2)

            # ML model prediction — Gradient Boosting, no scaling needed
            input_data = np.array([[age, sbp, dbp, temp, hr, bmi]])
            prediction = model.predict(input_data)
            risk_level = le.inverse_transform(prediction)[0]

            # Generate Explainable AI explanation
            explanation = generate_explanation(
                age, sbp, dbp, temp, hr, bmi, risk_level)

            # Generate Groq AI summaries (patient + doctor language)
            ai_summary = generate_ai_summary(
                age, sbp, dbp, temp, hr, bmi, risk_level,
                patient_name=current_user.full_name)

            # Save assessment to database
            new_assessment = Assessment(
                patient_id=current_user.id,
                age=age,
                systolic_bp=sbp,
                diastolic_bp=dbp,
                body_temp=temp,
                heart_rate=hr,
                weight=weight,
                height=height_cm,
                bmi=bmi,
                risk_level=risk_level
            )
            db.session.add(new_assessment)
            db.session.commit()

            return render_template('result.html',
                                   assessment=new_assessment,
                                   explanation=explanation,
                                   ai_summary=ai_summary,
                                   bmi=bmi)

        except (ValueError, TypeError):
            flash('Please enter valid numeric values for all fields.', 'danger')
            return render_template('assessment.html')

    return render_template('assessment.html')

@app.route('/patient/history')
@login_required
def history():
    if current_user.role != 'patient':
        flash('Access denied.', 'danger')
        return redirect(url_for('doctor_dashboard'))

    assessments = Assessment.query.filter_by(patient_id=current_user.id)\
        .order_by(Assessment.submitted_at.desc()).all()

    return render_template('history.html', assessments=assessments)

@app.route('/patient/result/<int:assessment_id>')
@login_required
def view_result(assessment_id):
    assessment = Assessment.query.get_or_404(assessment_id)

    if current_user.role == 'patient' and \
       assessment.patient_id != current_user.id:
        flash('Access denied.', 'danger')
        return redirect(url_for('patient_dashboard'))

    explanation = generate_explanation(
        assessment.age, assessment.systolic_bp,
        assessment.diastolic_bp, assessment.body_temp,
        assessment.heart_rate, assessment.bmi,
        assessment.risk_level
    )

    ai_summary = generate_ai_summary(
        assessment.age, assessment.systolic_bp,
        assessment.diastolic_bp, assessment.body_temp,
        assessment.heart_rate, assessment.bmi,
        assessment.risk_level,
        patient_name=assessment.patient.full_name
    )

    return render_template('result.html',
                           assessment=assessment,
                           explanation=explanation,
                           ai_summary=ai_summary,
                           bmi=assessment.bmi)

@app.route('/patient/update-doctor', methods=['POST'])
@login_required
def update_preferred_doctor():
    if current_user.role != 'patient':
        flash('Access denied.', 'danger')
        return redirect(url_for('index'))

    doctor_id = request.form.get('preferred_doctor_id')

    if doctor_id == '' or doctor_id is None:
        current_user.preferred_doctor_id = None
        db.session.commit()
        flash('Preferred doctor removed.', 'info')
    else:
        doctor = User.query.filter_by(
            id=int(doctor_id), role='doctor',
            hospital=current_user.hospital).first()
        if doctor:
            current_user.preferred_doctor_id = doctor.id
            db.session.commit()
            flash(f'Preferred doctor updated to {doctor.full_name}.', 'success')
        else:
            flash('Doctor not found.', 'danger')

    return redirect(url_for('patient_dashboard'))

# ============================================================
# ROUTES — DOCTOR PORTAL
# ============================================================
@app.route('/doctor/dashboard')
@login_required
def doctor_dashboard():
    if current_user.role != 'doctor':
        flash('Access denied.', 'danger')
        return redirect(url_for('patient_dashboard'))

    my_patients = db.session.query(User, Assessment)\
        .join(Assessment, User.id == Assessment.patient_id)\
        .filter(User.preferred_doctor_id == current_user.id)\
        .order_by(Assessment.submitted_at.desc()).all()

    all_patients = db.session.query(User, Assessment)\
        .join(Assessment, User.id == Assessment.patient_id)\
        .filter(User.hospital == current_user.hospital)\
        .order_by(Assessment.submitted_at.desc()).all()

    unreviewed_high_risk = db.session.query(User, Assessment)\
        .join(Assessment, User.id == Assessment.patient_id)\
        .filter(User.hospital == current_user.hospital)\
        .filter(Assessment.risk_level == 'High Risk')\
        .outerjoin(DoctorNote, Assessment.id == DoctorNote.assessment_id)\
        .filter(DoctorNote.id == None)\
        .order_by(Assessment.submitted_at.desc()).all()

    total_patients = len(set([p.User.id for p in all_patients]))
    high_risk_count = len([p for p in all_patients if p.Assessment.risk_level == 'High Risk'])
    mid_risk_count = len([p for p in all_patients if p.Assessment.risk_level == 'Mid Risk'])
    low_risk_count = len([p for p in all_patients if p.Assessment.risk_level == 'Low Risk'])
    unreviewed_count = len(unreviewed_high_risk)

    return render_template('doctor_dashboard.html',
                           my_patients=my_patients,
                           all_patients=all_patients,
                           unreviewed_high_risk=unreviewed_high_risk,
                           total_patients=total_patients,
                           high_risk_count=high_risk_count,
                           mid_risk_count=mid_risk_count,
                           low_risk_count=low_risk_count,
                           unreviewed_count=unreviewed_count)

@app.route('/doctor/patients')
@login_required
def patient_list():
    if current_user.role != 'doctor':
        flash('Access denied.', 'danger')
        return redirect(url_for('patient_dashboard'))

    risk_filter = request.args.get('risk', 'all')

    query = db.session.query(User, Assessment)\
        .join(Assessment, User.id == Assessment.patient_id)\
        .filter(User.hospital == current_user.hospital)

    if risk_filter != 'all':
        query = query.filter(
            Assessment.risk_level == risk_filter.replace(
                '-', ' ').title())

    patients = query.order_by(Assessment.submitted_at.desc()).all()

    return render_template('patient_list.html',
                           patients=patients,
                           risk_filter=risk_filter)

@app.route('/doctor/patient/<int:patient_id>')
@login_required
def patient_detail(patient_id):
    if current_user.role != 'doctor':
        flash('Access denied.', 'danger')
        return redirect(url_for('patient_dashboard'))

    patient = User.query.get_or_404(patient_id)

    if patient.hospital != current_user.hospital:
        flash('Access denied — patient not from your hospital.', 'danger')
        return redirect(url_for('doctor_dashboard'))

    assessments = Assessment.query.filter_by(patient_id=patient_id)\
        .order_by(Assessment.submitted_at.desc()).all()

    assessments_with_explanation = []
    for a in assessments:
        explanation = generate_explanation(
            a.age, a.systolic_bp, a.diastolic_bp,
            a.body_temp, a.heart_rate, a.bmi,
            a.risk_level
        )
        ai_summary = generate_ai_summary(
            a.age, a.systolic_bp, a.diastolic_bp,
            a.body_temp, a.heart_rate, a.bmi,
            a.risk_level,
            patient_name=patient.full_name
        )
        note = DoctorNote.query.filter_by(
            assessment_id=a.id).first()
        assessments_with_explanation.append({
            'assessment': a,
            'explanation': explanation,
            'doctor_ai_summary': ai_summary['doctor_summary'],
            'note': note
        })

    return render_template('patient_detail.html',
                           patient=patient,
                           assessments_with_explanation=assessments_with_explanation)

@app.route('/doctor/add-note/<int:assessment_id>', methods=['POST'])
@login_required
def add_note(assessment_id):
    if current_user.role != 'doctor':
        flash('Access denied.', 'danger')
        return redirect(url_for('index'))

    assessment = Assessment.query.get_or_404(assessment_id)
    patient = User.query.get(assessment.patient_id)

    if patient.hospital != current_user.hospital:
        flash('Access denied.', 'danger')
        return redirect(url_for('doctor_dashboard'))

    note_text = request.form.get('note', '').strip()
    reviewed = request.form.get('reviewed') == 'on'

    existing_note = DoctorNote.query.filter_by(
        assessment_id=assessment_id).first()

    if existing_note:
        existing_note.note = note_text
        existing_note.reviewed = reviewed
        existing_note.doctor_id = current_user.id
        if reviewed:
            existing_note.reviewed_at = datetime.utcnow()
    else:
        new_note = DoctorNote(
            assessment_id=assessment_id,
            doctor_id=current_user.id,
            note=note_text,
            reviewed=reviewed,
            reviewed_at=datetime.utcnow() if reviewed else None
        )
        db.session.add(new_note)

    db.session.commit()
    flash('Note saved successfully.', 'success')
    return redirect(url_for('patient_detail',
                            patient_id=assessment.patient_id))

@app.route('/doctor/notifications')
@login_required
def doctor_notifications():
    if current_user.role != 'doctor':
        flash('Access denied.', 'danger')
        return redirect(url_for('patient_dashboard'))

    unreviewed_high_risk = db.session.query(User, Assessment)\
        .join(Assessment, User.id == Assessment.patient_id)\
        .filter(User.hospital == current_user.hospital)\
        .filter(Assessment.risk_level == 'High Risk')\
        .outerjoin(DoctorNote, Assessment.id == DoctorNote.assessment_id)\
        .filter(DoctorNote.id == None)\
        .order_by(Assessment.submitted_at.desc()).all()

    return render_template('doctor_notifications.html',
                           unreviewed_high_risk=unreviewed_high_risk)

# ============================================================
# API — get doctors by hospital (for registration dropdown)
# ============================================================
@app.route('/api/doctors/<hospital>')
def get_doctors_by_hospital(hospital):
    doctors = User.query.filter_by(role='doctor', hospital=hospital).all()
    return jsonify([{'id': d.id, 'name': d.full_name} for d in doctors])

# ============================================================
# DATABASE INITIALIZATION
# Runs on every import (both `python app.py` locally and
# `gunicorn app:app` in production) so tables always exist.
# ============================================================
with app.app_context():
    db.create_all()

# ============================================================
# RUN APP
# ============================================================
if __name__ == '__main__':
    app.run(debug=True)