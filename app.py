from flask import Flask, render_template, request, jsonify  # type: ignore
import pickle
import pandas as pd  # type: ignore
import os

app = Flask(__name__)

# Model features required in the exact order
MODEL_FEATURES = [
    'Study_Hours_Weekly', 'Attendance_Rate_Pct', 'Assignment_Score',
    'Midterm_Score', 'Final_Exam_Score', 'Participation_Score',
    'Course_Business Management', 'Course_Creative Writing',
    'Course_Data Science', 'Course_Environmental Science',
    'Course_Introduction to Computer Science', 'Course_Macroeconomics',
    'Course_Physics 101', 'Course_Psychology', 'Course_World History',
    'Combined_Scores', 'Study_Attendance_Interaction'
]

# Continuous features that were scaled during training
SCALING_STATS = {
    "Study_Hours_Weekly": {
        "mean": 13.3622,
        "std": 6.6457
    },
    "Attendance_Rate_Pct": {
        "mean": 84.784,
        "std": 8.8046
    },
    "Assignment_Score": {
        "mean": 72.4308,
        "std": 13.6624
    },
    "Midterm_Score": {
        "mean": 72.274,
        "std": 14.7602
    },
    "Final_Exam_Score": {
        "mean": 71.7024,
        "std": 15.7824
    },
    "Participation_Score": {
        "mean": 7.2058,
        "std": 1.6053
    },
    "Combined_Scores": {
        "mean": 216.4072,
        "std": 40.2811
    },
    "Study_Attendance_Interaction": {
        "mean": 1134.2246,
        "std": 582.4785
    }
}

COURSES = [
    'Business Management', 'Creative Writing', 'Data Science', 'Environmental Science',
    'Introduction to Computer Science', 'Macroeconomics', 'Physics 101', 'Psychology', 'World History'
]

# Load the logistic regression model
MODEL_PATH = 'best_student_performance_model.pkl'
model = None

if os.path.exists(MODEL_PATH):
    try:
        with open(MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Error loading model: {e}")
else:
    print(f"Warning: {MODEL_PATH} not found.")

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html', courses=COURSES, prediction=None)

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded on server."}), 500
        
    try:
        # Extract inputs from form or JSON request
        if request.is_json:
            data = request.get_json()
        else:
            data = request.form

        # Parse numeric fields
        study_hours = float(data.get('study_hours', 0.0))
        attendance = float(data.get('attendance', 0.0))
        assignment_score = float(data.get('assignment_score', 0.0))
        midterm_score = float(data.get('midterm_score', 0.0))
        final_exam_score = float(data.get('final_exam_score', 0.0))
        participation_score = float(data.get('participation_score', 0.0))
        selected_course = data.get('course', '')

        # Calculate engineered features
        combined_scores = assignment_score + midterm_score + final_exam_score
        study_attendance_interaction = study_hours * attendance

        # Construct raw inputs dictionary
        raw_inputs = {
            'Study_Hours_Weekly': study_hours,
            'Attendance_Rate_Pct': attendance,
            'Assignment_Score': assignment_score,
            'Midterm_Score': midterm_score,
            'Final_Exam_Score': final_exam_score,
            'Participation_Score': participation_score,
            'Combined_Scores': combined_scores,
            'Study_Attendance_Interaction': study_attendance_interaction
        }

        # One-hot encode the selected course
        for course in COURSES:
            col_name = f"Course_{course}"
            raw_inputs[col_name] = 1.0 if selected_course == course else 0.0

        # Scale the continuous features using precomputed stats
        scaled_inputs = {}
        for feature, value in raw_inputs.items():
            if feature in SCALING_STATS:
                mean = SCALING_STATS[feature]['mean']
                std = SCALING_STATS[feature]['std']
                scaled_inputs[feature] = (value - mean) / std
            else:
                scaled_inputs[feature] = value

        # Convert to DataFrame with correct feature order
        input_df = pd.DataFrame([scaled_inputs])[MODEL_FEATURES]

        # Get prediction and probabilities
        prediction_class = int(model.predict(input_df)[0])
        prediction_prob = float(model.predict_proba(input_df)[0][1])

        result = {
            "prediction_class": prediction_class,
            "prediction_prob": round(prediction_prob * 100, 2),
            "label": "High Performer / Pass" if prediction_class == 1 else "Standard Performer / Fail",
            "inputs": {
                "study_hours": study_hours,
                "attendance": attendance,
                "assignment_score": assignment_score,
                "midterm_score": midterm_score,
                "final_exam_score": final_exam_score,
                "participation_score": participation_score,
                "course": selected_course
            }
        }

        if request.is_json:
            return jsonify(result)
        
        return render_template('index.html', courses=COURSES, prediction=result)

    except Exception as e:
        if request.is_json:
            return jsonify({"error": str(e)}), 400
        return render_template('index.html', courses=COURSES, error=str(e))

if __name__ == '__main__':
    app.run(debug=True, port=5000)
