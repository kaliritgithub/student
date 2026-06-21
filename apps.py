import os
import json
import pandas as pd  # type: ignore

CSV_PATH = r'C:\Users\Administrator\Downloads\student_performance_dataset.csv'

def main():
    if not os.path.exists(CSV_PATH):
        print(f"Error: Dataset file not found at {CSV_PATH}")
        return

    try:
        # Load dataset
        df = pd.read_csv(CSV_PATH)

        features = [
            'Study_Hours_Weekly', 'Attendance_Rate_Pct', 'Assignment_Score',
            'Midterm_Score', 'Final_Exam_Score', 'Participation_Score'
        ]
        
        # Engineering features
        df['Combined_Scores'] = df['Assignment_Score'] + df['Midterm_Score'] + df['Final_Exam_Score']
        df['Study_Attendance_Interaction'] = df['Study_Hours_Weekly'] * df['Attendance_Rate_Pct']

        all_feats = features + ['Combined_Scores', 'Study_Attendance_Interaction']
        stats = {}
        for col in all_feats:
            stats[col] = {
                'mean': float(df[col].mean()),
                'std': float(df[col].std())
            }

        print(json.dumps(stats, indent=2))
    except Exception as e:
        print(f"An error occurred while processing the dataset: {e}")

if __name__ == '__main__':
    main()
