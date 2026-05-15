import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

class StudentPerformanceModel:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.feature_columns = None
        
    def load_data(self, filepath):
        """Load the student performance dataset"""
        self.df = pd.read_csv(filepath)
        return self.df
    
    def preprocess_data(self):
        """Preprocess the data for training"""
        self.df = self.df.dropna()
        
        self.feature_columns = [
            'StudyHours', 'Attendance', 'Resources', 'Extracurricular',
            'Motivation', 'Internet', 'Gender', 'Age', 'LearningStyle',
            'OnlineCourses', 'Discussions', 'AssignmentCompletion',
            'ExamScore', 'EduTech', 'StressLevel'
        ]
        
        X = self.df[self.feature_columns]
        y = self.df['FinalGrade']
        
        return X, y
    
    def train_model(self):
        """Train the Random Forest model"""
        X, y = self.preprocess_data()
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        self.model = RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            max_depth=10
        )
        
        self.model.fit(X_train_scaled, y_train)
        
        y_pred = self.model.predict(X_test_scaled)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        print(f"Model Performance:")
        print(f"Mean Absolute Error: {mae:.2f}")
        print(f"R² Score: {r2:.2f}")
        
        return mae, r2
    
    def save_model(self, model_path='student_model.pkl'):
        """Save the trained model and scaler"""
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_columns': self.feature_columns
        }
        joblib.dump(model_data, model_path)
        print(f"Model saved to {model_path}")
    
    def load_model(self, model_path='student_model.pkl'):
        """Load the trained model"""
        model_data = joblib.load(model_path)
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.feature_columns = model_data['feature_columns']
        print(f"Model loaded from {model_path}")
    
    def predict(self, input_data):
        """Make predictions on new data"""
        if self.model is None:
            raise ValueError("Model not trained or loaded")
        
        if isinstance(input_data, dict):
            input_df = pd.DataFrame([input_data])
        else:
            input_df = input_data
        
        for col in self.feature_columns:
            if col not in input_df.columns:
                input_df[col] = 0
        
        X = input_df[self.feature_columns]
        X_scaled = self.scaler.transform(X)
        
        prediction = self.model.predict(X_scaled)
        return prediction[0]
    
    def get_feature_importance(self):
        """Get feature importance from the trained model"""
        if self.model is None:
            raise ValueError("Model not trained")
        
        importance = self.model.feature_importances_
        feature_importance = pd.DataFrame({
            'Feature': self.feature_columns,
            'Importance': importance
        }).sort_values('Importance', ascending=False)
        
        return feature_importance
    
    def visualize_feature_importance(self):
        """Create a visualization of feature importance"""
        importance_df = self.get_feature_importance()
        
        plt.figure(figsize=(12, 8))
        sns.barplot(data=importance_df, x='Importance', y='Feature')
        plt.title('Feature Importance in Student Performance Prediction')
        plt.xlabel('Importance Score')
        plt.tight_layout()
        plt.savefig('static/feature_importance.png', dpi=300, bbox_inches='tight')
        plt.close()

if __name__ == "__main__":
    sp_model = StudentPerformanceModel()
    
    sp_model.load_data('student_performance.csv')
    mae, r2 = sp_model.train_model()
    
    sp_model.save_model('student_model.pkl')
    
    sp_model.visualize_feature_importance()
    
    sample_input = {
        'StudyHours': 20,
        'Attendance': 75,
        'Resources': 1,
        'Extracurricular': 1,
        'Motivation': 1,
        'Internet': 1,
        'Gender': 0,
        'Age': 20,
        'LearningStyle': 2,
        'OnlineCourses': 10,
        'Discussions': 1,
        'AssignmentCompletion': 80,
        'ExamScore': 75,
        'EduTech': 1,
        'StressLevel': 1
    }
    
    prediction = sp_model.predict(sample_input)
    print(f"\nSample Prediction: {prediction:.2f}")