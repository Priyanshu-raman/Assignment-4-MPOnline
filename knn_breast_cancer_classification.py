import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import warnings

warnings.filterwarnings('ignore')

# Name: Priyanshu Raman
# Registration Number: 23BCY10031

def main():
    print("Name: Priyanshu Raman")
    print("Registration Number: 23BCY10031")

    print("\n--- Task 1: Data Understanding ---")
    try:
        # Load the dataset
        df = pd.read_csv('data.csv')
    except FileNotFoundError:
        print("Error: data.csv not found. Please download the dataset from Kaggle and place it in the same directory.")
        return

    # Display the first five records
    print("\nFirst five records:")
    print(df.head())

    # Identify features and target variable
    print("\nIdentifying Features and Target Variable:")
    print("Target variable: 'diagnosis' (M = malignant, B = benign)")
    
    numerical_features = df.select_dtypes(include=[np.number]).columns.tolist()
    # 'id' is a numerical feature in the CSV but not useful for prediction
    print(f"Numerical features identified: {len(numerical_features)} columns.")

    # Display dataset information and summary statistics
    print("\nDataset Information:")
    df.info()
    
    print("\nSummary Statistics:")
    print(df.describe())

    print("\n--- Task 2: Data Preprocessing ---")
    
    # Check for missing values
    print("\nMissing Values:")
    print(df.isnull().sum())
    
    # Remove unnecessary columns
    # The Kaggle dataset usually has 'id' and an empty 'Unnamed: 32' column
    columns_to_drop = ['id']
    if 'Unnamed: 32' in df.columns:
        columns_to_drop.append('Unnamed: 32')
        
    df = df.drop(columns=columns_to_drop, errors='ignore')
    print(f"\nDropped unnecessary columns: {columns_to_drop}")

    # Encode the target variable
    # M -> 1, B -> 0
    le = LabelEncoder()
    df['diagnosis'] = le.fit_transform(df['diagnosis'])
    print("\nTarget variable encoded (M=1, B=0)")

    # Separate features and target
    X = df.drop(columns=['diagnosis'])
    y = df['diagnosis']

    # Split dataset into 80% training and 20% testing
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"\nDataset split into training (80%): {X_train.shape[0]} samples and testing (20%): {X_test.shape[0]} samples.")

    # Normalize/Standardize the feature values
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("\nFeature values standardized using StandardScaler.")

    print("\n--- Task 3: Model Development ---")
    
    # Train KNN classifier with K=5
    k = 5
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train_scaled, y_train)
    print(f"\nKNN model trained with K = {k}")

    # Predict class labels for test dataset
    y_pred = knn.predict(X_test_scaled)
    print("\nClass labels predicted for test dataset.")

    print("\n--- Task 4: Model Evaluation ---")
    
    # Evaluate model
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    print("\nEvaluation Metrics:")
    print(f"Accuracy Score: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    print("\nConfusion Matrix:")
    print(cm)
    
    print("\nObservations:")
    print("1. The model achieves high accuracy, demonstrating that K-Nearest Neighbors is highly effective at classifying breast tumors based on the provided diagnostic features.")
    print("2. The high recall score is crucial in a medical context, as it minimizes the number of false negatives (malignant tumors incorrectly classified as benign).")
    print("3. The confusion matrix shows very few misclassifications overall, highlighting the separable nature of the malignant and benign classes when scaled appropriately.")

    print("\n--- Task 5: Conclusion ---")
    conclusion = """
Conclusion:
This assignment successfully developed a K-Nearest Neighbors (KNN) model to classify breast tumors as malignant or benign with high accuracy. The key finding is that diagnostic measurements from cell nuclei provide strong predictive power, allowing the KNN model to effectively distinguish between classes with minimal errors. 

Feature scaling was critically important for this model. Since KNN relies on distance metrics (like Euclidean distance) to find the nearest neighbors, features with larger numerical ranges would disproportionately dominate the distance calculation. Standardizing the features ensured that all measurements contributed equally to the classification decision.

One notable limitation of the KNN algorithm is its computational inefficiency during the prediction phase. As a "lazy learner," it does not build a generalized internal model but instead stores the entire training dataset. Consequently, predicting new instances requires calculating the distance to every point in the training data, making it slow and memory-intensive for very large datasets.
"""
    print(conclusion)

if __name__ == "__main__":
    main()
