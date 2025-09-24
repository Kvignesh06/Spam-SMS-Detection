import pandas as pd
import google.generativeai as genai
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
import re
import time

print("🚀 Starting Spam Detection Script...")

# ==== STEP 1: Configure Gemini API ====
genai.configure(api_key="AIzaSyBdUB4PFEDHYIUkG_z2JSpKyjEDzfubl30")  # Replace with your actual key
model = genai.GenerativeModel("models/gemini-1.5-flash-latest")  # High rate limit model

# ==== STEP 2: Load and Preprocess ====
df = pd.read_csv("spam.csv", encoding='latin-1')[['v1', 'v2']]
df.columns = ['label', 'message']
df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})

train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
few_shot_train = train_df.sample(5, random_state=1)

test_messages = test_df['message'].tolist()
true_labels = test_df['label'].tolist()

# ==== STEP 3: Define batch prompting ====
def create_prompt(batch_msgs):
    prompt = "You are a helpful AI that classifies SMS messages as either 'spam' or 'ham'.\n\n"
    prompt += "Here are some examples:\n"
    for _, row in few_shot_train.iterrows():
        prompt += f"Message: \"{row['message']}\"\n"
        prompt += f"Label: {row['label']}\n\n"
    prompt += "Now classify the following messages:\n"
    for msg in batch_msgs:
        prompt += f"Message: \"{msg}\"\n"
    return prompt

# ==== STEP 4: Batch Processing with Rate Limit ====
predicted_labels = []
batch_size = 100
rate_limit_interval = 60 / 30  # 2 seconds per call

for i in range(0, len(test_messages), batch_size):
    batch = test_messages[i:i + batch_size]
    prompt = create_prompt(batch)
    
    try:
        response = model.generate_content(prompt)
        response_text = response.text
        print(f"\n🔍 Processed batch {i // batch_size + 1}")

        # Extract labels
        batch_preds = re.findall(r"Label:\s*(spam|ham)", response_text, re.IGNORECASE)
        batch_preds = [label.lower() for label in batch_preds]
        predicted_labels.extend(batch_preds)

    except Exception as e:
        print(f"❌ Error in batch {i // batch_size + 1}: {e}")
        predicted_labels.extend(['ham'] * len(batch))  # default fallback

    # Rate limit handling
    if i + batch_size < len(test_messages):
        time.sleep(rate_limit_interval)

# ==== STEP 5: Evaluate ====
if len(predicted_labels) != len(true_labels):
    print(f"\n⚠️ Mismatch in predictions ({len(predicted_labels)}) and true labels ({len(true_labels)}).")
else:
    y_true = [1 if label == 'spam' else 0 for label in true_labels]
    y_pred = [1 if label == 'spam' else 0 for label in predicted_labels]

    print("\n✅ Performance Metrics:")
    print(f"Accuracy : {accuracy_score(y_true, y_pred):.2f}")
    print(f"Precision: {precision_score(y_true, y_pred, zero_division=0):.2f}")
    print(f"Recall   : {recall_score(y_true, y_pred, zero_division=0):.2f}")
    print(f"F1 Score : {f1_score(y_true, y_pred, zero_division=0):.2f}")

    print("\n📊 Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

    print("\n📋 Classification Report:")
    print(classification_report(y_true, y_pred, target_names=["ham", "spam"]))

    print("\n📌 Sample Predictions:")
    for i in range(10):  # Show first 10 predictions
        print(f"{i+1:>3}. True: {true_labels[i]:<5} | Predicted: {predicted_labels[i]:<5} | Msg: {test_messages[i][:50]}")
