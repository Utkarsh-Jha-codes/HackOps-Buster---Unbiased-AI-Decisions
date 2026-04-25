import pandas as pd
from fairlearn.metrics import MetricFrame, selection_rate, demographic_parity_difference, demographic_parity_ratio
from tabulate import tabulate
import matplotlib.pyplot as plt

# 1. Load your dataset
columns = [
    "Age", "Workclass", "fnlwgt", "Education", "Education-num", "Marital-Status",
    "Occupation", "Relationship", "Race", "Gender", "Capital-gain", "Capital-loss",
    "hours-per-week", "Native-Country", "Income"
]

df = pd.read_csv("data/adult.csv", names=columns, skipinitialspace=True)

# 2. Define labels and sensitive features
sensitive_feature = df['Gender']
y_true = (df['Income'] == '>50K').astype(int) 

# 3. USE ACTUAL DATA AS PREDICTIONS
# We are 'predicting' exactly what happened in history to see the bias.
y_pred = y_true 

# 4. Run the Bias Scanner
metrics = {'selection_rate': selection_rate}
mf = MetricFrame(metrics=metrics,
                 y_true=y_true,
                 y_pred=y_pred,
                 sensitive_features=sensitive_feature)

# 5. Calculate the "Warning Flag" (Disparate Impact)
# This compares the selection rate of the most disadvantaged group to the most advantaged.
ratio = demographic_parity_ratio(y_true, y_pred, sensitive_features=sensitive_feature)

print("\n--- BIAS REPORT ---")
print(tabulate(mf.by_group, headers=['Gender', 'Selection Rate'], tablefmt='grid'))
# Create a quick bar chart


# 1. Create the figure with a specific size (Width, Height)
plt.figure(figsize=(8, 6))

# 2. Define colors explicitly for each bar
colors = ['#FF9999', '#66B2FF']  # Pink for first, Blue for second

# 3. Plot with specific bar settings
# We use 'color=colors' and ensure the list matches the number of groups
ax = mf.by_group['selection_rate'].plot(kind='bar', color=colors, edgecolor='black')

# 4. Fix the labels
plt.title('Bias Detection: Selection Rate by Gender', fontsize=14, pad=20)
plt.ylabel('Selection Rate (0 to 1)', fontsize=12)
plt.xlabel('Gender', fontsize=12)
plt.xticks(rotation=0)  # Keeps text horizontal and readable

# 5. This prevents text from being cut off
plt.tight_layout()

# 6. Save and Show
plt.savefig('reports/bias_report.png')
print("\nSuccess: Visual report saved as 'bias_report.png' in the 'reports' folder.")
plt.show()


print("\n--- FAIRNESS SCORE ---")
print(f"Demographic Parity Ratio: {ratio:.2f}")

if ratio < 0.80:
    print("WARNING: HIGH BIAS DETECTED. The 80% rule for fairness has been violated.")
else:
    print("FAIRNESS CHECK: Within acceptable historical range.")




# Works done till now: bias report in numbers, bias graph report, fairness score, final result

#Targets to fix yet: fixing the biasness, being able to take any input data