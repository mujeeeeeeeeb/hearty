import joblib
import numpy as np

model = joblib.load("heart_model.pkl")

# Let's generate a batch of samples to see which class represents heart disease (risk)
# Typically, older age, higher chest pain (cp=0 typical angina is actually often lower target in some, or cp=3 asympt is different),
# higher trestbps, higher chol, low thalach, high oldpeak, high ca, high thal should increase risk.
# Let's see:
# Sample A: Very healthy (Young, female, cp=3 asymptomatic but no pain, low BP, low chol, high thalach, no exang, oldpeak=0, ca=0, thal=2 normal)
# Sample B: Very high risk (Old, male, cp=0 typical angina, high BP, high chol, low thalach, exang=1, oldpeak=3.0, ca=3, thal=3 reversible defect)

A = np.array([[30, 0, 2, 110, 180, 0, 0, 180, 0, 0.0, 2, 0, 2]])
B = np.array([[68, 1, 0, 160, 300, 1, 1, 110, 1, 3.5, 0, 3, 3]])

print("A (healthy-looking) prob of class 1:", model.predict_proba(A)[0, 1])
print("B (unhealthy-looking) prob of class 1:", model.predict_proba(B)[0, 1])

# Let's run a small test over age to see if increasing age increases class 0 or class 1
ages = [30, 40, 50, 60, 70]
for age in ages:
    sample = np.array([[age, 1, 0, 140, 240, 0, 0, 140, 1, 2.0, 1, 2, 3]])
    print(f"Age {age} -> Class 1 prob: {model.predict_proba(sample)[0, 1]:.3f}")
