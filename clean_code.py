from tkinter import *
import numpy as np
import pandas as pd


# ============================================================
# SYMPTOMS
# ============================================================

l1 = [
    'back_pain', 'constipation', 'abdominal_pain', 'diarrhoea', 'mild_fever',
    'yellow_urine', 'yellowing_of_eyes', 'acute_liver_failure',
    'fluid_overload', 'swelling_of_stomach', 'swelled_lymph_nodes',
    'malaise', 'blurred_and_distorted_vision', 'phlegm', 'throat_irritation',
    'redness_of_eyes', 'sinus_pressure', 'runny_nose', 'congestion',
    'chest_pain', 'weakness_in_limbs', 'fast_heart_rate',
    'pain_during_bowel_movements', 'pain_in_anal_region', 'bloody_stool',
    'irritation_in_anus', 'neck_pain', 'dizziness', 'cramps', 'bruising',
    'obesity', 'swollen_legs', 'swollen_blood_vessels',
    'puffy_face_and_eyes', 'enlarged_thyroid', 'brittle_nails',
    'swollen_extremeties', 'excessive_hunger', 'extra_marital_contacts',
    'drying_and_tingling_lips', 'slurred_speech', 'knee_pain',
    'hip_joint_pain', 'muscle_weakness', 'stiff_neck', 'swelling_joints',
    'movement_stiffness', 'spinning_movements', 'loss_of_balance',
    'unsteadiness', 'weakness_of_one_body_side', 'loss_of_smell',
    'bladder_discomfort', 'foul_smell_of urine', 'continuous_feel_of_urine',
    'passage_of_gases', 'internal_itching', 'toxic_look_(typhos)',
    'depression', 'irritability', 'muscle_pain', 'altered_sensorium',
    'red_spots_over_body', 'belly_pain', 'abnormal_menstruation',
    'dischromic _patches', 'watering_from_eyes', 'increased_appetite',
    'polyuria', 'family_history', 'mucoid_sputum', 'rusty_sputum',
    'lack_of_concentration', 'visual_disturbances',
    'receiving_blood_transfusion', 'receiving_unsterile_injections',
    'coma', 'stomach_bleeding', 'distention_of_abdomen',
    'history_of_alcohol_consumption', 'fluid_overload', 'blood_in_sputum',
    'prominent_veins_on_calf', 'palpitations', 'painful_walking',
    'pus_filled_pimples', 'blackheads', 'scurring', 'skin_peeling',
    'silver_like_dusting', 'small_dents_in_nails', 'inflammatory_nails',
    'blister', 'red_sore_around_nose', 'yellow_crust_ooze'
]


# ============================================================
# DISEASE LIST
# ============================================================

disease = [
    'Fungal infection',
    'Allergy',
    'GERD',
    'Chronic cholestasis',
    'Drug Reaction',
    'Peptic ulcer diseae',
    'AIDS',
    'Diabetes',
    'Gastroenteritis',
    'Bronchial Asthma',
    'Hypertension',
    'Migraine',
    'Cervical spondylosis',
    'Paralysis (brain hemorrhage)',
    'Jaundice',
    'Malaria',
    'Chicken pox',
    'Dengue',
    'Typhoid',
    'hepatitis A',
    'Hepatitis B',
    'Hepatitis C',
    'Hepatitis D',
    'Hepatitis E',
    'Alcoholic hepatitis',
    'Tuberculosis',
    'Common Cold',
    'Pneumonia',
    'Dimorphic hemmorhoids(piles)',
    'Heartattack',
    'Varicoseveins',
    'Hypothyroidism',
    'Hyperthyroidism',
    'Hypoglycemia',
    'Osteoarthristis',
    'Arthritis',
    '(vertigo) Paroymsal Positional Vertigo',
    'Acne',
    'Urinary tract infection',
    'Psoriasis',
    'Impetigo'
]


# ============================================================
# LOAD TRAINING DATA
# ============================================================

df = pd.read_csv("Training.csv")


# Convert disease names into numbers
df.replace({
    'prognosis': {
        'Fungal infection': 0,
        'Allergy': 1,
        'GERD': 2,
        'Chronic cholestasis': 3,
        'Drug Reaction': 4,
        'Peptic ulcer diseae': 5,
        'AIDS': 6,
        'Diabetes ': 7,
        'Gastroenteritis': 8,
        'Bronchial Asthma': 9,
        'Hypertension ': 10,
        'Migraine': 11,
        'Cervical spondylosis': 12,
        'Paralysis (brain hemorrhage)': 13,
        'Jaundice': 14,
        'Malaria': 15,
        'Chicken pox': 16,
        'Dengue': 17,
        'Typhoid': 18,
        'hepatitis A': 19,
        'Hepatitis B': 20,
        'Hepatitis C': 21,
        'Hepatitis D': 22,
        'Hepatitis E': 23,
        'Alcoholic hepatitis': 24,
        'Tuberculosis': 25,
        'Common Cold': 26,
        'Pneumonia': 27,
        'Dimorphic hemmorhoids(piles)': 28,
        'Heart attack': 29,
        'Varicose veins': 30,
        'Hypothyroidism': 31,
        'Hyperthyroidism': 32,
        'Hypoglycemia': 33,
        'Osteoarthristis': 34,
        'Arthritis': 35,
        '(vertigo) Paroymsal  Positional Vertigo': 36,
        'Acne': 37,
        'Urinary tract infection': 38,
        'Psoriasis': 39,
        'Impetigo': 40
    }
}, inplace=True)


# Features and target
X = df[l1]
y = df["prognosis"]


# ============================================================
# DECISION TREE
# ============================================================

def DecisionTree():

    from sklearn import tree

    # Train model
    clf3 = tree.DecisionTreeClassifier()
    clf3.fit(X, y)

    # Get selected symptoms
    psymptoms = [
        Symptom1.get(),
        Symptom2.get(),
        Symptom3.get(),
        Symptom4.get(),
        Symptom5.get()
    ]

    # Fresh input vector
    input_vector = [0] * len(l1)

    # Convert selected symptoms to 0/1
    for k in range(len(l1)):
        if l1[k] in psymptoms:
            input_vector[k] = 1

    # Predict
    predicted = clf3.predict([input_vector])[0]

    print("Decision Tree Prediction:", predicted)
    print("Decision Tree Disease:", disease[predicted])

    # Display result in orange box
    t1.delete("1.0", END)
    t1.insert("1.0", disease[predicted])


# ============================================================
# RANDOM FOREST
# ============================================================

def randomforest():

    from sklearn.ensemble import RandomForestClassifier

    # Train model
    clf4 = RandomForestClassifier()
    clf4.fit(X, y)

    # Get selected symptoms
    psymptoms = [
        Symptom1.get(),
        Symptom2.get(),
        Symptom3.get(),
        Symptom4.get(),
        Symptom5.get()
    ]

    # Fresh input vector
    input_vector = [0] * len(l1)

    # Convert selected symptoms to 0/1
    for k in range(len(l1)):
        if l1[k] in psymptoms:
            input_vector[k] = 1

    # Predict
    predicted = clf4.predict([input_vector])[0]

    print("Random Forest Prediction:", predicted)
    print("Random Forest Disease:", disease[predicted])

    # Display result in orange box
    t2.delete("1.0", END)
    t2.insert("1.0", disease[predicted])


# ============================================================
# NAIVE BAYES
# ============================================================

def NaiveBayes():

    from sklearn.naive_bayes import GaussianNB

    # Train model
    gnb = GaussianNB()
    gnb.fit(X, y)

    # Get selected symptoms
    psymptoms = [
        Symptom1.get(),
        Symptom2.get(),
        Symptom3.get(),
        Symptom4.get(),
        Symptom5.get()
    ]

    # Fresh input vector
    input_vector = [0] * len(l1)

    # Convert selected symptoms to 0/1
    for k in range(len(l1)):
        if l1[k] in psymptoms:
            input_vector[k] = 1

    # Predict
    predicted = gnb.predict([input_vector])[0]

    print("Naive Bayes Prediction:", predicted)
    print("Naive Bayes Disease:", disease[predicted])

    # Display result in orange box
    t3.delete("1.0", END)
    t3.insert("1.0", disease[predicted])


# ============================================================
# GUI
# ============================================================

root = Tk()

root.title("Disease Predictor using Machine Learning")
root.configure(background="blue")


# ============================================================
# VARIABLES
# ============================================================

Symptom1 = StringVar()
Symptom2 = StringVar()
Symptom3 = StringVar()
Symptom4 = StringVar()
Symptom5 = StringVar()
Name = StringVar()

Symptom1.set("")
Symptom2.set("")
Symptom3.set("")
Symptom4.set("")
Symptom5.set("")


# ============================================================
# HEADING
# ============================================================

heading = Label(
    root,
    text="Disease Predictor using Machine Learning",
    fg="white",
    bg="blue",
    font=("Elephant", 30)
)

heading.grid(
    row=1,
    column=0,
    columnspan=4,
    padx=100,
    pady=10
)


subheading = Label(
    root,
    text="A Project by Yaswanth Sai Palaghat",
    fg="white",
    bg="blue",
    font=("Aharoni", 25)
)

subheading.grid(
    row=2,
    column=0,
    columnspan=4,
    padx=100,
    pady=10
)


# ============================================================
# LABELS
# ============================================================

NameLb = Label(
    root,
    text="Name of the Patient",
    fg="yellow",
    bg="black"
)

NameLb.grid(row=6, column=0, pady=15, sticky=W)


S1Lb = Label(
    root,
    text="Symptom 1",
    fg="yellow",
    bg="black"
)

S1Lb.grid(row=7, column=0, pady=10, sticky=W)


S2Lb = Label(
    root,
    text="Symptom 2",
    fg="yellow",
    bg="black"
)

S2Lb.grid(row=8, column=0, pady=10, sticky=W)


S3Lb = Label(
    root,
    text="Symptom 3",
    fg="yellow",
    bg="black"
)

S3Lb.grid(row=9, column=0, pady=10, sticky=W)


S4Lb = Label(
    root,
    text="Symptom 4",
    fg="yellow",
    bg="black"
)

S4Lb.grid(row=10, column=0, pady=10, sticky=W)


S5Lb = Label(
    root,
    text="Symptom 5",
    fg="yellow",
    bg="black"
)

S5Lb.grid(row=11, column=0, pady=10, sticky=W)


# ============================================================
# NAME INPUT
# ============================================================

NameEn = Entry(
    root,
    textvariable=Name,
    width=25
)

NameEn.grid(row=6, column=1)


# ============================================================
# SYMPTOM DROPDOWNS
# ============================================================

OPTIONS = sorted(l1)


S1En = OptionMenu(
    root,
    Symptom1,
    *OPTIONS
)

S1En.grid(row=7, column=1)


S2En = OptionMenu(
    root,
    Symptom2,
    *OPTIONS
)

S2En.grid(row=8, column=1)


S3En = OptionMenu(
    root,
    Symptom3,
    *OPTIONS
)

S3En.grid(row=9, column=1)


S4En = OptionMenu(
    root,
    Symptom4,
    *OPTIONS
)

S4En.grid(row=10, column=1)


S5En = OptionMenu(
    root,
    Symptom5,
    *OPTIONS
)

S5En.grid(row=11, column=1)


# ============================================================
# MODEL BUTTONS
# ============================================================

dst = Button(
    root,
    text="DecisionTree",
    command=DecisionTree,
    bg="green",
    fg="yellow"
)

dst.grid(row=8, column=3, padx=10)


rnf = Button(
    root,
    text="Randomforest",
    command=randomforest,
    bg="green",
    fg="yellow"
)

rnf.grid(row=9, column=3, padx=10)


nb = Button(
    root,
    text="NaiveBayes",
    command=NaiveBayes,
    bg="green",
    fg="yellow"
)

nb.grid(row=10, column=3, padx=10)


# ============================================================
# OUTPUT LABELS
# ============================================================

lrLb = Label(
    root,
    text="DecisionTree",
    fg="white",
    bg="red"
)

lrLb.grid(row=15, column=0, pady=10, sticky=W)


destreeLb = Label(
    root,
    text="RandomForest",
    fg="white",
    bg="red"
)

destreeLb.grid(row=17, column=0, pady=10, sticky=W)


ranfLb = Label(
    root,
    text="NaiveBayes",
    fg="white",
    bg="red"
)

ranfLb.grid(row=19, column=0, pady=10, sticky=W)


# ============================================================
# ORANGE OUTPUT BOXES
# ============================================================

t1 = Text(
    root,
    height=1,
    width=40,
    bg="orange",
    fg="black"
)

t1.grid(row=15, column=1, padx=10)


t2 = Text(
    root,
    height=1,
    width=40,
    bg="orange",
    fg="black"
)

t2.grid(row=17, column=1, padx=10)


t3 = Text(
    root,
    height=1,
    width=40,
    bg="orange",
    fg="black"
)

t3.grid(row=19, column=1, padx=10)


# ============================================================
# START GUI
# ============================================================

root.mainloop()
