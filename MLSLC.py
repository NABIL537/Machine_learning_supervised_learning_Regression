import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from ydata_profiling import ProfileReport
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Importer les données
df = pd.read_csv("African_crises_dataset (1).csv")

print("\n--- Aperçu du dataset ---")
print(df.head())

print("\n--- Infos générales ---")
print(df.info())

print("\n--- Statistiques descriptives ---")
print(df.describe())

# Profiling du dataset

profile = ProfileReport(df, title="Profiling Report - African Crises", explorative=True)
profile.to_file("Profiling_AfricanCrises.html")


# Nettoyage des données


##### Valeurs manquantes
print("\n--- Valeurs manquantes ---")
print(df.isnull().sum())

##### Suppression des doublons
df = df.drop_duplicates()

##### Gestion des outliers (exemple : winsorisation simple sur inflation)
Q1 = df["inflation_annual_cpi"].quantile(0.25)
Q3 = df["inflation_annual_cpi"].quantile(0.75)
IQR = Q3 - Q1
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR
df["inflation_annual_cpi"] = df["inflation_annual_cpi"].clip(lower, upper)


# Encodage des variables

##### Cible
target = "banking_crisis"
X = df.drop(columns=[target])
y = df[target]

##### Encoder la cible (crisis/no_crisis → 1/0)
le = LabelEncoder()
y = le.fit_transform(y)

##### Encoder les variables catégorielles (country_code, country)
X = pd.get_dummies(X, drop_first=True)


#  Normalisation des features

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# Split train/test

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)


#  Modèle de classification

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)


#  Évaluation du modèle

y_pred = model.predict(X_test)

print("\n--- Évaluation du modèle ---")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification report:\n", classification_report(y_test, y_pred))

##### Matrice de confusion
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Matrice de confusion")
plt.xlabel("Prédictions")
plt.ylabel("Réel")
plt.show()

plt.savefig("confusion_matrix.png")


