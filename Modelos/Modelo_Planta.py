import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping

# Fijar semilla para reproducibilidad
np.random.seed(123)
tf.random.set_seed(45)

# Cargar datos
datos = pd.read_csv("g:\\Unidades compartidas\\GM_OP_PLANEACIÓN_PROGRAMACIÓN\\04 AUTOMATIZACION\\10 Modelo\\Datos.csv", sep=";", decimal=",")
datos = datos.rename(columns={"Activos": "Planta"})

# Seleccionar variables
features = ["Amplitud", "Produccion", "Descanso", "Kms_Habil", "Ptg_Extras", 
            "Hrs_IPH", "Hrs_Log", "Hrs_Nov", "Ptg_CdT"]
X = datos[features]
y = datos["Planta"]

# Convertir las columnas a numéricas
X = X.apply(pd.to_numeric, errors='coerce')
y = pd.to_numeric(y, errors='coerce')

# Verificar datos
print(X.isnull().sum())
print(y.describe())

# Escalar datos
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Dividir en train y test
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=123)

# Crear el modelo de red neuronal
model = Sequential()
model.add(tf.keras.Input(shape=(X_train.shape[1],)))
model.add(Dense(7, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(0.01)))  # Más neuronas, menos regularización
model.add(Dense(1, activation="linear"))

# Compilar el modelo con tasa de aprendizaje ajustada
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005), loss="mse")

# Configurar early stopping
early_stopping = EarlyStopping(monitor='loss', patience=50, restore_best_weights=True)

# Entrenar el modelo
model.fit(X_train, y_train, epochs=4000, verbose=0, callbacks=[early_stopping])

# Predecir y evaluar
y_pred = model.predict(X_test).flatten()
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred) * 100

# Mostrar resultados
print(f"RMSE: {rmse:.2f}")
print(f"R²: {r2:.2f}%")