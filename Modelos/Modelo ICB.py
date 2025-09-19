import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import pyodbc
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV
import joblib
import shap
import matplotlib.pyplot as plt
import psycopg2

# 1. Configuración inicial y conexión a la base de datos
def get_connection():
    try:
        conn = psycopg2.connect(
            host="10.0.22.11",
            database="GRMDW",
            user="andres.castro",  # Reemplaza con tus credenciales
            password="4ndr3sc4str0.*",  # Reemplaza con tus credenciales
            port="5432"
        )
        return conn
    except Exception as e:
        print(f"Error al conectar a PostgreSQL: {e}")
        raise

# 2. Cálculo de fechas relevantes
def calculate_dates():
    # Mapeo de días en inglés a español
    dias_ingles_espanol = {
        'Monday': 'lunes',
        'Tuesday': 'martes',
        'Wednesday': 'miércoles',
        'Thursday': 'jueves',
        'Friday': 'viernes',
        'Saturday': 'sábado',
        'Sunday': 'domingo'
    }
    
    today = datetime.now()
    dia_actual_ingles = today.strftime("%A")  # Retorna día en inglés
    dia_actual = dias_ingles_espanol.get(dia_actual_ingles, dia_actual_ingles)
    
    dias_semana = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
    
    if dia_actual == "domingo":
        dias_para_domingo = 7
    else:
        try:
            dias_para_domingo = dias_semana.index("domingo") - dias_semana.index(dia_actual)
        except ValueError:
            print(f"Error: Día actual '{dia_actual}' no encontrado en la lista de días en español")
            dias_para_domingo = 0  # Valor por defecto
    
    semana_prg_domingo = today + timedelta(days=dias_para_domingo)
    semana_prg_lunes = semana_prg_domingo - timedelta(days=6)
    semana_actual = semana_prg_lunes.isocalendar()[1]
    año_actual = semana_prg_lunes.year
    ID_semana = f"{año_actual}{semana_actual}"
    
    return semana_prg_lunes, semana_prg_domingo, ID_semana

# 3. Carga de datos
def load_data(semana_prg_lunes):
    # 1. Cargar estacionalidad
    estacionalidad = pd.read_excel(
        "G:\\Unidades compartidas\\GM_OP_PLANEACIÓN_PROGRAMACIÓN\\01 PROGRAMACION\\07 KM Planificado\\KM Planificado_Consolidado.xlsx"
    )
    estacionalidad = estacionalidad.drop_duplicates(subset=['Fecha', 'Temporada'], keep='first')
    estacionalidad = estacionalidad.rename(columns={'Fecha': 'Date', 'Organizacion': 'Organization'})
    estacionalidad['Organization'] = estacionalidad['Organization'].apply(
        lambda x: "ZMOIII" if "III" in str(x) else ("ZMOV" if "V" in str(x) else x)
    )
    estacionalidad['Date'] = pd.to_datetime(estacionalidad['Date'], errors='coerce')

    # 2. Consultar DimDate
    conn = get_connection()
    dim_date_query = """
    SELECT "Date", "DateType", "Year", "WeekOfYear", "Month" 
    FROM public."DimDate" 
    WHERE "Date" BETWEEN '2022-04-11'
    AND CURRENT_DATE + (7 - EXTRACT(DOW FROM CURRENT_DATE))::int
    """
    dim_date = pd.read_sql(dim_date_query, conn)
    dim_date['Date'] = pd.to_datetime(dim_date['Date'], errors='coerce')

    # 3. Consultar FactTablaResumenConductor
    resumen_prg_query = """
    SELECT "Date", "Organization", "DriverCode", "IdentificationDocument", 
           "DriverName", "IssueName", "BusinessDistance", "ProductionTime", "StartTime1",
           "EndTime1", "Duration1", "Line1", "VehicleService1", "StartTime2", 
           "EndTime2", "Duration2", "Line2", "VehicleService2", "StartTime3",
           "EndTime3", "Duration3", "Line3", "VehicleService3"
    FROM op."FactTablaResumenConductor"
    WHERE "DriverCode" < 700000
    """
    resumen_prg = pd.read_sql(resumen_prg_query, conn)
    resumen_prg['Date'] = pd.to_datetime(resumen_prg['Date'], errors='coerce')

    # Procesamiento de ResumenPRG (horas, turnos, etc.)
    resumen_prg['StartTime1'] = pd.to_datetime(resumen_prg['StartTime1'], errors='coerce')
    resumen_prg['StartTime2'] = pd.to_datetime(resumen_prg['StartTime2'], errors='coerce')
    resumen_prg['StartTime3'] = pd.to_datetime(resumen_prg['StartTime3'], errors='coerce')
    resumen_prg['EndTime1'] = pd.to_datetime(resumen_prg['EndTime1'], errors='coerce')
    resumen_prg['EndTime2'] = pd.to_datetime(resumen_prg['EndTime2'], errors='coerce')
    resumen_prg['EndTime3'] = pd.to_datetime(resumen_prg['EndTime3'], errors='coerce')

    resumen_prg['HoraInicio'] = resumen_prg[['StartTime1', 'StartTime2', 'StartTime3']].min(axis=1)
    resumen_prg['HoraFin'] = resumen_prg[['EndTime1', 'EndTime2', 'EndTime3']].max(axis=1)
    resumen_prg['Amplitud'] = resumen_prg['HoraFin'] - resumen_prg['HoraInicio']
    resumen_prg['Amplitud'] = resumen_prg['Amplitud'].fillna(pd.Timedelta(0))

    resumen_prg['Descanso'] = resumen_prg['StartTime2'] - resumen_prg['EndTime1']
    resumen_prg['Descanso'] = resumen_prg['Descanso'].fillna(pd.Timedelta(0))

    resumen_prg['Amplitud_Hrs'] = resumen_prg['Amplitud'].dt.total_seconds() / 3600
    resumen_prg['Descanso_Hrs'] = resumen_prg['Descanso'].dt.total_seconds() / 3600
    resumen_prg['Produccion_Hrs'] = resumen_prg['ProductionTime'] / 3600
    resumen_prg['Produccion_Hrs'] = resumen_prg['Produccion_Hrs'].fillna(0)

    # Clasificaciones y banderas
    resumen_prg['Amplitud_Clas'] = np.select([
        (resumen_prg['Amplitud_Hrs'] == 0),
        (resumen_prg['Amplitud_Hrs'] <= 7),
        (resumen_prg['Amplitud_Hrs'] > 7) & (resumen_prg['Amplitud_Hrs'] <= 9),
        (resumen_prg['Amplitud_Hrs'] > 9)
    ], [0, 2, 3, 1], default=0)

    resumen_prg['Descanso_Clas'] = np.select([
        (resumen_prg['Amplitud_Hrs'] == 0),
        (resumen_prg['Descanso_Hrs'] <= 1),
        (resumen_prg['Descanso_Hrs'] > 1) & (resumen_prg['Descanso_Hrs'] <= 1.5),
        (resumen_prg['Descanso_Hrs'] > 1.5)
    ], [0, 2, 3, 1], default=0)

    resumen_prg['Produccion_Clas'] = np.select([
        (resumen_prg['Produccion_Hrs'] == 0),
        (resumen_prg['Produccion_Hrs'] <= 7),
        (resumen_prg['Produccion_Hrs'] > 7) & (resumen_prg['Produccion_Hrs'] <= 9),
        (resumen_prg['Produccion_Hrs'] > 9)
    ], [0, 2, 3, 1], default=0)

    resumen_prg['PT'] = np.where(
        resumen_prg['StartTime1'].isna(),
        0,
        np.where(resumen_prg['StartTime2'].notna(), 2, 1)
    )

    resumen_prg['ID'] = resumen_prg['Date'].astype(str) + resumen_prg['DriverCode'].astype(str)

    resumen_prg['Turno'] = np.where(
        resumen_prg['HoraInicio'].dt.strftime('%H:%M:%S') >= '13:00:00',
        'Turno Tarde',
        np.where(
            resumen_prg['HoraFin'].dt.strftime('%H:%M:%S') <= '15:00:00',
            'Turno Mañana',
            'Turno Intermedio'
        )
    )
    resumen_prg['Turno'] = resumen_prg['Turno'].fillna('No Aplica')

    # 4. Consultar FactTablaControl
    tabla_control_query = 'SELECT * FROM op."FactTablaControl"'
    tabla_control = pd.read_sql(tabla_control_query, conn)
    tabla_control['Date'] = pd.to_datetime(tabla_control['Date'], errors='coerce')
    tabla_control['ProductionDistance'] = tabla_control['ProductionDistance'].fillna(0)

    # Categorización de TablaControl
    conditions = [
        tabla_control['TaskType'].str.contains('OPRIMIR|SERVICIO|RELEVO|K3|L3|G3|H3|^KB3|^KA3|B3|^ACERCAMIENTO|STANDBY|PARADA', case=False, regex=True, na=False),
        tabla_control['TaskType'].str.contains('VACÍO', case=False, regex=True, na=False),
        tabla_control['TaskType'].str.contains('CARRO|TECNOM|MANTENIMIENTO|MTTO|ACT05', case=False, regex=True, na=False),
        tabla_control['TaskType'].str.contains('ALISTAMIENTO|DISPONIBLE|N TM|DESPROG|ELECTROM|LOG01', case=False, regex=True, na=False),
        tabla_control['CrewService'].str.contains('DISPONIBLE', case=False, regex=True, na=False),
        tabla_control['TaskType'].str.contains('APOYO|SENIOR|BIENVENIDA|RUTA|LOG02', case=False, regex=True, na=False),
        tabla_control['TaskType'].str.contains('PLAN DE ACTUALI', case=False, regex=True, na=False),
        tabla_control['CrewService'].str.contains('ACTUALIZ', case=False, regex=True, na=False),
        tabla_control['TaskType'].str.contains('GREEN|PUNTOS|ASCENSO|MODULO|ACT02', case=False, regex=True, na=False),
        tabla_control['CrewService'].str.contains('HUMANA|PUNT|ASCENSO|INSTRUMENTO|SELECC|ENTREVI', case=False, regex=True, na=False),
        tabla_control['TaskType'].str.contains('CELEBRACI|BIENESTAR|VIVIENDA|RIESGO|GRADUACI', case=False, regex=True, na=False),
        tabla_control['CrewService'].str.contains('CELEBRACI|BIENESTAR|VIVIENDA|RIESGO|GRADUACI|CEREMO', case=False, regex=True, na=False),
        tabla_control['TaskType'].str.contains('RECAP|SEG|ASSES|EXCELENCIA|TMSA|VELOCIDAD|ACTIVIDAD|ACT04', case=False, regex=True, na=False),
        tabla_control['CrewService'].str.contains('CHARLA OPERA|RECAP|SEG|ASSES|TMSA|VELOCIDAD|ACCIDEN|INFRACC|OPERAD', case=False, regex=True, na=False),
        tabla_control['TaskType'].str.contains('LABORALES|VOTAC|JORNADA', case=False, regex=True, na=False),
        tabla_control['CrewService'].str.contains('VOTAC|LABORALES|VOTAC|JORNADA', case=False, regex=True, na=False),
        tabla_control['TaskType'].str.contains('COCOLA|BRIGADISTAS|COPASS|BOTIQ|PERIODI|ACT07', case=False, regex=True, na=False),
        tabla_control['CrewService'].str.contains('COCOLA|BRIGADISTAS|COPASS|BOTIQ|PERIODI|SIMULACRO', case=False, regex=True, na=False),
        tabla_control['TaskType'].str.contains('RESTRINGIDO', case=False, regex=True, na=False),
        tabla_control['CrewService'].str.contains('CAPACITACION|VACACIONES', case=False, regex=True, na=False),
        tabla_control['CrewService'].str.contains('SANCION|LICENCIA', case=False, regex=True, na=False),
        tabla_control['TaskType'].isna()
    ]

    choices = [
        'Conduccion', 'Vacio', 'ACT05', 'LOG01', 'LOG01', 'LOG02', 'ACT01', 'ACT01',
        'ACT02', 'ACT02', 'ACT03', 'ACT03', 'ACT04', 'ACT04', 'ACT06', 'ACT06',
        'ACT07', 'ACT07', 'INC01', 'INC01', 'INC02', tabla_control['CrewService']
    ]

    tabla_control['Categoria'] = np.select(conditions, choices, default=tabla_control['TaskType'])

    # Procesamiento de TablaControl
    tc = tabla_control[tabla_control['Categoria'] != 'DESCANSO'].groupby(
        ['Organization', 'Date', 'Categoria']
    ).agg({
        'TaskDuration': 'sum',
        'Distance': 'sum',
        'VehicleService': lambda x: x.nunique()
    }).reset_index()

    tc = tc.rename(columns={
        'TaskDuration': 'Horas',
        'Distance': 'Kms',
        'VehicleService': 'Buses'
    })

    # Pivotar
    tc_pivoted = tc.pivot_table(
        index=['Organization', 'Date'],
        columns='Categoria',
        values=['Horas', 'Kms', 'Buses'],
        aggfunc='sum'
    ).reset_index()

    tc_pivoted.columns = [f"{col[0]}_{col[1]}" if col[1] else col[0] for col in tc_pivoted.columns]

    # Eliminar columnas no necesarias
    columns_to_drop = [
        'Buses_INC01', 'Buses_LOG01', 'Buses_LOG02', 'Buses_Vacio', 'Buses_ACT06',
        'Buses_ACT02', 'Buses_INC02', 'Buses_ACT07', 'Buses_ACT04', 'Buses_ACT01',
        'Buses_ACT03', 'Buses_ACT05', 'Kms_ACT06', 'Kms_ACT02', 'Kms_INC02',
        'Kms_ACT07', 'Kms_ACT04', 'Kms_ACT01', 'Kms_ACT03', 'Kms_INC01',
        'Kms_LOG01', 'Kms_LOG02', 'Kms_ACT05', 'Horas_INC02'
    ]
    tc_pivoted = tc_pivoted.drop(columns=[c for c in columns_to_drop if c in tc_pivoted.columns])

    tc_pivoted = tc_pivoted.rename(columns={
        'Buses_Conduccion': 'Buses',
        'Kms_Conduccion': 'Kms_Comerciales',
        'Horas_Conduccion': 'Horas_Comerciales'
    })

    # 5. Procesamiento de Planta
    planta = resumen_prg.groupby(['Organization', 'Date']).agg({
        'IdentificationDocument': 'nunique'
    }).reset_index().rename(columns={'IdentificationDocument': 'Planta'})
    planta['Date'] = pd.to_datetime(planta['Date'], errors='coerce')

    # 6. Procesamiento de RP
    rp = resumen_prg[resumen_prg['IssueName'].str.contains('^FS|^FC|^FE', regex=True, na=False)]
    rp = rp.groupby(['Organization', 'Date']).agg({
        'Produccion_Hrs': 'mean',
        'Descanso_Hrs': 'mean',
        'Amplitud_Hrs': 'mean'
    }).reset_index().rename(columns={
        'Produccion_Hrs': 'Avg_Produccion',
        'Descanso_Hrs': 'Avg_Descanso',
        'Amplitud_Hrs': 'Avg_Amplitud'
    })
    rp['Date'] = pd.to_datetime(rp['Date'], errors='coerce')

    # 7. Unión final
    datos = tc_pivoted.merge(rp, on=['Organization', 'Date'], how='left')
    
    datos = datos.merge(
    estacionalidad[['Organization', 'Date', 'Temporada', 'TipoDia']],
    on=['Organization', 'Date'], how='left'
    )
    
    datos = datos.merge(planta, on=['Organization', 'Date'], how='left')
    
    # Verificar que 'Planta' y 'Buses' estén presentes
    if 'Planta' not in datos.columns or 'Buses' not in datos.columns:
        raise ValueError("Las columnas 'Planta' o 'Buses' no están presentes en el DataFrame datos.")

    # Calcular la columna 'ICB'
    datos['ICB'] = datos['Planta'] / datos['Buses']

    conn.close()
    return datos

# 4. Dividir los datos en entrenamiento, prueba y holdout
def split_data(data, holdout_size=0.1, test_size=0.2, random_state=42):
    # Verificar que la columna 'ICB' esté presente en el DataFrame
    if 'ICB' not in data.columns:
        raise ValueError("La columna 'ICB' no está presente en el DataFrame.")
    
    # Eliminar filas con valores faltantes en la variable objetivo
    data = data.dropna(subset=['ICB'])
    
    # Definir variables predictoras y objetivo, usando solo las columnas seleccionadas
    selected_features = ['Kms_Comerciales', 'Horas_Comerciales', 'Planta', 'Buses', 'Horas_Vacio', 'Temporada', 'TipoDia']
    features = data[selected_features]
    target = data['ICB']
    
    # Dividir datos en entrenamiento, prueba y holdout
    X_remaining, X_holdout, y_remaining, y_holdout = train_test_split(
        features, target, test_size=holdout_size, random_state=random_state
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X_remaining, y_remaining, test_size=test_size / (1 - holdout_size), random_state=random_state
    )
    
    return X_train, X_test, X_holdout, y_train, y_test, y_holdout


# 5. Crear el modelo
def create_model(datos):
    # Verificar que la columna 'ICB' esté presente
    if 'ICB' not in datos.columns:
        raise ValueError("La columna 'ICB' no está presente en el DataFrame.")
    
    # Definir columnas seleccionadas
    selected_features = ['Kms_Comerciales', 'Horas_Comerciales', 'Planta', 'Buses', 'Horas_Vacio']
    categorical_cols = ['Temporada', 'TipoDia']
    numerical_cols = [col for col in selected_features if col in datos.columns]

    # Preprocesamiento
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', Pipeline([
                ('imputer', SimpleImputer(strategy='mean')),
                ('passthrough', 'passthrough')
            ]), numerical_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
        ])
    
    # Crear pipeline con RandomForest ajustado
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', RandomForestRegressor(n_estimators=100, max_depth=10, min_samples_split=5, random_state=42))
    ])
    
    return pipeline

# 6. Entrenar y evaluar el modelo
def train_and_evaluate_model(X_train, X_test, X_holdout, y_train, y_test, y_holdout, pipeline):
    # Definir la cuadrícula de hiperparámetros
    param_grid = {
        'model__n_estimators': [50, 100, 200],
        'model__max_depth': [5, 10, 15],
        'model__min_samples_split': [2, 5, 10]
    }
    
    # Realizar búsqueda en cuadrícula con validación cruzada
    grid_search = GridSearchCV(pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1)  
    grid_search.fit(X_train, y_train)
    
    # Mostrar los mejores parámetros encontrados
    print("Mejores parámetros encontrados:")
    print(grid_search.best_params_)
    print(f"Mejor R² en validación cruzada: {grid_search.best_score_:.4f}")
    
    # Usar el mejor modelo para evaluaciones
    best_pipeline = grid_search.best_estimator_
    
    # Evaluar el modelo en el conjunto de entrenamiento
    y_pred_train = best_pipeline.predict(X_train)
    mse_train = mean_squared_error(y_train, y_pred_train)
    mae_train = mean_absolute_error(y_train, y_pred_train)
    r2_train = r2_score(y_train, y_pred_train)
    
    print("Resultados en el conjunto de entrenamiento:")
    print(f"MSE: {mse_train:.4f}")
    print(f"MAE: {mae_train:.4f}")
    print(f"R²: {r2_train:.4f}")
    
    # Evaluar el modelo en el conjunto de prueba
    y_pred_test = best_pipeline.predict(X_test)
    mse_test = mean_squared_error(y_test, y_pred_test)
    mae_test = mean_absolute_error(y_test, y_pred_test)
    r2_test = r2_score(y_test, y_pred_test)
    
    print("Resultados en el conjunto de prueba:")
    print(f"MSE: {mse_test:.4f}")
    print(f"MAE: {mae_test:.4f}")
    print(f"R²: {r2_test:.4f}")
    
    # Evaluar el modelo en el conjunto de holdout
    y_pred_holdout = best_pipeline.predict(X_holdout)
    mse_holdout = mean_squared_error(y_holdout, y_pred_holdout)
    mae_holdout = mean_absolute_error(y_holdout, y_pred_holdout)
    r2_holdout = r2_score(y_holdout, y_pred_holdout)
    
    print("Resultados en el conjunto de holdout:")
    print(f"MSE: {mse_holdout:.4f}")
    print(f"MAE: {mae_holdout:.4f}")
    print(f"R²: {r2_holdout:.4f}")
    
    # Calcular importancia de variables con SHAP (usando el mejor modelo)
    X_train_transformed = best_pipeline.named_steps['preprocessor'].transform(X_train)
    feature_names = best_pipeline.named_steps['preprocessor'].get_feature_names_out()
    X_train_transformed_df = pd.DataFrame(X_train_transformed, columns=feature_names)
    
    explainer = shap.Explainer(best_pipeline.named_steps['model'], X_train_transformed)
    shap_values = explainer(X_train_transformed)
    
    # Visualizar importancia de variables con SHAP
    shap.summary_plot(shap_values, X_train_transformed_df, feature_names=feature_names)
    
    # Calcular importancia de variables con Gain
    model = best_pipeline.named_steps['model']
    feature_importances = model.feature_importances_
    
    # Visualizar importancia de variables con Gain
    feature_importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': feature_importances})
    feature_importance_df = feature_importance_df.sort_values(by='Importance', ascending=False)
    
    plt.figure(figsize=(12, 8))
    plt.barh(feature_importance_df['Feature'], feature_importance_df['Importance'], color='skyblue')
    plt.xlabel('Importance')
    plt.title('Feature Importance using Gain')
    plt.gca().invert_yaxis()
    plt.show()
    
    # Guardar el mejor modelo
    joblib.dump(best_pipeline, 'icb_predictor_model.pkl')

# 7. Función principal
def main():
    # Calcular fechas relevantes
    semana_prg_lunes, semana_prg_domingo, ID_semana = calculate_dates()
    
    # Cargar y procesar datos
    print("Cargando y procesando datos...")
    datos = load_data(semana_prg_lunes)
    
    # Verificar que la columna 'ICB' esté presente
    if 'ICB' not in datos.columns:
        raise ValueError("La columna 'ICB' no está presente en el DataFrame.")
    
    # Dividir los datos
    print("Dividiendo los datos en entrenamiento, prueba y holdout...")
    X_train, X_test, X_holdout, y_train, y_test, y_holdout = split_data(datos)
    
    # Crear el modelo
    print("Creando el modelo...")
    pipeline = create_model(datos)
    
    # Entrenar y evaluar el modelo
    print("Entrenando y evaluando el modelo...")
    train_and_evaluate_model(X_train, X_test, X_holdout, y_train, y_test, y_holdout, pipeline)
    
    print("Proceso completado con éxito.")

if __name__ == "__main__":
    main()