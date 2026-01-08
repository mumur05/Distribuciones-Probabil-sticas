import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# configuracion de estilo visual
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

class AnalizadorDistribuciones:
    
    # ==========================================
    # PARTE 1: INICIALIZACIÓN Y CARGA DE DATOS
    # ==========================================
    def __init__(self):
        self.datos = None
        self.nombre_variable = None
        
    def cargar_datos(self, ruta_archivo, nombre_columna):
        """Lee el archivo, busca la columna y limpia errores."""
        try:
            # lectura del archivo
            dataframe = pd.read_csv(ruta_archivo)
            
            # verificacion de existencia
            if nombre_columna not in dataframe.columns:
                print(f"Error: La columna '{nombre_columna}' no existe.")
                return False
            
            # limpieza: convertir a numeros y eliminar vacios
            datos_sucios = pd.to_numeric(dataframe[nombre_columna], errors='coerce')
            self.datos = datos_sucios.dropna()
            self.nombre_variable = nombre_columna
            
            # reporte de carga
            print(f"--- Carga Exitosa ---")
            print(f"   Total filas leídas: {len(dataframe)}")
            print(f"   Datos útiles: {len(self.datos)}")
            return True
            
        except FileNotFoundError:
            print(f"Error: No encontré el archivo '{ruta_archivo}'.")
            return False
        except Exception as error:
            print(f"Error inesperado: {error}")
            return False

    # ==========================================
    # PARTE 2: CÁLCULOS ESTADÍSTICOS BÁSICOS
    # ==========================================
    def reporte_estadistico(self):
        """Calcula la media, varianza, máximos y mínimos."""
        if self.datos is None: return

        print(f"\nREPORTE ESTADÍSTICO: '{self.nombre_variable}'")
        print("-" * 40)
        print(f"Conteo (N):      {len(self.datos)}")
        print(f"Media:           {self.datos.mean():.4f}")
        print(f"Mediana:         {self.datos.median():.4f}")
        print(f"Desv. Estándar:  {self.datos.std():.4f}")
        print(f"Varianza:        {self.datos.var():.4f}")
        print(f"Mínimo:          {self.datos.min():.4f}")
        print(f"Máximo:          {self.datos.max():.4f}")
        print("-" * 40)

    # ==========================================
    # PARTE 3: CÁLCULOS MATEMÁTICOS (AJUSTE)
    # ==========================================
    def ajustar_distribuciones(self, tipo='continua'):
        """Calcula los parámetros (lambda, p, mu, sigma) para cada distribución."""
        if self.datos is None: return None
        
        tabla_resultados = []
        print(f"\nCalculando modelos matemáticos tipo: {tipo.upper()}...")

        # --- caso a: variable continua ---
        if tipo == 'continua':
            modelos = [
                ('Normal', stats.norm),
                ('Exponencial', stats.expon),
                ('Gamma', stats.gamma),
                ('Uniforme', stats.uniform)
            ]
            
            for nombre_modelo, funcion_distribucion in modelos:
                # 1. estimacion por maxima verosimilitud (mle)
                parametros_calculados = funcion_distribucion.fit(self.datos)
                
                # 2. prueba de bondad de ajuste (kolmogorov-smirnov)
                estadistico_D, valor_p = stats.kstest(self.datos, funcion_distribucion.name, args=parametros_calculados)
                
                tabla_resultados.append({
                    'Distribución': nombre_modelo,
                    'Parámetros': [round(p, 4) for p in parametros_calculados],
                    'Valor P (Bondad)': round(valor_p, 4),
                    'Error': round(estadistico_D, 4)
                })

        # --- caso b: variable discreta ---
        elif tipo == 'discreta':
            # metodo de momentos
            media_muestral = self.datos.mean()
            varianza_muestral = self.datos.var()
            
            # 1. poisson (lambda = media)
            tabla_resultados.append({
                'Distribución': 'Poisson',
                'Parámetros': {'mu (lambda)': round(media_muestral, 4)}
            })
            
            # 2. binomial (p = 1 - var/media)
            if media_muestral > varianza_muestral:
                probabilidad_p = 1 - (varianza_muestral / media_muestral)
                intentos_n = media_muestral / probabilidad_p
                
                tabla_resultados.append({
                    'Distribución': 'Binomial',
                    'Parámetros': {'n': int(round(intentos_n)), 'p': round(probabilidad_p, 4)}
                })
            else:
                tabla_resultados.append({
                    'Distribución': 'Binomial',
                    'Parámetros': 'No calculable (Varianza > Media)'
                })
                
            # 3. geometrica (p = 1 / media)
            probabilidad_geom = 1 / media_muestral
            tabla_resultados.append({
                'Distribución': 'Geométrica', 
                'Parámetros': {'p': round(probabilidad_geom, 4)}
            })

        # generar dataframe y ordenar
        df_resultados = pd.DataFrame(tabla_resultados)
        
        if 'Valor P (Bondad)' in df_resultados.columns:
            df_resultados = df_resultados.sort_values(by='Valor P (Bondad)', ascending=False)
            
        print(df_resultados)
        return df_resultados

    # ==========================================
    # PARTE 4: VISUALIZACIÓN COMPLETA
    # ==========================================
    def graficar_ajuste(self, df_resultados, tipo='continua'):
        """Genera Histograma (Densidad) y Gráfica Acumulada (CDF)."""
        if self.datos is None: return

        # configurar subplots (izquierda: histograma, derecha: cdf)
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # 1. histograma
        ax1 = axes[0]
        sns.histplot(self.datos, stat='density', kde=False, ax=ax1,
                     color='skyblue', label='Datos Reales', element="step")
        
        # 2. acumulada (cdf empirica)
        ax2 = axes[1]
        sns.ecdfplot(data=self.datos, ax=ax2, label='Empírica (Real)', 
                     linewidth=3, color='black')

        # preparar eje x
        if tipo == 'continua':
            eje_x = np.linspace(self.datos.min(), self.datos.max(), 1000)
        else:
            eje_x = np.arange(self.datos.min(), self.datos.max() + 1)
        
        colores = ['red', 'green', 'orange', 'purple']

        # dibujar curvas teoricas
        for i, fila in df_resultados.iterrows():
            nombre = fila['Distribución']
            params = fila['Parámetros']
            
            if isinstance(params, str): continue 
            
            # seleccionar funcion
            if nombre == 'Normal': funcion = stats.norm
            elif nombre == 'Exponencial': funcion = stats.expon
            elif nombre == 'Gamma': funcion = stats.gamma
            elif nombre == 'Uniforme': funcion = stats.uniform
            elif nombre == 'Poisson': funcion = stats.poisson
            elif nombre == 'Binomial': funcion = stats.binom
            elif nombre == 'Geométrica': funcion = stats.geom
            
            # calcular y graficar
            if tipo == 'continua':
                y_pdf = funcion.pdf(eje_x, *params)
                y_cdf = funcion.cdf(eje_x, *params)
                
                ax1.plot(eje_x, y_pdf, lw=2.5, label=nombre, color=colores[i % 4])
                ax2.plot(eje_x, y_cdf, '--', lw=2, label=nombre, color=colores[i % 4])
                
            else:
                if nombre == 'Binomial':
                    n = params['n']
                    p = params['p']
                    y_pmf = funcion.pmf(eje_x, n, p)
                    y_cdf = funcion.cdf(eje_x, n, p)
                else:
                    arg = list(params.values())[0]
                    y_pmf = funcion.pmf(eje_x, arg)
                    y_cdf = funcion.cdf(eje_x, arg)

                ax1.plot(eje_x, y_pmf, 'o--', lw=2, label=nombre, color=colores[i % 4])
                ax2.step(eje_x, y_cdf, where='post', linestyle='--', lw=2, label=nombre, color=colores[i % 4])

        # etiquetas
        ax1.set_title(f'Histograma: {self.nombre_variable}')
        ax1.legend()
        ax2.set_title('Prueba de Fuego: CDF (Acumulada)')
        ax2.legend()
        
        plt.tight_layout()
        plt.show()

# ==========================================
# PARTE 5: EJECUCIÓN PRINCIPAL
# ==========================================
if __name__ == "__main__":
    app = AnalizadorDistribuciones()
    archivo = 'auto-mpg.csv' 
    
    # continua
    print("\n" + "="*50)
    print(" >>> ANÁLISIS 1: VARIABLE CONTINUA (Aceleración)")
    print("="*50)
    if app.cargar_datos(archivo, 'acceleration'):
        app.reporte_estadistico()
        res = app.ajustar_distribuciones(tipo='continua')
        app.graficar_ajuste(res, tipo='continua')

    # discreta
    print("\n" + "="*50)
    print(" >>> ANÁLISIS 2: VARIABLE DISCRETA (Cilindros)")
    print("="*50)
    if app.cargar_datos(archivo, 'cylinders'):
        app.reporte_estadistico()
        res = app.ajustar_distribuciones(tipo='discreta')
        app.graficar_ajuste(res, tipo='discreta')