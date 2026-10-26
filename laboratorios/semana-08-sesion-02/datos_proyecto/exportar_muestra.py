"""Alternativa al SQL: descarga la muestra directo a CSV.
Requiere:  pip install snowflake-connector-python
Uso:
    python3 exportar_muestra.py [ruta_al_.env]      (por defecto busca  ./.env  o  ../.env)
Lee SNOWFLAKE_ACCOUNT, SNOWFLAKE_USER, SNOWFLAKE_PASSWORD (y opcional ROLE/WAREHOUSE) del .env
del equipo. Las credenciales NO se escriben en el codigo ni se suben al repo.
"""
import os
import re
import sys

import pandas as pd
import snowflake.connector

AQUI = os.path.dirname(os.path.abspath(__file__))


def cargar_env(ruta):
    """Lee KEY=valor del .env y los pone en os.environ (sin dependencias extra)."""
    for linea in open(ruta, encoding="utf-8-sig"):
        linea = linea.strip()
        if linea and not linea.startswith("#") and "=" in linea:
            k, v = linea.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


candidatos = [sys.argv[1]] if len(sys.argv) > 1 else [os.path.join(AQUI, ".env"), os.path.join(AQUI, "..", ".env")]
for c in candidatos:
    if os.path.exists(c):
        cargar_env(c)
        print("Usando", c)
        break
faltan = [k for k in ("SNOWFLAKE_ACCOUNT", "SNOWFLAKE_USER", "SNOWFLAKE_PASSWORD") if not os.environ.get(k)]
if faltan:
    sys.exit(f"Faltan en el .env: {', '.join(faltan)}. SNOWFLAKE_ACCOUNT es el identificador de la cuenta.")

sql = open(os.path.join(AQUI, "exportar_muestra.sql"), encoding="utf-8").read()
sql = re.sub(r"^--.*$", "", sql, flags=re.M).strip().rstrip(";")

con = snowflake.connector.connect(
    account=os.environ["SNOWFLAKE_ACCOUNT"],
    user=os.environ["SNOWFLAKE_USER"],
    password=os.environ["SNOWFLAKE_PASSWORD"],
    role=os.environ.get("SNOWFLAKE_ROLE", "PSET2_ROLE"),
    warehouse=os.environ.get("SNOWFLAKE_WAREHOUSE", "PSET2_WH"),
)
cur = con.cursor()
cur.execute(sql)
datos = pd.DataFrame(cur.fetchall(), columns=[c[0].lower() for c in cur.description])
con.close()

salida = os.path.join(AQUI, "obt_muestra.csv")
datos.to_csv(salida, index=False)
print(f"Guardado {salida}: {datos.shape[0]} filas x {datos.shape[1]} columnas")
