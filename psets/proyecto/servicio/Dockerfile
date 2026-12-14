# La imagen del servicio de GrantMatch. Se construye desde psets/proyecto/,
# porque necesita modelado/ y monitoreo/ ademas de servicio/. Antes, exporta el
# modelo que tiene el alias "produccion" y deja su version junto a el:
#
#     python servicio/exportar_modelo.py
#     docker build -f servicio/Dockerfile -t grantmatch-servicio .
#     docker run -p 8000:8000 grantmatch-servicio
FROM python:3.11-slim
WORKDIR /app
COPY servicio/requirements.txt servicio/requirements.txt
RUN pip install --no-cache-dir -r servicio/requirements.txt
COPY modelado/pipeline_proyecto.py modelado/pipeline_proyecto.py
COPY monitoreo/deriva.py monitoreo/referencia_deriva.json monitoreo/
COPY servicio/api.py servicio/api.py
COPY servicio/modelo.joblib servicio/modelo_version.txt servicio/modelo_info.json servicio/
EXPOSE 8000
CMD ["uvicorn", "servicio.api:app", "--host", "0.0.0.0", "--port", "8000"]
