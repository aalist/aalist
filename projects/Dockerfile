FROM python:3.11-slim
WORKDIR /app
COPY projects/requirements.txt projects/requirements.txt
RUN pip install --no-cache-dir -r projects/requirements.txt
COPY projects/ projects/
RUN python -m projects.mlops.app
EXPOSE 8001
CMD ["uvicorn","projects.mlops.monitor:app","--host","0.0.0.0","--port","8001"]
