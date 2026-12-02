FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 TZ=Asia/Shanghai
WORKDIR /opt/harness
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN useradd --uid 10001 --create-home harness && mkdir -p patient_data simulation_data knowledge_base && chown -R harness:harness /opt/harness
USER harness
EXPOSE 8501
CMD ["python", "-m", "streamlit", "run", "streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
