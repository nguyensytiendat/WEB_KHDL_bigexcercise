FROM python:3.14-slim

ENV PYTHONUNBUFFERED=1 \
    PORT=8080

WORKDIR /workspace

COPY webapp/requirements.txt /workspace/webapp/requirements.txt
RUN python -m pip install --no-cache-dir -r /workspace/webapp/requirements.txt

COPY webapp/app.py /workspace/webapp/app.py
COPY webapp/assets /workspace/webapp/assets
COPY zheng_hinh5c.csv /workspace/zheng_hinh5c.csv

EXPOSE 8080

CMD ["sh", "-c", "exec streamlit run webapp/app.py --server.address=0.0.0.0 --server.port=${PORT:-8080}"]