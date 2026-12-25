FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY analysis.py dashboard.py books.csv ./
ENV HOME=/tmp
USER 10001
CMD ["streamlit","run","dashboard.py","--server.address=0.0.0.0"]
