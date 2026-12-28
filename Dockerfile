# Môi trường CPU cho đề tài Naive Bayes. Dữ liệu không nằm trong image, chỉ gắn vào khi chạy.
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
WORKDIR /lab
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
CMD ["python"]
