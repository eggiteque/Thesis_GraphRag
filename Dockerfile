FROM python:3.10-slim

WORKDIR /poc

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        git \
        poppler-utils \
        tesseract-ocr \
        qpdf \
        libmagic1 \
    && rm -rf /var/lib/apt/lists/*

# install dependencies
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt

# copy the application code
COPY . .

CMD ["python", "main.py"]
