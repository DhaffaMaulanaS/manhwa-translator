FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    EASYOCR_MODULE_PATH=/tmp/.EasyOCR \
    MPLCONFIGDIR=/tmp/mpl \
    DIR_DATA=/app/data \
    DIR_CACHE=/tmp/cache

# Library sistem: OpenCV (libgl, glib) + font untuk render teks terjemahan
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Torch versi CPU dulu (lebih kecil & cepat dari default CUDA), baru sisanya
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Folder yang harus bisa ditulis (HF Spaces jalan sebagai user non-root)
RUN mkdir -p /app/data /tmp/cache /tmp/.EasyOCR /tmp/mpl && chmod -R 777 /app/data /tmp/cache /tmp/.EasyOCR /tmp/mpl

EXPOSE 7860

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
