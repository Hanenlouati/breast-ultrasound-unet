FROM python:3.12-slim

# Hugging Face Spaces runs containers as a non-root user with id 1000.
RUN useradd -m -u 1000 user
WORKDIR /home/user/app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user src/ src/
COPY --chown=user models/ models/
COPY --chown=user reports/metrics.json reports/
COPY --chown=user examples/ examples/
COPY --chown=user app.py .

USER user
ENV HOST=0.0.0.0 PORT=7860
EXPOSE 7860
CMD ["python", "app.py"]
