# API image. The model isn't copied in: mount models/merged when running.
#   docker build -t hinglish-intent .
#   docker run --gpus all -p 8000:8000 -v ${PWD}/models/merged:/app/models/merged hinglish-intent
FROM pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime

WORKDIR /app
RUN pip install --no-cache-dir transformers==5.16.1 accelerate==1.15.0 fastapi==0.168.3 \
    uvicorn==0.58.0 pydantic==2.14.4 pandas==3.1.2

COPY api/ api/
COPY scripts/support_data.py scripts/check_test_set.py scripts/

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
