FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt requirements-service.txt ./
RUN python -m pip install --no-cache-dir -r requirements-service.txt
COPY registry.py a2a_lab.py a2a_peer.py harness.py mcp_stdio.py models.py team.py file_ops.py ./
COPY service_lab.py worker.py observability_lab.py ./
USER 10001:10001
CMD ["python", "-m", "uvicorn", "service_lab:create_app", "--factory", "--host", "0.0.0.0", "--port", "8780", "--no-proxy-headers"]
