FROM node:22-alpine AS frontend
WORKDIR /frontend
COPY package.json package-lock.json* ./
RUN npm ci
COPY static ./static
COPY eslint.config.js tsconfig.json vite.config.js ./
RUN npm run lint && npm run typecheck && npm run build

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
COPY --from=frontend /frontend/dist/static/index.html /app/static/index.html
COPY --from=frontend /frontend/dist/assets /app/static/assets
CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]
