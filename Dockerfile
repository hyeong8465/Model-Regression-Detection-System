FROM python:3.13-slim

WORKDIR /app

COPY pyproject.toml ./
COPY core/ core/
COPY prompts/ prompts/
COPY golden_dataset/ golden_dataset/
COPY cli.py ./

RUN pip install --no-cache-dir -e .

ENTRYPOINT ["python", "cli.py"]
CMD ["run"]
