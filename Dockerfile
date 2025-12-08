# Set BASE_IMAGE to a PyTorch CUDA image to train on a GPU.
ARG BASE_IMAGE=python:3.12-slim
FROM ${BASE_IMAGE}
WORKDIR /app
COPY pyproject.toml .
COPY src/roadseg/ src/roadseg/
RUN python -m pip install --no-cache-dir . --extra-index-url https://download.pytorch.org/whl/cpu
ENTRYPOINT ["roadseg"]
CMD ["--help"]
