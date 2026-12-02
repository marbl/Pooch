FROM mambaorg/micromamba:2.0.5

# Install dependencies
COPY --chown=$MAMBA_USER:$MAMBA_USER \
    environment.yml /tmp/environment.yml

RUN micromamba install -y -n base \
    -f /tmp/environment.yml && \
    micromamba clean --all --yes

# Activate environment during build
ARG MAMBA_DOCKERFILE_ACTIVATE=1

# Set working directory
WORKDIR /opt/pooch

# Copy Pooch source code and models
COPY --chown=$MAMBA_USER:$MAMBA_USER . .

# Install Pooch package
RUN pip install --no-deps .

# Default command
CMD ["bash"]