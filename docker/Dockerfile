FROM python:3.8-slim

WORKDIR /app

# Install system dependencies for OpenCV
RUN apt-get update && apt-get install -y \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the entire project
COPY . .

# Create directories for models and data
RUN mkdir -p models data

# Expose port if needed (for web interface, but not implemented)
# EXPOSE 8000

# Default command to run detection
CMD ["python", "src/detect.py"]
