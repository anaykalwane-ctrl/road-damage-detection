# Runs the Streamlit app on Hugging Face Spaces (Docker SDK), Render, Railway or any Docker host.
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces runs containers as user 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1
WORKDIR /home/user/app

COPY --chown=user streamlit_app/requirements.txt streamlit_app/requirements.txt
RUN pip install --no-cache-dir --user -r streamlit_app/requirements.txt

COPY --chown=user . .

ENV PORT=7860
EXPOSE 7860
# XSRF off: Spaces shows the app inside an iframe, where file uploads otherwise fail with 403
CMD streamlit run streamlit_app/streamlit_app.py --server.port=${PORT} --server.address=0.0.0.0 \
    --server.enableXsrfProtection=false --server.enableCORS=false
