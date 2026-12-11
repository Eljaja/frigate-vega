FROM ghcr.io/blakeblackshear/frigate@sha256:c4e02d2c511847eebbda8e0e370b41c78e7b51247353de79340e06c3e95f11be

RUN python3 -m pip install --no-deps --only-binary=:all: tflite==2.18.0
COPY runtime/ /opt/frigate/vega_runtime/
COPY convert.py /opt/vega/convert.py
RUN python3 /opt/vega/convert.py /cpu_model.tflite /opt/vega/model
COPY vega.py vega_ncnn.py /opt/frigate/frigate/detectors/plugins/
ENV VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.x86_64.json
