# getting a debian base image for the PIPS-IPM++ build
ARG BASE_IMAGE=debian:stable
FROM $BASE_IMAGE

ARG CTEST=false

ENV IN_DOCKER=True

COPY entrypoint.sh mps2jac.gms ./
COPY controller/controller.py controller/interactive_controller.py controller/pyproject.toml /controller/
COPY controller/testing /controller/testing

# installing the dependencies for building PIPS-IPM++
RUN apt-get update && \
      apt-get install -y git cmake libmpich-dev gcc g++ gfortran liblapack-dev libmetis-dev zlib1g-dev \
      pkgconf libmumps-dev python3 python3-pip python3-venv

RUN git clone --recurse-submodules https://gitlab.com/pips-ipmpp/pips-ipmpp.git && \
      cd pips-ipmpp && \
      mkdir build && \
      cd build && \
      cmake .. -LA \
         -DWITH_MAKETEST=ON \
         -DMUMPS_D_LIBRARY=/usr/lib/x86_64-linux-gnu/libdmumps.so \
         -DMUMPS_INCLUDE_DIR=/usr/include \
         -DCMAKE_BUILD_TYPE=Release && \
      make -j2 && \
      make install && \
      (if [ "$CTEST" = "true" ]; then ctest; fi) && \
      cd ../../ && \
      rm -r pips-ipmpp

RUN cd /controller/ && \
   python3 -m venv /opt/venv && \
   /opt/venv/bin/python -m ensurepip --upgrade && \
   /opt/venv/bin/python -m pip install --upgrade pip && \
   /opt/venv/bin/pip install .[dev]

ENV PATH="/opt/venv/bin:$PATH"

ENTRYPOINT ["/entrypoint.sh"]
CMD ["interactive"]
