# getting a debian base image for the PIPS-IPM++ build
ARG BASE_IMAGE=debian:stable
FROM $BASE_IMAGE

COPY entrypoint.sh ./
COPY develop/ /develop/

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
      make -j2

RUN cd /develop/ && \
   python3 -m venv /opt/venv && \
   /opt/venv/pip install -r requirement.txt

ENV PATH="/opt/venv:$PATH"

ENTRYPOINT ["/entrypoint.sh"]
CMD ["interactive"]
