# getting a debian base image for the PIPS-IPM++ build
ARG BASE_IMAGE=debian:stable
FROM $BASE_IMAGE

COPY run-pips.sh ./
COPY mps2jac.gms ./
COPY mps2gms2pips.sh ./

# installing the dependencies for building PIPS-IPM++
RUN apt-get update && \
      apt-get install -y git cmake libmpich-dev gcc g++ gfortran liblapack-dev libmetis-dev zlib1g-dev \
      pkgconf libmumps-dev

RUN git clone --recurse-submodules https://gitlab.com/pips-ipmpp/pips-ipmpp.git && \
      cd pips-ipmpp && \
      mkdir build && \
      cd build && \
      cmake .. -LA \
         -DWITH_MAKETEST=ON \
         -DCMAKE_PREFIX_PATH=/usr/lib64/mpich/bin \
         -DMUMPS_D_LIBRARY=/usr/lib/x86_64-linux-gnu/libdmumps.so \
         -DMUMPS_INCLUDE_DIR=/usr/include \
         -DCMAKE_BUILD_TYPE=Release && \
      make -j2

ENTRYPOINT ["/run-pips.sh"]
