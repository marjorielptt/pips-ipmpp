# getting a ubuntu base image for the PIPS-IPM++ build
FROM ubuntu:oracular

COPY . ./

# installing the dependencies for building PIPS-IPM++
RUN apt-get update && \
      apt-get install -y git curl cmake libmpich-dev gcc g++ gfortran liblapack-dev libmetis-dev zlib1g-dev pkgconf

RUN ls -R /usr/

# installing the HSL solvers
RUN git clone https://github.com/coin-or-tools/ThirdParty-HSL.git && \
      cd ThirdParty-HSL && \
      tar xzf ../.secure_files/coinhsl-2011.12.21-gams.tar.gz && \
      mv coinhsl-2011.12.21-gams coinhsl && \
      cat coinhsl/hsl_mc68/hsl_mc68i.f90 >> coinhsl/common/deps90.f90 && \
      ./configure && \
      make -j2 install

RUN mkdir build && \
      cd build && \
      cmake .. -LA \
      -DCMAKE_PREFIX_PATH=/usr/lib64/mpich/bin \
      -DWITH_MAKETEST=ON \
      -DMA27_LIBRARY=/usr/local/lib/libcoinhsl.so \
      -DMC30_LIBRARY=/usr/local/lib/libcoinhsl.so \
      -DMA57_LIBRARY=/usr/local/lib/libcoinhsl.so \
      -DMETIS_4_LIBRARY=/usr/lib/x86_64-linux-gnu/libmetis.so && \
      make -j2
