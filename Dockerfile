# syntax=docker/dockerfile:1
FROM continuumio/miniconda3

LABEL maintainer="Andrew McPherson <andrew.mcpherson@gmail.com>"

ARG REMIXT_VERSION=latest
ARG INSTALL_FROM=local
LABEL version="${REMIXT_VERSION}"

# Avoid interactive prompts during package install
ENV DEBIAN_FRONTEND=noninteractive

# Install Python 3.11 and system dependencies (build tools, htslib, boost for shapeit4)
RUN conda install -y python=3.11 && conda clean -afy
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential git ca-certificates pkg-config \
        libhts-dev libboost-iostreams-dev libboost-program-options-dev \
        zlib1g-dev libbz2-dev liblzma-dev libcurl4-gnutls-dev libssl-dev \
        bcftools samtools tabix bwa \
    && rm -rf /var/lib/apt/lists/*

# Build shapeit4, linking boost by name as its makefile hard codes x86_64 library paths
RUN git clone --branch v4.2.2 --depth 1 https://github.com/odelaneau/shapeit4.git /opt/shapeit4 \
    && cd /opt/shapeit4 \
    && sed -i 's|HTSLIB_INC=.*|HTSLIB_INC=/usr/include/htslib|' makefile \
    && sed -i 's|HTSLIB_LIB=.*|HTSLIB_LIB=-lhts|' makefile \
    && sed -i 's|BOOST_LIB_IO=.*|BOOST_LIB_IO=-lboost_iostreams|' makefile \
    && sed -i 's|BOOST_LIB_PO=.*|BOOST_LIB_PO=-lboost_program_options|' makefile \
    && sed -i 's|CXXFLAG=-O3 -mavx2 -mfma|CXXFLAG=-O3|' makefile \
    && make -j$(nproc) \
    && cp bin/shapeit4.2 /usr/local/bin/shapeit4

# Build bingraphsample
RUN cd /opt/shapeit4/tools/bingraphsample \
    && sed -i 's|HTSLIB_INC=.*|HTSLIB_INC=/usr/include/htslib|' makefile \
    && sed -i 's|HTSLIB_LIB=.*|HTSLIB_LIB=-lhts|' makefile \
    && sed -i 's|BOOST_LIB_IO=.*|BOOST_LIB_IO=-lboost_iostreams|' makefile \
    && sed -i 's|BOOST_LIB_PO=.*|BOOST_LIB_PO=-lboost_program_options|' makefile \
    && sed -i 's|CXXFLAG=.*|CXXFLAG=-O3|' makefile \
    && make -j$(nproc) \
    && cp bin/bingraphsample /usr/local/bin/bingraphsample \
    && rm -rf /opt/shapeit4

# Install shapeit2, used for GRCh37 phasing
RUN wget -q https://mathgen.stats.ox.ac.uk/genetics_software/shapeit/shapeit.v2.r904.glibcv2.17.linux.tar.gz \
    && tar xzf shapeit.v2.r904.glibcv2.17.linux.tar.gz \
    && cp shapeit.v2.904.*/bin/shapeit /usr/local/bin/shapeit \
    && rm -rf shapeit.v2*

# Install remixt (from local source or GitHub depending on INSTALL_FROM)
# The local source is mounted read only and installed from a copy so the
# build leaves no artifacts in the working tree
RUN --mount=type=bind,target=/opt/remixt,ro \
    if [ "$INSTALL_FROM" = "local" ]; then \
        cp -r /opt/remixt /tmp/remixt && pip install --no-cache-dir /tmp/remixt && rm -rf /tmp/remixt; \
    elif [ "$REMIXT_VERSION" = "latest" ]; then \
        pip install --no-cache-dir "remixt @ git+https://github.com/amcpherson/remixt.git"; \
    else \
        pip install --no-cache-dir "remixt @ git+https://github.com/amcpherson/remixt.git@v${REMIXT_VERSION}"; \
    fi && \
    pip install --no-cache-dir pysam click

# Configure matplotlib for non-interactive use
RUN mkdir -p /root/.config/matplotlib && \
    echo "backend : Agg" > /root/.config/matplotlib/matplotlibrc

WORKDIR /

