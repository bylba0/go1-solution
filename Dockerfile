# Hackathon Go1 — образ решения (Participant). Требования ТЗ_T1: linux/amd64, Ubuntu 22.04, ROS 2 Humble,
# rmw_cyclonedds_cpp, только CPU, не root, без интернета на испытаниях (всё скачивается здесь, на этапе сборки).
#
# Сборка:  docker build --platform linux/amd64 -t go1-solution:dev .
# Та же база Ubuntu 22.04 / Humble, что у проверенных образов T3 и T5.
ARG BASE_IMAGE=ros:humble-ros-base-jammy@sha256:a18afd4a42ad603579d03b9012385dfeaf2e848423f0a6c41699766e7849c86c
# unitree_ros2: тот же коммит, что у симулятора организаторов (Dockerfile сима, UNITREE_ROS2_REF)
ARG UNITREE_ROS2_REF=668d1ec5a05d1c38d3306bdca7d59f2ba3581a88

FROM ${BASE_IMAGE} AS runtime_deps
USER root
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        libegl1 libgl1 libglfw3 python3-numpy python3-opencv python3-zipp \
        ros-humble-cv-bridge ros-humble-nav2-bringup \
        ros-humble-nav2-regulated-pure-pursuit-controller \
        ros-humble-rmw-cyclonedds-cpp ros-humble-slam-toolbox \
    && rm -rf /var/lib/apt/lists/*

FROM runtime_deps AS build_tools
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl git build-essential cmake python3-pip python3-setuptools \
        python3-colcon-common-extensions \
        ros-humble-rosidl-default-generators ros-humble-rosidl-generator-dds-idl \
    && rm -rf /var/lib/apt/lists/*

FROM build_tools AS build
ARG UNITREE_ROS2_REF
# Сообщения unitree_go: только cyclonedds_ws/src/unitree/unitree_go с закреплённого коммита
RUN git init -q /tmp/unitree_ros2 && cd /tmp/unitree_ros2 \
    && git remote add origin https://github.com/unitreerobotics/unitree_ros2.git \
    && git fetch -q --depth 1 origin "${UNITREE_ROS2_REF}" && git checkout -q FETCH_HEAD \
    && test "$(git rev-parse HEAD)" = "${UNITREE_ROS2_REF}" \
    && test -f cyclonedds_ws/src/unitree/unitree_go/msg/LowCmd.msg \
    && mkdir -p /opt/go1_ws/src && cp -r cyclonedds_ws/src/unitree/unitree_go /opt/go1_ws/src/unitree_go \
    && rm -rf /tmp/unitree_ros2

COPY src/ /opt/go1_ws/src/
COPY T5/CMakeLists.txt T5/package.xml /opt/go1_ws/src/go1_t5/
COPY T5/config /opt/go1_ws/src/go1_t5/config
COPY T5/go1_t5 /opt/go1_ws/src/go1_t5/go1_t5
COPY T5/launch /opt/go1_ws/src/go1_t5/launch
COPY T5/src /opt/go1_ws/src/go1_t5/src
RUN source /opt/ros/humble/setup.bash && cd /opt/go1_ws \
    && colcon build --merge-install --install-base /opt/go1_ws/install \
         --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
    && rm -rf build log

FROM build_tools AS python_deps
# Закреплённые зависимости MuJoCo и тот же CPU Torch, что у проверенного T3.
COPY config/standalone-python.lock /opt/wheels/requirements.lock
RUN python3 -m pip download --only-binary=:all: --no-deps --require-hashes \
        -r /opt/wheels/requirements.lock -d /opt/wheels \
    && python3 -m pip install --no-index --find-links=/opt/wheels --no-deps --require-hashes \
        --prefix=/opt/pyprefix -r /opt/wheels/requirements.lock

RUN python3 -m pip install --no-cache-dir --prefix=/opt/pyprefix \
        --extra-index-url https://download.pytorch.org/whl/cpu 'torch==2.7.1+cpu'

FROM build_tools AS policy_assets
WORKDIR /opt/weights
COPY T3/checkpoints/body_fine_tuned.jit T3/checkpoints/SHA256SUMS ./
RUN sha256sum --strict --check SHA256SUMS \
    && mv body_fine_tuned.jit body_latest.jit \
    && rm SHA256SUMS
RUN base=https://raw.githubusercontent.com/Improbable-AI/walk-these-ways/0e7236bdc81ce855cbe3d70345a7899452bdeb1c; \
    curl -fsSL --retry 3 "$base/LICENSE" -o LICENSE \
    && curl -fsSL --retry 3 \
        "$base/runs/gait-conditioned-agility/pretrain-v0/train/025417.456545/checkpoints/adaptation_module_latest.jit" \
        -o adaptation_module_latest.jit \
    && echo 'f0adb113954058a37d2596282f041a3bb128365558ecf64405bbc1353d5dc1b0  adaptation_module_latest.jit' | sha256sum --check

FROM runtime_deps AS runtime
# Колёса установлены на этапе сборки (с проверкой хэшей) в отдельный префикс; pip в итоговом образе не нужен.
# pip из Debian с --prefix кладёт в <prefix>/local/lib/python3.10/dist-packages → копируем в /usr/local (есть в sys.path). Проверяем версию и что numpy остался 1.x (ROS Humble).
COPY --from=python_deps /opt/pyprefix/local/ /usr/local/
RUN python3 -c "import cv2, mujoco, numpy, torch; assert mujoco.__version__ == '3.3.7'; assert numpy.__version__.startswith('1.'); assert torch.__version__ == '2.7.1+cpu'; assert hasattr(cv2, 'aruco')"

COPY --from=build /opt/go1_ws/install /opt/go1_ws/install
COPY --from=policy_assets /opt/weights /opt/go1/t3/weights
COPY T3/go1_t3/policy.py T3/go1_t3/ros_node.py T3/go1_t3/tracking.py /opt/go1/t3/go1_t3/

# Модель Go1 и перечень пар коллизий (источник: models/unitree_go1/SOURCE.md) + проверка SHA-256
COPY models/unitree_go1 /opt/go1/models/unitree_go1
RUN cd /opt/go1/models/unitree_go1 && sha256sum -c --quiet SHA256SUMS \
    && python3 -c "import mujoco; m = mujoco.MjModel.from_xml_path('go1.xml'); assert m.nu == 12, m.nu"

COPY solution_manifest.json /opt/go1/solution_manifest.json
COPY tools/validate_manifest.py tools/check_link.py /opt/go1/
COPY --chmod=0755 entrypoint.sh /entrypoint.sh

# Сборка падает, если манифест нарушает протокол ping (ровно 4 поля, типы, T2..T5 без повторов, скорость только с T3)
# или у заявленного задания нет launch-файла go1_bringup/launch/t<N>.launch.py
RUN python3 /opt/go1/validate_manifest.py /opt/go1/solution_manifest.json /opt/go1_ws/install/share/go1_bringup/launch

# Проверки на этапе сборки: типы unitree_go, манифест, ping без ROS
RUN source /opt/ros/humble/setup.bash && source /opt/go1_ws/install/setup.bash \
    && python3 -c "from unitree_go.msg import LowCmd, LowState; assert len(LowCmd().motor_cmd) == 20" \
    && /entrypoint.sh ping | python3 -c "import json, sys; json.load(sys.stdin)"

# Не root: пользователь ros (UID 1000) есть в базе организаторов; в ros:humble-ros-base — создаём
RUN id -u ros >/dev/null 2>&1 || useradd -m -u 1000 -s /bin/bash ros
ENV RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
    GO1_MODEL_DIR=/opt/go1/models/unitree_go1 \
    PYTHONUNBUFFERED=1
USER ros
WORKDIR /home/ros
ENTRYPOINT ["/entrypoint.sh"]
CMD ["ping"]
