# Unitree Go1 — T3: ходьба с RL-политикой

Политика на базе [Walk These Ways](https://github.com/Improbable-AI/walk-these-ways/tree/0e7236bdc81ce855cbe3d70345a7899452bdeb1c) (MIT) запускается на CPU. `/entrypoint.sh T3` в общем образе запускает `go1_bringup/t3.launch.py`: политика читает `/cmd_vel`, `/lowstate` и `/clock` и публикует только `/lowcmd_bare`. Общий [Safety Block T2](../docs/T2_DESIGN.md) проверяет эти цели и единственный публикует `/lowcmd`. Выход любого из двух процессов останавливает запуск T3.

## Сборка и проверка контракта

```bash
# Из корня репозитория:
docker build --platform linux/amd64 -t go1-solution:dev .
docker run --rm --network none go1-solution:dev ping
```

Контейнер работает без загрузок при запуске, без GPU и root. Общий манифест объявляет T3, скорость `0.5` м/с и `self_trained_rl=true`; при сборке SHA-256 экспортированного актёра проверяется по `checkpoints/SHA256SUMS`. Встроены дообученный актёр и исходный модуль адаптации.

## Локальная проверка ходьбы

Нужен локальный клон [публичного репозитория симулятора](https://github.com/Urika000/go1-simulator-public), его `run_local.py` и Docker Compose. Не запускайте отдельный симулятор одновременно с оценщиком.

```bash
# Из корня репозитория; укажите путь к своему клону симулятора:
simulator=/path/to/go1-simulator-public
docker pull --platform linux/amd64 registry.cookcloud.ru/go1-hackathon-remote-stage/go1-sim:v1.0
python3 T3/tools/evaluate.py --simulator "$simulator" --participant go1-solution:dev --episodes 10
```

Оценщик пересоздаёт оба контейнера на каждый эпизод, командует скоростью из `ping` и публикует результаты в JSON Lines. Отсчёт дистанции начинается после 1,5 с прогрева; измеряется проекция перемещения на исходное направление. `/odom/ground_truth` читает только локальный оценщик внутри публичного Simulator, не Participant. Публичные сценарии не заменяют закрытого Judge.

Метрики оценщика: время до 3 м, боковое отклонение на финише и его максимальный модуль от прогрева до финиша. Офлайн-сравнение с исходным актёром при 0,5 м/с описано ниже в разделе воспроизведения дообучения.

Исторический результат **до интеграции T2** в публичном MuJoCo при 0,5 м/с: медиана абсолютного сноса на 3 м снизилась **с 58,1 до 20,6 см (−64,5%)**, а медиана времени — с 27,57 до 26,93 с после прогрева. Обе политики прошли 10/10 без падений. Остаточный снос сменил сторону: политика идёт прямее, но не строго по линии. Сырые протоколы: [`исходный`](checkpoints/evidence/t3-cem-control-ros.jsonl) и [`дообученный`](checkpoints/evidence/t3-cem-tuned-ros.jsonl).

В отдельном историческом прогоне прежнего образа после исправления его фильтра: 10/10 эпизодов без падений за 26,97–27,04 с; `/lowcmd` не ниже 96,2 Гц, максимальная наблюдаемая пауза 12 мс. Это локальная проверка прежнего стека, не результат интеграции или Judge.

Проверка живого Safety Block, включая ROS-транспорт, описана в [проверках T2](../README.md#проверка-t2). В `go1_t3/safety.py` сохранён отдельный Python-фильтр только для офлайн-тестов, обучения и оценки.

Офлайн-тесты фильтра и трекера запускаются из `T3/`. Тесты фильтра используют вложенную в репозиторий публичную модель `models/unitree_go1`; другой каталог модели можно указать через `GO1_MODEL_DIR`.

```bash
uv run --no-project --python 3.12 --with mujoco==3.3.7 --with 'numpy<2' python -m unittest discover -s tests -v
```

## Воспроизведение дообучения

Метод кросс-энтропии (CEM) меняет 12 смещений последнего линейного слоя актёра `6.bias`. Другие параметры не меняются. Награда учитывает боковой снос вдоль траектории, продвижение вперёд и падения. Эпизоды обучения используют публичную MJCF-модель и офлайн-фильтр из `go1_t3/safety.py`, без ROS-транспорта. Абсолютная поза вычисляется средой только для награды и оценки, не передаётся политике.

```bash
# Из T3/: скачать исходные веса с той же закреплённой ревизии.
upstream=https://raw.githubusercontent.com/Improbable-AI/walk-these-ways/0e7236bdc81ce855cbe3d70345a7899452bdeb1c
weights_dir="$upstream/runs/gait-conditioned-agility/pretrain-v0/train/025417.456545/checkpoints"
mkdir -p results/upstream
(
  set -e
  cd results/upstream
  curl -fsSL "$upstream/LICENSE" -o LICENSE
  for file in body_latest.jit adaptation_module_latest.jit; do
    curl -fsSL "$weights_dir/$file" -o "$file"
  done
  sha256sum --strict --check <<'EOF'
6c14b59ca28550a012de3bf5d21fc7d6aa6b6d38eab4dc31e172519f12a19ece  body_latest.jit
f0adb113954058a37d2596282f041a3bb128365558ecf64405bbc1353d5dc1b0  adaptation_module_latest.jit
EOF
) || exit

uv_args=(--no-project --python 3.12 --with mujoco==3.3.7 --with numpy==1.26.4
  --with torch==2.7.1+cpu --extra-index-url https://download.pytorch.org/whl/cpu
  --index-strategy unsafe-best-match)
env_args=(--model ../models/unitree_go1
  --weights results/upstream --workers 16)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
uv run "${uv_args[@]}" python -m tools.fine_tune "${env_args[@]}" train \
  --out results/reproduction --seed 12314 --generations 8 --population 24 --seconds 12
uv run "${uv_args[@]}" python -m tools.fine_tune "${env_args[@]}" validate \
  --out results/reproduction/holdout.json --checkpoint results/reproduction/body_fine_tuned.jit

# Повторная оценка поставляемого актёра без переобучения.
# validate сверяет хеши точных исходников и читает config.json и result.json рядом с весами.
t3_dir="$(pwd -P)"
validation="$t3_dir/results/checkpoint-validation"
mkdir -p "$validation"
tar -xzf checkpoints/evidence/submission/training-source.tar.gz -C "$validation"
cp checkpoints/body_fine_tuned.jit checkpoints/evidence/{config,result}.json "$validation/"
(
  cd "$validation" || exit
  uv run "${uv_args[@]}" python -m tools.fine_tune \
    --model "$t3_dir/../models/unitree_go1" --weights "$t3_dir/results/upstream" --workers 16 \
    validate --out holdout.json --checkpoint body_fine_tuned.jit
)
```

Экспортированный актёр — `checkpoints/body_fine_tuned.jit`. Для проверки организаторами в `checkpoints/evidence/` сохраняются конфигурация, журнал поиска, выученные смещения и протоколы сопоставимых прогонов.

На 12 отложенных MuJoCo-стартах, не участвовавших в обучении, обе политики прошли 12/12 без падений; медиана бокового отклонения снизилась с 57,0 до 21,4 см. Для проверки использован экспортированный файл весов, а не промежуточные коэффициенты.

## Экспериментальный профиль удержания прямой

Экспериментальный `tracking` использует тот же CEM-актёр, настраивает походку, корректирует начальный курс по IMU и ограниченно компенсирует боковой снос по кинематике опорных ног. Веса не меняются. Штатный `/entrypoint.sh T3` не включает профиль. Для ручной проверки в симуляции его можно явно передать параметром `tracking_profile` файла запуска (или `--tracking-profile` при отдельном запуске модуля политики).

```bash
# Терминал 1, из корня репозитория, с загруженным образом симулятора:
simulator=/path/to/go1-simulator-public
python3 "$simulator/run_local.py" --task T3 --sim-only --headless --domain 37 \
  --sim-image registry.cookcloud.ru/go1-hackathon-remote-stage/go1-sim:v1.0

# Терминал 2, из корня репозитория, после готовности Simulator:
simulator=/path/to/go1-simulator-public
docker run --rm -it --name go1-t3-tracking --network host \
  -e ROS_DOMAIN_ID=37 -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp -e ROS_LOCALHOST_ONLY=0 \
  -e CYCLONEDDS_URI="$(cat "$simulator/user_data/ros2_custom_config_setup/cyclonedds_local.xml")" \
  --mount "type=bind,src=$PWD/T3/checkpoints/tracking_profile.json,dst=/tmp/tracking.json,readonly" \
  --entrypoint bash go1-solution:dev -c \
  'source /opt/ros/humble/setup.bash && source /opt/go1_ws/install/setup.bash &&
   exec ros2 launch go1_bringup t3.launch.py tracking_profile:=/tmp/tracking.json'

# Терминал 3: регулярная команда для tracking.
docker exec -it go1-t3-tracking bash -c \
  'source /opt/ros/humble/setup.bash && source /opt/go1_ws/install/setup.bash &&
   exec ros2 topic pub -r 20 /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.5}}"'
```

Только `tracking` ожидает регулярный `/cmd_vel` (например, 20 Гц) и актуальный возрастающий `LowState.tick` в эпохе `/clock`. После 500 мс симуляции без команды или 100 мс без свежего состояния актёр прекращает публикацию целей; независимый watchdog T2 переводит выход в удержание. При откате `/clock` политика прекращает выдавать цели до перезапуска T3. Это не аварийный останов физического привода. Одноразовая команда не заменяет heartbeat.

В той же среде `uv_args` / `env_args` из предыдущего раздела можно заново подобрать профиль на отдельном наборе, затем проверить замороженный результат на отложенных сценариях:

```bash
mkdir -p results/tracking-reproduction
uv run "${uv_args[@]}" python -m tools.locomotion_bench "${env_args[@]}" \
  --split screen --profile results/tracking-reproduction/profile.json \
  --out results/tracking-reproduction/screen.jsonl
uv run "${uv_args[@]}" python -m tools.locomotion_bench "${env_args[@]}" \
  --split holdout --profile results/tracking-reproduction/profile.json \
  --out results/tracking-reproduction/holdout.jsonl
```

Сценарии и метрики эксперимента заданы в `tools/locomotion_bench.py`. Успех в MuJoCo не подтверждает готовность к эксплуатации: фактическая скорость на ровном полу существенно ниже команды, физический Go1 и закрытый Judge не проверялись.

## Дообучение на фактическую скорость

Отдельный CEM-поиск изменяет 30 коэффициентов поправки к выходу CEM-актёра, используя фазы шага из уже доступных наблюдений. Во время поиска работает офлайн-фильтр. Истинная продольная скорость, боковой снос и падения считаются только в среде. Новые веса не заменяют поставляемого актёра.

Используйте `uv_args` и `env_args` из раздела воспроизведения выше:

```bash
uv run "${uv_args[@]}" python -m tools.speed_tune "${env_args[@]}" \
  train --out results/speed-reproduction \
  --initial checkpoints/evidence/speed-training/v1/selected.json \
  --population 28 --generations 21 --std .28 --seed 92039
uv run "${uv_args[@]}" python -m tools.speed_tune "${env_args[@]}" \
  select --run results/speed-reproduction --out results/speed-reproduction-selected
uv run "${uv_args[@]}" python -m tools.speed_tune "${env_args[@]}" \
  validate --run results/speed-reproduction-selected --seed 97309 \
  --out results/speed-reproduction-selected/holdout.jsonl

# Стадия устойчивости: продолжить с отобранного скоростного актёра,
# добавить тяжёлый груз, низкое сцепление и толчок.
uv run "${uv_args[@]}" python -m tools.speed_tune "${env_args[@]}" \
  train --out results/speed-robust-reproduction \
  --initial results/speed-reproduction-selected/selected.json --robust \
  --population 24 --generations 14 --std .19 --seed 98119
uv run "${uv_args[@]}" python -m tools.speed_tune "${env_args[@]}" \
  select --run results/speed-robust-reproduction --out results/speed-robust-reproduction-selected
uv run "${uv_args[@]}" python -m tools.speed_tune "${env_args[@]}" \
  validate --run results/speed-robust-reproduction-selected --seed 99401 \
  --out results/speed-robust-reproduction-selected/holdout.jsonl
```

Скоростной поиск оценивает 7-секундные старты, стадия устойчивости — 11-секундные (с толчком). Финалисты сравниваются на 8 м: проходимость и ограничения бокового сноса имеют приоритет над скоростью. Независимая проверка загружает экспорт из завершающего манифеста, сверяя базу, адаптацию, профиль, модель и хеш актёра. Папка каждого поиска должна быть новой.

## Сдача

**Для T3 используется общий образ с политикой без `tracking` и скоростных экспериментальных весов.** Эксперименты требуют регулярного `/cmd_vel`, а ТЗ T3 не задаёт периодичность. Историческая проверка отдельного образа до перехода на общий T2 прошла **10/10 без падений** с одной командой 0,50 м/с на эпизод; худшее зачётное время до 3 м — 27,03 с. Это не результат проверки общего образа или закрытого Judge.

Для подтверждения дообучения передать [веса](checkpoints/body_fine_tuned.jit), [конфигурацию](checkpoints/evidence/config.json), [полный журнал](checkpoints/evidence/training.jsonl) и [результат экспорта](checkpoints/evidence/result.json). В [комплекте сдачи](checkpoints/evidence/submission/) также есть сырые результаты одноразовой команды, локальные проверки допуска и архив точных версий четырёх исходников обучения, соответствующий `source_sha256` в конфигурации. `self_trained_rl=true` — декларация, не начисленные баллы.

Для официальной подачи нужны два поля: публичная ссылка на **конкретный GitHub-коммит** этих исходников и `docker pull --platform linux/amd64 <образ>@sha256:<digest>` для проекта команды в CookCloud Harbor. Публиковать следует тот же проверенный образ, не экспериментальный тег; локальный ID не является digest опубликованного манифеста. Проверить `docker pull` по полученному digest и соответствие веса `checkpoints/SHA256SUMS`. Порядок подачи — в [инструкции организаторов](https://github.com/Urika000/go1-simulator-public/blob/3473f086fd8a111592b4b9d822500c79f20c811a/docs/Инструкция_по_загрузке_решения.md).
