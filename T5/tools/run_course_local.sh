#!/usr/bin/env bash
# Local evaluation only. The public launcher owns both containers.
set -euo pipefail
if (( $# < 4 )) || [[ "$1" != 1.0 && "$1" != 2.0 ]]; then
    printf 'Usage: %s {1.0|2.0} X Y YAW_DEG [course_probe OPTIONS...]\n' "$0" >&2
    exit 2
fi
width=$1
shift
project=$(cd -- "$(dirname -- "$0")/.." && pwd)
sim_repo=${GO1_SIM_REPO:-$project/../go1-simulator-public}
if ! sim_repo=$(cd -- "$sim_repo" 2>/dev/null && pwd) || [[ ! -r "$sim_repo/run_local.py" ]]; then
    printf 'Set GO1_SIM_REPO to the official go1-simulator-public checkout.\n' >&2
    exit 2
fi
sim_image=${SIM_IMAGE:-registry.cookcloud.ru/go1-hackathon-remote-stage/go1-sim:v1.0}
participant_image=${PARTICIPANT_IMAGE:-go1-solution:dev}
if [[ $width == 1.0 ]]; then world=course_w10; else world=course_w20; fi
dds="$sim_repo/user_data/ros2_custom_config_setup/cyclonedds_local.xml"
markers="$sim_repo/go1_ws/src/go1_config/maps/${world}_markers.yaml"
if [[ ! -r "$dds" || ! -r "$markers" ]]; then
    printf 'Missing CycloneDDS configuration or %s markers in %s.\n' "$world" "$sim_repo" >&2
    exit 2
fi
full=${REQUIRE_FULL_SCORE:-0}
gpu=${T5_GPU_RENDER:-0}
if [[ $full == 1 && ${SIM_IMAGE:-} == '' ]]; then
    printf 'REQUIRE_FULL_SCORE=1 needs the local evaluator Simulator image (see README).\n' >&2
    exit 2
fi

# Gazebo Classic uses one host-network master across ROS domains.
exec 9>"${TMPDIR:-/tmp}/go1-t5-gazebo-11345.lock"
if ! flock -n 9 || [[ -n $(ss -H -ltn '( sport = :11345 )') ]]; then
    printf 'Gazebo master port 11345 is in use; stop the existing local run first.\\n' >&2
    exit 1
fi
mkdir -p "$project/results"
out=$(mktemp -d "$project/results/${width}m-XXXXXX")
printf 'Results=%s\n' "$out"

sim= part= watch= runner= judge= observer= capture=
stop_contacts() {
    docker exec "$sim" bash -ec 'kill -INT "$(cat /tmp/t5-contact.pid)"'
    wait "$watch"
    watch=
}
cleanup() {
    if [[ -n $watch ]]; then stop_contacts >/dev/null 2>&1 || true; fi
    if [[ -n $judge ]]; then docker stop --timeout 3 "$judge" >/dev/null 2>&1 || true; fi
    if [[ -n $observer ]]; then docker stop --timeout 3 "$observer" >/dev/null 2>&1 || true; fi
    if [[ -n $capture ]]; then wait "$capture" || true; fi
    if [[ -n $runner ]]; then
        kill -INT "$runner" 2>/dev/null || true
        wait "$runner" || true
    elif [[ $gpu == 1 ]]; then
        if [[ -n $part ]]; then docker stop --timeout 5 "$part" >/dev/null 2>&1 || true; fi
        if [[ -n $sim ]]; then docker stop --timeout 5 "$sim" >/dev/null 2>&1 || true; fi
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
if [[ $gpu == 1 ]]; then
    if [[ -z ${DISPLAY:-} || ! -r ${XAUTHORITY:-$HOME/.Xauthority} ]]; then
        printf 'T5_GPU_RENDER=1 needs DISPLAY, readable XAUTHORITY and Docker NVIDIA support.\n' >&2
        exit 2
    fi
    # Share the public launcher's domain reservation convention.
    mkdir -p /tmp/go1-local-domains
    domain=
    for ((candidate=220; candidate<230; ++candidate)); do
        exec 8>"/tmp/go1-local-domains/$candidate.lock"
        if flock -n 8; then domain=$candidate; break; fi
    done
    [[ -n $domain ]] || { printf 'No free local ROS domain in 220-229.\n' >&2; exit 1; }
    sim=t5-$(basename "$out")-sim
    part=t5-$(basename "$out")-participant
    docker run --rm --init -d --network host --name "$sim" --gpus all \
        -e NVIDIA_DRIVER_CAPABILITIES=graphics,display,utility -e "DISPLAY=$DISPLAY" \
        -e XAUTHORITY=/tmp/t5-xauth -v "${XAUTHORITY:-$HOME/.Xauthority}:/tmp/t5-xauth:ro" \
        -v /tmp/.X11-unix:/tmp/.X11-unix:ro -e GO1_DDS_LOCAL=1 \
        -e "ROS_DOMAIN_ID=$domain" -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
        -e CYCLONEDDS_URI=file:///home/ros/ros2_custom_config_setup/cyclonedds_local.xml \
        -v "$dds:/home/ros/ros2_custom_config_setup/cyclonedds_local.xml:ro" \
        "$sim_image" bash -c 'exec ros2 launch go1_simulation scenario.launch.py scenario:=course \
            "width:=$1" gui:=false lockstep:=true cameras:=true rgbd_camera:=true auto_goal:=false' _ "$width" \
        >> "$out/launch.log"
    docker run --rm --init -d --network host --name "$part" \
        -e "ROS_DOMAIN_ID=$domain" -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
        -e CYCLONEDDS_URI=file:///tmp/t5-dds.xml -v "$dds:/tmp/t5-dds.xml:ro" \
        "$participant_image" T5 >> "$out/launch.log"
    printf 'Pair started with GPU rendering; Simulator=%s Participant=%s\n' "$sim" "$part"
else
    python3 "$sim_repo/run_local.py" --task T5 --course-width "$width" \
        --sim-image "$sim_image" --participant-image "$participant_image" --headless --logs \
        > "$out/launch.log" 2>&1 &
    runner=$!
    for ((i=0; i<210; ++i)); do
        if grep -q 'Pair started' "$out/launch.log"; then break; fi
        if ! kill -0 "$runner" 2>/dev/null; then cat "$out/launch.log"; exit 1; fi
        sleep .5
    done
    if ! grep -m1 'Pair started' "$out/launch.log"; then tail -40 "$out/launch.log"; exit 1; fi
    sim=$(awk -F= '/^Simulator=/{print $2;exit}' "$out/launch.log")
    domain=$(awk '/^Run=/{for (i=1; i<=NF; i++) if ($i ~ /^domain=/) {print substr($i,8); exit}}' "$out/launch.log")
    [[ $domain =~ ^[0-9]+$ ]]
fi
judge=$sim-judge
ros_container=(--rm --init -i --network host -e "ROS_DOMAIN_ID=$domain" \
    -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp -e CYCLONEDDS_URI=file:///tmp/t5-dds.xml \
    -v "$dds:/tmp/t5-dds.xml:ro")
exact=false
if docker exec "$sim" bash -c '[[ ${T5_CONTACT_WORLD_PLUGIN:-0} == 1 ]]'; then
    exact=true
    for ((i=0; i<100; ++i)); do
        if docker exec "$sim" test -s /tmp/t5-physics-contacts.log; then break; fi
        sleep .3
    done
    if ! docker exec "$sim" test -s /tmp/t5-physics-contacts.log; then
        docker logs --tail 50 "$sim" >&2
        exit 1
    fi
elif [[ $full == 1 ]]; then
    printf 'Full scoring requires an in-process contact log.\\n' >&2
    exit 2
else
    docker exec -i "$sim" bash -ec \
        'g++ $(pkg-config --cflags gazebo) -std=c++17 -O2 -x c++ - $(pkg-config --libs gazebo) -o /tmp/t5-contact-probe' \
        < "$project/tools/contact_probe.cpp"
    docker exec "$sim" bash -ec 'printf "%s" "$$" > /tmp/t5-contact.pid; exec /tmp/t5-contact-probe "$1"' _ "$world" \
        > "$out/contacts.log" 2>&1 &
    watch=$!
    sleep 1
fi
if [[ $full == 1 ]]; then
    observer=$sim-visibility
    docker run "${ros_container[@]}" --name "$observer" --entrypoint bash \
        "$participant_image" -c 'source /opt/ros/humble/setup.bash; exec python3 -u -' \
        < "$project/tools/visibility_probe.py" > "$out/visibility.jsonl" 2> "$out/visibility.log" &
    capture=$!
    for ((i=0; i<180; ++i)); do
        if grep -Eq '"type":[[:space:]]*"ready"' "$out/visibility.jsonl"; then break; fi
        if ! kill -0 "$capture" 2>/dev/null; then break; fi
        sleep .5
    done
    if ! grep -Eq '"type":[[:space:]]*"ready"' "$out/visibility.jsonl"; then
        cat "$out/visibility.log" >&2
        docker logs --tail 50 "$sim" > "$out/simulator.log" 2>&1 || true
        printf 'Visibility observer did not receive all five calibrated RGB streams and GT.\n' >&2
        exit 1
    fi
    printf 'Visibility observer ready\n'
fi
status=0
docker run "${ros_container[@]}" --name "$judge" --entrypoint bash \
    "$participant_image" -c 'source /opt/ros/humble/setup.bash; exec python3 - "$@"' _ "$@" \
    < "$project/tools/course_probe.py" | tee "$out/pose.jsonl" || status=$?
if $exact; then
    end_ns=$(tail -n 1 "$out/pose.jsonl" | python3 -c '
import json, sys
row = json.loads(line) if (line := sys.stdin.readline()) else {}
print(max(round(row.get("sim_time", 0) * 1e9), row.get("aruco_end_ns", 0)))
')
    docker exec "$sim" bash -ec '
        for ((i=0; i<60; ++i)); do
            last=$(tail -n 16 /tmp/t5-physics-contacts.log | awk -F"[ =]" \
                "/^physics_frames=/{last=\$8} END{printf \"%.0f\",last}")
            if (( last >= $1 )); then break; fi
            sleep .25
        done
        cat /tmp/t5-physics-contacts.log
    ' _ "$end_ns" > "$out/contacts.log"
else
    stop_contacts
fi
if [[ $full == 1 ]]; then
    kill -0 "$capture" 2>/dev/null || status=1
    docker stop --timeout 5 "$observer" >/dev/null || status=1
    observer=
    wait "$capture" || true
    capture=
fi
if [[ $gpu == 1 ]]; then
    docker logs "$sim" > "$out/simulator.log" 2>&1
    docker logs "$part" > "$out/participant.log" 2>&1
fi
tail -n 1 "$out/contacts.log"
summary_args=()
if [[ $full == 1 ]]; then
    summary_args+=(--require-full-score)
elif [[ ${REQUIRE_CLEAN_FINISH:-0} == 1 ]]; then
    summary_args+=(--require-clean-finish)
fi
python3 "$project/tools/course_summary.py" "$out" "$markers" "${summary_args[@]}" \
    | tee "$out/summary.json" || status=1
if ((status)); then tail -45 "$out/launch.log"; fi
exit "$status"
