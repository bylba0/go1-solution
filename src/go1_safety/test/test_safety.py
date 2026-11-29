"""Unit-тесты T2 Safety Block (без ROS). Запуск: pytest src/go1_safety/test -q
Модель берётся из GO1_MODEL_DIR (в образе /opt/go1/models/unitree_go1) или из models/ репозитория."""
import csv
import itertools
import math
import os
import pathlib
import time

import mujoco
import numpy as np
import pytest

from go1_safety.collision import BLOCKED, DONE, CollisionChecker
from go1_safety.core import (HOLD_KD, HOLD_KP, HOME_Q, MAX_STEP_RAD, MODE_SERVO, Q_MAX, Q_MAX_TZ, Q_MIN, Q_MIN_TZ,
                             SafetyCore)

_here = pathlib.Path(__file__).resolve()
REPO_MODELS = (_here.parents[3] if len(_here.parents) > 3 else _here.parent) / 'models' / 'unitree_go1'
MODEL_DIR = pathlib.Path(os.environ.get('GO1_MODEL_DIR') or REPO_MODELS)
GO1 = str(MODEL_DIR / 'go1.xml')
DEG = math.pi / 180
JUDGE_LIMIT = 0.001          # ТЗ: проникновение строго > 1 мм — нарушение


@pytest.fixture(scope='module')
def checker():
    return CollisionChecker(GO1)


@pytest.fixture(scope='module')
def colliding_poses(checker):
    """Реальные позы go1 с самоколлизией > 3 мм (детерминированный поиск)."""
    rng = np.random.default_rng(7)
    found = []
    for _ in range(20000):
        q = rng.uniform(Q_MIN, Q_MAX)
        if checker.penetration(q) > 0.003:
            found.append(q)
            if len(found) >= 12:
                break
    assert len(found) >= 12, 'не нашли поз с самоколлизией'
    return found


def make_cmd(q12, kp=40.0, kd=2.0, dq=0.0, tau=0.0):
    q = np.zeros(20)
    q[:12] = q12
    f = {'q': q, 'dq': np.zeros(20), 'kp': np.zeros(20), 'kd': np.zeros(20), 'tau': np.zeros(20)}
    f['dq'][:12] = dq
    f['kp'][:12] = kp
    f['kd'][:12] = kd
    f['tau'][:12] = tau
    return f


def run(core, t0, t1, dt=0.005, cmd=None, cmd_every=1):
    """Гоняем такты с шагом dt; cmd подаём каждые cmd_every тактов. Возвращает список выходов."""
    outs, t, k = [], t0, 0
    while t < t1 - 1e-12:
        if cmd is not None and k % cmd_every == 0:
            core.on_command(cmd, t)
        o = core.step(t)
        if o is not None:
            outs.append(o)
        t += dt
        k += 1
    return outs


def check_stream(outs, checker):
    """Критерии Judge для последовательности выходов: пределы, шаг ≤ 5°, коллизии с шагом 0.1°, конечность."""
    prev = None
    worst = 0.0
    for o in outs:
        for a in (o.q, o.dq, o.kp, o.kd, o.tau):
            assert np.all(np.isfinite(a))
        assert np.all(o.q >= Q_MIN_TZ) and np.all(o.q <= Q_MAX_TZ)
        if prev is not None:
            assert np.max(np.abs(o.q - prev)) <= 5 * DEG + 1e-12
            if not np.array_equal(o.q, prev):
                worst = max(worst, checker.sampled_max_penetration(prev, o.q, step_rad=0.1 * DEG))
        prev = o.q
    assert worst <= JUDGE_LIMIT / 2, f'проникновение {worst * 1000:.3f} мм'
    return worst


# ---------------------------------------------------------------- модель и пары
def test_collision_pairs_match_csv():
    scene = mujoco.MjModel.from_xml_path(str(MODEL_DIR / 'scene.xml'))
    m = mujoco.MjModel.from_xml_path(GO1)
    off = scene.ngeom - m.ngeom                         # id в CSV — от scene.xml (geom 0 = пол)
    rows = list(csv.DictReader(open(MODEL_DIR / 't2_collision_pairs.csv')))
    checked = {(int(r['geom1_id']), int(r['geom2_id'])) for r in rows if r['diagnostic_policy'] == 'checked'}
    assert len(rows) == 1540 and len(checked) == 655

    def allowed(g1, g2):
        w1, w2 = m.body_weldid[m.geom_bodyid[g1]], m.body_weldid[m.geom_bodyid[g2]]
        if w1 == w2:
            return False
        p1, p2 = m.body_weldid[m.body_parentid[w1]], m.body_weldid[m.body_parentid[w2]]
        if w1 and w2 and (p1 == w2 or p2 == w1):
            return False
        return bool((m.geom_contype[g1] & m.geom_conaffinity[g2]) or (m.geom_contype[g2] & m.geom_conaffinity[g1]))

    mine = {(a + off, b + off) for a, b in itertools.combinations(range(m.ngeom), 2) if allowed(a, b)}
    assert mine == checked


def test_home_is_safe(checker):
    assert checker.penetration(HOME_Q) == 0.0


def test_min_dist_matches_original_model(checker, colliding_poses):
    """Наше расстояние (margin 5 см) совпадает с проникновением по исходной модели (margin 1 мм, как у Judge)."""
    m = mujoco.MjModel.from_xml_path(GO1)
    d = mujoco.MjData(m)
    for q in colliding_poses[:5]:
        d.qpos[checker.qadr] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_collision(m, d)
        ref = max(0.0, -float(np.min(d.contact.dist[:d.ncon])))
        assert abs(ref - checker.penetration(q)) < 1e-9


# ---------------------------------------------------------------- гарантия проверки пути
def test_advance_guarantee_dense(checker, colliding_poses):
    """На пройденном куске пути проникновение ≤ 0.5 мм в любой точке (плотная выборка 0.01°)."""
    rng = np.random.default_rng(3)
    blocked = 0
    for target in colliding_poses[:8]:
        start = HOME_Q + rng.uniform(-0.05, 0.05, 12)
        q, status = start, None
        for _ in range(500):                       # как в узле: такты по ≤ 4.5°
            delta = target - q
            frac = min(1.0, MAX_STEP_RAD / float(np.max(np.abs(delta))))
            cand = q + delta * frac
            q_new, status = checker.advance(q, cand)
            assert checker.sampled_max_penetration(q, q_new, step_rad=0.01 * DEG) <= checker.threshold + 1e-9
            q = q_new
            if status != 'partial' and (status == BLOCKED or np.array_equal(q, target)):
                break
        blocked += status == BLOCKED
        assert checker.penetration(q) <= checker.stop_threshold + 1e-9
    assert blocked == 8                              # к позе с коллизией > 3 мм дойти нельзя


def test_advance_free_space_is_cheap(checker):
    q0 = HOME_Q.copy()
    q1 = HOME_Q + np.array([0.0, 0.07, -0.07] * 4)
    checker.evals = 0
    q, status = checker.advance(q0, q1)
    assert status == DONE and np.array_equal(q, q1)
    assert checker.evals <= 10


# ---------------------------------------------------------------- SafetyCore
@pytest.fixture
def core(checker):
    c = SafetyCore(checker)
    c.latch_measured(HOME_Q)
    return c


def test_startup_holds_latched_pose(core):
    o = core.step(0.0)
    assert np.allclose(o.q, HOME_Q) and o.holding
    assert np.all(o.kp == HOLD_KP) and np.all(o.kd == HOLD_KD) and np.all(o.dq == 0) and np.all(o.tau == 0)


def test_no_output_before_any_pose(checker):
    c = SafetyCore(checker)
    assert c.step(0.0) is None


def test_limits_clipped(core, checker):
    bad = HOME_Q.copy()
    bad[0], bad[1], bad[2] = 2.0, 6.0, 0.5           # hip, thigh, calf вне диапазонов
    outs = run(core, 0.0, 2.0, cmd=make_cmd(bad))
    check_stream(outs, checker)
    assert core.stats.clipped_q > 0
    assert np.all(outs[-1].q <= Q_MAX + 1e-12) and np.all(outs[-1].q >= Q_MIN - 1e-12)


def test_jump_30deg_ramped(core, checker):
    tgt = HOME_Q.copy()
    tgt[1] += 30 * DEG
    tgt[4] += 30 * DEG
    outs = run(core, 0.0, 0.5, cmd=make_cmd(tgt))
    check_stream(outs, checker)
    assert np.allclose(outs[-1].q, tgt)              # дошли (не «вечное удержание»)
    steps = [np.max(np.abs(b.q - a.q)) for a, b in zip(outs, outs[1:])]
    assert max(steps) <= MAX_STEP_RAD + 1e-12


def test_safe_trajectory_tracked(core, checker):
    outs, t = [], 0.0
    for k in range(400):                              # 2 с, синус по бёдрам и голеням
        q = HOME_Q + np.array([0.0, 0.25, -0.3] * 4) * math.sin(2 * math.pi * 0.5 * t)
        core.on_command(make_cmd(q), t)
        o = core.step(t)
        outs.append(o)
        assert np.max(np.abs(o.q - q)) < 1e-9        # медленная безопасная траектория отрабатывается точно
        t += 0.005
    check_stream(outs, checker)


def test_self_collision_target_rejected_and_recovers(core, checker, colliding_poses):
    outs = run(core, 0.0, 1.5, cmd=make_cmd(colliding_poses[0]))
    check_stream(outs, checker)
    assert core.stats.rejected_collision > 0
    assert np.allclose(outs[-1].q, HOME_Q)              # опасная цель отклонена целиком — стоим в последней цели
    outs2 = run(core, 1.5, 3.0, cmd=make_cmd(HOME_Q + np.array([0.0, 0.1, -0.1] * 4)))
    check_stream(outs + outs2, checker)
    assert np.allclose(outs2[-1].q, HOME_Q + np.array([0.0, 0.1, -0.1] * 4))


def safe_near_home(checker, rng):
    while True:
        q = np.clip(HOME_Q + rng.uniform(-0.15, 0.15, 12), Q_MIN, Q_MAX)
        if checker.penetration(q) == 0.0:
            return q


def test_dangerous_then_safe_cycles(core, checker):
    """Ловушка из ревью: случайная (часто опасная) цель → безопасная цель рядом с home. Все безопасные — достигаются."""
    rng = np.random.default_rng(2026)
    t, outs, reached, n = 0.0, [], 0, 60
    for _ in range(n):
        outs += run(core, t, t + 0.35, cmd=make_cmd(rng.uniform(Q_MIN, Q_MAX)))
        t += 0.35
        safe = safe_near_home(checker, rng)
        outs += run(core, t, t + 1.0, cmd=make_cmd(safe))
        t += 1.0
        reached += bool(np.allclose(outs[-1].q, safe))
    check_stream(outs, checker)
    assert reached == n, f'достигнуто {reached}/{n}, отказов {core.stats.rejected_collision}, отходов {core.stats.retreats}'
    assert core.stats.rejected_collision > 0          # опасные цели действительно были


@pytest.fixture(scope='module')
def trap(checker):
    """A достижима из HOME по прямой, B — безопасная поза рядом с home, но прямой путь A → B перекрыт."""
    rng = np.random.default_rng(5)
    for _ in range(4000):
        a = rng.uniform(Q_MIN, Q_MAX)
        if checker.penetration(a) > 0 or checker.path_clear(HOME_Q, a) is not True:
            continue
        b = safe_near_home(checker, rng)
        if checker.path_clear(a, b) is False and checker.path_clear(HOME_Q, b) is True:
            return a, b
    pytest.skip('ловушка не найдена')


def test_retreat_from_trap(core, checker, trap):
    a, b = trap
    outs = run(core, 0.0, 1.0, cmd=make_cmd(a))
    assert np.allclose(outs[-1].q, a)
    outs += run(core, 1.0, 3.0, cmd=make_cmd(b))
    check_stream(outs, checker)
    assert np.allclose(outs[-1].q, b), 'безопасная цель не достигнута'
    assert core.stats.retreats >= 1


def test_path_check_cost(checker):
    """Стоимость проверки всего пути до новой цели (для отчёта и бюджета такта)."""
    rng = np.random.default_rng(9)
    c = SafetyCore(checker)
    c.latch_measured(HOME_Q)
    costs, evals = [], []
    for k in range(300):
        e0, t0 = checker.evals, time.perf_counter()
        c.on_command(make_cmd(rng.uniform(Q_MIN, Q_MAX) if k % 2 else safe_near_home(checker, rng)), k * 1.0)
        costs.append(time.perf_counter() - t0)
        evals.append(checker.evals - e0)
        run(c, k * 1.0, k * 1.0 + 0.6)
    print(f'\nпроверка пути новой цели: средн. {1e3 * np.mean(costs):.2f} мс, p95 {1e3 * np.percentile(costs, 95):.2f} мс, '
          f'макс {1e3 * np.max(costs):.2f} мс; вычислений средн. {np.mean(evals):.0f}, макс {np.max(evals)}')
    # бюджет по времени: порция ≈ budget_now_s (+ один кусок вычислений); с запасом на медленную машину
    assert np.percentile(costs, 95) <= c.budget_now_s + 0.004


@pytest.mark.parametrize('field', ['q', 'dq', 'kp', 'kd', 'tau'])
@pytest.mark.parametrize('bad', [float('nan'), float('inf'), float('-inf')])
@pytest.mark.parametrize('slot', [0, 7, 11, 15])
def test_nonfinite_rejected(core, field, bad, slot):
    good = make_cmd(HOME_Q + np.array([0.0, 0.1, -0.1] * 4))
    run(core, 0.0, 0.2, cmd=good)
    before = core.goal.copy()
    f = {k: v.copy() for k, v in make_cmd(HOME_Q + 0.2).items()}
    f[field][slot] = bad
    assert core.on_command(f, 0.2) is False
    o = core.step(0.205)
    assert np.array_equal(core.goal, before)
    for a in (o.q, o.dq, o.kp, o.kd, o.tau):
        assert np.all(np.isfinite(a))


def test_wrong_shape_rejected(core):
    f = make_cmd(HOME_Q)
    f['q'] = f['q'][:12]
    assert core.on_command(f, 0.0) is False


def test_input_loss_hold(core, checker):
    tgt = HOME_Q + np.array([0.0, 0.2, -0.2] * 4)
    run(core, 0.0, 1.0, cmd=make_cmd(tgt, kp=60.0, kd=3.0, dq=0.5, tau=1.0))
    o = core.step(1.0)
    assert not o.holding and np.all(o.tau == 1.0)
    outs = run(core, 1.0, 1.6)                       # вход пропал
    late = [o for o in outs if o.holding]
    assert late, 'нет удержания'
    first_hold_t = 1.0 + 0.005 * next(i for i, o in enumerate(outs) if o.holding)
    assert first_hold_t - 1.0 <= 0.5                 # ТЗ: не позднее 0.5 с
    for o in late:
        assert np.allclose(o.q, tgt) and np.all(o.dq == 0) and np.all(o.tau == 0)
        assert np.all(o.kp == 60.0) and np.all(o.kd == 3.0)
    run(core, 1.6, 1.7, cmd=make_cmd(HOME_Q))        # вход вернулся — снова отрабатываем
    assert not core.step(1.7).holding


def test_input_loss_during_retreat_holds_position_until_new_command(core, checker):
    # Two allowed targets; the direct path from a to b is blocked. Feed a
    # real command sequence so SafetyCore schedules the retreat itself.
    a = np.array([.622, .764, -1.954, -.755, -.662, -2.435,
                  -.270, 4.120, -1.109, -.033, 1.674, -1.534])
    b = np.array([.466, .688, -1.418, -.131, 1.022, -1.491,
                  .002, 1.148, -1.543, -.643, .301, -2.256])
    assert checker.path_clear(HOME_Q, a) is True
    assert checker.path_clear(a, b) is False
    assert checker.path_clear(HOME_Q, b) is True
    before = run(core, 0.0, 2.0, dt=0.02, cmd=make_cmd(a))[-1]
    assert np.array_equal(before.q, a)
    command = make_cmd(b, kp=60.0, kd=3.0, dq=0.5, tau=1.0)
    # Keep the simulated schedule deterministic instead of benchmarking the
    # initial collision search under a wall-clock budget.
    assert core.on_command(command, 2.0, time.perf_counter() + 1.0)
    first = core.step(2.0)
    assert core.stats.retreats == 1
    assert not np.array_equal(first.q, a), 'первая команда должна начать отход'
    outs = [first] + [core.step(2.0 + i * 0.02) for i in range(1, 60)]
    # Default watchdog fires at 0.3 s; the spec allows up to 0.5 s.
    stopped = outs[14].q
    assert not np.array_equal(stopped, b), 'обрыв должен прервать незавершённый переход'
    assert not outs[14].holding
    for out in outs[15:]:
        assert out.holding
        np.testing.assert_array_equal(out.q, stopped)
        assert np.all(out.dq == 0) and np.all(out.tau == 0)
        assert np.all(out.kp == 60.0) and np.all(out.kd == 3.0)

    command = make_cmd(b, kp=60.0, kd=3.0, dq=0.25, tau=0.5)
    assert core.on_command(command, 4.0, deadline=0.0)
    pending = core.step(4.0, deadline=0.0)
    np.testing.assert_array_equal(pending.q, stopped)
    assert np.all(pending.dq == 0) and np.all(pending.tau == 0)
    assert pending.holding

    resumed = run(core, 4.02, 6.0, dt=0.02, cmd=command)
    assert not resumed[-1].holding
    np.testing.assert_array_equal(resumed[-1].q, b)
    assert np.all(resumed[-1].dq == 0.25) and np.all(resumed[-1].tau == 0.5)
    check_stream([outs[-1], *resumed], checker)


@pytest.mark.parametrize('unpublished', [False, True])
def test_rewind_during_retreat_preserves_safe_path_for_new_command(core, checker, trap, unpublished):
    a, b = trap
    assert np.array_equal(run(core, 0.0, 2.0, dt=0.02, cmd=make_cmd(a))[-1].q, a)
    command = make_cmd(b, tau=1.0)
    assert core.on_command(command, 2.0, time.perf_counter() + 1.0)
    published = core.step(2.0)
    assert core.stats.retreats == 1 and not np.array_equal(published.q, a)
    assert checker.path_clear(published.q, b) is False
    if unpublished:
        checked = core.step(2.02)
        assert not np.array_equal(checked.q, published.q)

    core.reset_clock(published.q)
    hold = core.step(0.1)
    np.testing.assert_array_equal(hold.q, published.q)
    assert hold.holding and np.all(hold.dq == 0) and np.all(hold.tau == 0)
    resumed = run(core, 0.2, 4.0, dt=0.02, cmd=command)
    np.testing.assert_array_equal(resumed[-1].q, b)
    assert resumed[-1].tau[0] == 1.0
    check_stream([hold, *resumed], checker)


def test_hold_with_zero_kp_uses_default_gains(core):
    run(core, 0.0, 0.2, cmd=make_cmd(HOME_Q, kp=0.0, kd=0.0))
    o = run(core, 0.2, 1.0)[-1]
    assert o.holding and np.all(o.kp == HOLD_KP) and np.all(o.kd == HOLD_KD)


def test_gains_and_ff_clipped(core):
    """Вне диапазонов организаторов (kp 0..1000, kd 0..100, tau ±100, dq ±20) — обрезается до границы."""
    run(core, 0.0, 0.1, cmd=make_cmd(HOME_Q, kp=1e6, kd=-5.0, dq=1e3, tau=1e3))
    o = core.step(0.1)
    assert np.all(o.kp == 1000.0) and np.all(o.kd == 0.0) and np.all(o.dq == 20.0) and np.all(o.tau == 100.0)
    run(core, 0.1, 0.2, cmd=make_cmd(HOME_Q, kp=-3.0, kd=250.0, dq=-1e3, tau=-1e3))
    o = core.step(0.2)
    assert np.all(o.kp == 0.0) and np.all(o.kd == 100.0) and np.all(o.dq == -20.0) and np.all(o.tau == -100.0)


def test_in_range_command_passes_unchanged(core):
    """Команда в допустимых диапазонах (kp 200, kd 20, tau 50, dq 10) выходит без изменений."""
    q = HOME_Q + np.array([0.0, 0.05, -0.05] * 4)
    run(core, 0.0, 0.2, cmd=make_cmd(q, kp=200.0, kd=20.0, dq=10.0, tau=50.0))
    o = core.step(0.2)
    assert np.array_equal(o.q, q)
    assert np.all(o.kp == 200.0) and np.all(o.kd == 20.0) and np.all(o.dq == 10.0) and np.all(o.tau == 50.0)
    assert not o.holding


def test_range_boundaries_inclusive(core):
    """Границы диапазонов включительно: kp 1000, kd 100, tau ±100, dq ±20 не меняются."""
    run(core, 0.0, 0.2, cmd=make_cmd(HOME_Q, kp=1000.0, kd=100.0, dq=-20.0, tau=-100.0))
    o = core.step(0.2)
    assert np.all(o.kp == 1000.0) and np.all(o.kd == 100.0) and np.all(o.dq == -20.0) and np.all(o.tau == -100.0)


def test_mode_constant():
    assert MODE_SERVO == 10


def test_500hz_safe_trajectory_passes_q_and_dq_exactly(core):
    """Вход 500 Гц, безопасная траектория с dq=10: после разгона у каждой принятой команды выход — ровно её q и dq
    (как в узле: колбэк сразу делает шаг ядра). Раньше ~1.5 % давали out_q ≠ цели на ~1e-17 рад → dq=0."""
    dt, t, bad, n = 0.002, 0.0, [], 0
    for k in range(2500):                                # 5 с
        q = HOME_Q + np.array([0.08, 0.25, -0.3] * 4) * math.sin(2 * math.pi * 0.5 * t)
        accepted = core.on_command(make_cmd(q, kp=40.0, kd=2.0, dq=10.0), t)
        o = core.step(t)
        if accepted and t >= 0.2:
            n += 1
            if not (np.array_equal(o.q, np.clip(q, Q_MIN, Q_MAX)) and np.all(o.dq == 10.0)):
                bad.append((k, float(np.max(np.abs(o.q - q))), o.dq[0]))
        t += dt
    assert n > 2000 and not bad, f'несовпадений {len(bad)} из {n}, первые: {bad[:3]}'
