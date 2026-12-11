"""Q-learning: teach a LEGO Education Double Motor to walk straight.

State  = how far the gyro-integrated heading has drifted from the starting heading (bucketed).
Action = a left/right motor speed pair (steer left, straight, steer right...).
Reward = high when drift is small, negative when it's large.

Each episode: drift starts at zero, the robot runs STEPS_PER_EPISODE steps, stops, and
the Q-table is printed. Put it back where it started (or just let it go).
Ctrl-C any time to stop. Tweak the variables below and re-run.
"""

import math
import random
import time

import legoeducation as le

# ---------------------------------------------------------------- tunables --
# Learning (from the notes)
GAMMA = 0.95            # discount factor: how much the future matters
ALPHA = 0.3             # learning rate
EPSILON_START = 1.0     # start fully exploring
EPSILON_DECAY = 0.98    # epsilon_1 = 0.98 * epsilon_0 each episode
EPSILON_MIN = 0.05      # then stay at 5%

# Run length
NUM_EPISODES = 60
STEPS_PER_EPISODE = 25
STEP_TIME = 0.25        # seconds each action is held
PAUSE_BETWEEN_EPISODES = True   # wait for Enter so you can re-aim the robot

# Motion
BASE_SPEED = 40         # forward speed % (both wheels before steering)

# States: yaw error is split into buckets. Edges are in DEGREES (error = how far
# you've turned from the start heading; positive = turned the "positive yaw" way).
# N edges -> N+1 states. Must be sorted.
YAW_EDGES = [-30, -15, -6, -2, 2, 6, 15, 30]

# Actions: (left_speed_offset, right_speed_offset) added to BASE_SPEED.
# Index 0..N-1 are the actions. Edit/add/remove to taste.
ACTIONS = [
    (-20, +20),   # hard steer one way
    (-8,  +8),    # gentle steer one way
    (0,    0),    # straight
    (+8,  -8),    # gentle steer the other way
    (+20, -20),   # hard steer the other way
]

# Rewards
REWARD_STRAIGHT = 10.0      # new yaw error inside +/- STRAIGHT_BAND degrees
STRAIGHT_BAND = 2.0
REWARD_ERROR_PENALTY = 0.3  # otherwise reward = -penalty * |error in degrees|

# Heading comes from INTEGRATING THE GYRO turn rate (not the IMU's yaw angle,
# which goes wild when the whole motor swings with each stride). The swing
# averages out; a real drift to one side adds up.
# Which gyro axis points along the robot's "up" (the axis it spins about when it
# turns)? Run imu_check.py, spin the robot flat by hand, and see which of
# gyro x / y / z responds. Use "x", "y" or "z".
GYRO_AXIS = "z"
# Gyro units per (degree/second). If a hand-turned 90 deg shows up as ~900, set 10.
GYRO_UNITS_PER_DEG_PER_SEC = 1.0
# Flip to -1 if steering the "wrong way" seems backwards in the table.
GYRO_SIGN = 1
GYRO_SAMPLE = 0.02      # seconds between gyro samples while integrating

# Connect to a specific motor, or leave None to grab the first one found.
# e.g. CARD = (le.LEGO_COLOR_ORANGE, "1129")
CARD = (le.LEGO_COLOR_RED, "1129")

RANDOM_SEED = None      # set an int for repeatable exploration
# ---------------------------------------------------------------------------

NUM_STATES = len(YAW_EDGES) + 1
NUM_ACTIONS = len(ACTIONS)


def clamp(v, lo=-100, hi=100):
    return max(lo, min(hi, int(round(v))))


def read_rate(robot) -> float:
    """Turn rate in degrees/second about GYRO_AXIS."""
    raw = getattr(robot.imu_device, "gyroscope" + GYRO_AXIS.upper())
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return 0.0
    return GYRO_SIGN * raw / GYRO_UNITS_PER_DEG_PER_SEC


def hold_and_integrate(robot, duration) -> float:
    """Wait `duration` seconds, summing turn rate * dt. Returns degrees turned."""
    turned = 0.0
    last = time.time()
    end = last + duration
    while last < end:
        time.sleep(GYRO_SAMPLE)
        now = time.time()
        turned += read_rate(robot) * (now - last)
        last = now
    return turned


def get_state(yaw_error: float) -> int:
    for i, edge in enumerate(YAW_EDGES):
        if yaw_error < edge:
            return i
    return len(YAW_EDGES)


def get_reward(yaw_error: float) -> float:
    if abs(yaw_error) <= STRAIGHT_BAND:
        return REWARD_STRAIGHT
    return -REWARD_ERROR_PENALTY * abs(yaw_error)


def choose_action(q, state, epsilon) -> int:
    if random.random() < epsilon:
        return random.randrange(NUM_ACTIONS)
    row = q[state]
    best = max(row)
    return random.choice([a for a, v in enumerate(row) if v == best])  # random tie-break


def update_q(q, s, a, r, s_next):
    best_next = max(q[s_next])  # Q-hat: best possible Q for the new state
    q[s][a] = q[s][a] + ALPHA * (r + GAMMA * best_next - q[s][a])


def state_label(i) -> str:
    lo = "-inf" if i == 0 else f"{YAW_EDGES[i - 1]:+}"
    hi = "+inf" if i == len(YAW_EDGES) else f"{YAW_EDGES[i]:+}"
    return f"[{lo:>4},{hi:>4})"


def print_q(q, episode, epsilon, total_reward):
    print(f"\n=== Episode {episode} | epsilon={epsilon:.2f} | total reward={total_reward:.1f} ===")
    header = "  yaw error (deg)  " + "".join(f"  a{a}({l:+d},{r:+d})".rjust(14) for a, (l, r) in enumerate(ACTIONS))
    print(header)
    for s in range(NUM_STATES):
        best = max(range(NUM_ACTIONS), key=lambda a: q[s][a])
        cells = ""
        for a in range(NUM_ACTIONS):
            mark = "*" if a == best and q[s][a] != 0 else " "
            cells += f"{q[s][a]:>13.2f}{mark}"
        print(f"  {state_label(s):<17}{cells}")
    print("  (* = best action for that state)")


def run_episode(robot, q, epsilon, episode):
    total = 0.0
    error = 0.0     # degrees of drift since the episode started
    state = get_state(error)
    print(f"\nEpisode {episode}")

    for step in range(STEPS_PER_EPISODE):
        action = choose_action(q, state, epsilon)
        d_left, d_right = ACTIONS[action]
        robot.movement_move_tank(clamp(BASE_SPEED + d_left), clamp(BASE_SPEED + d_right), blocking=False)
        error += hold_and_integrate(robot, STEP_TIME)

        next_state = get_state(error)
        reward = get_reward(error)
        update_q(q, state, action, reward, next_state)

        total += reward
        print(f"  step {step:>2}  state {state}  action {action}  drift {error:+6.1f}  reward {reward:+6.1f}")
        state = next_state

    robot.movement_move_tank(0, 0, blocking=False)
    return total


def main() -> int:
    if RANDOM_SEED is not None:
        random.seed(RANDOM_SEED)

    robot = le.DoubleMotor()
    if CARD:
        robot.connect(card_color=CARD[0], card_serial=CARD[1])
    else:
        robot.connect()
    if not robot.connected:
        print("Could not connect to a Double Motor. Is it powered on and nearby?")
        return 1
    print("Connected.")

    q = [[0.0] * NUM_ACTIONS for _ in range(NUM_STATES)]
    epsilon = EPSILON_START

    try:
        for episode in range(1, NUM_EPISODES + 1):
            total = run_episode(robot, q, epsilon, episode)
            print_q(q, episode, epsilon, total)
            epsilon = max(EPSILON_MIN, epsilon * EPSILON_DECAY)
            if PAUSE_BETWEEN_EPISODES and episode < NUM_EPISODES:
                input("\nRe-aim the robot, then press Enter for the next episode (Ctrl-C to quit)... ")
    except (KeyboardInterrupt, EOFError):
        print("\nInterrupted.")
    finally:
        # Best-effort teardown: don't let one failing call skip the rest.
        try:
            robot.movement_move_tank(0, 0)
        except Exception:
            pass
        try:
            robot.disconnect()
        except Exception:
            pass

    print("\nFinal Q-table:")
    print_q(q, episode if 'episode' in dir() else 0, epsilon, 0.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
