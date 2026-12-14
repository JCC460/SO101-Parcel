import argparse
import json
from contextlib import nullcontext
from pathlib import Path
from time import monotonic, sleep

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--motor", type=int, choices=(1, 2), default=1)
    parser.add_argument("--all", action="store_true", help="Test all six motors together.")
    parser.add_argument("--travel-deg", type=int, choices=range(1, 11), metavar="1..10",
                        help="Maximum travel in either direction from the starting pose.")
    parser.add_argument("--full-range", action="store_true",
                        help="Follow continuously within the follower's calibrated limits.")
    parser.add_argument("--capture-reference", action="store_true",
                        help="Save the manually matched six-axis pose without enabling torque.")
    parser.add_argument("--record-act", action="store_true",
                        help="Record one ACT demonstration with the external USB camera.")
    parser.add_argument("--leader-port", default="COM4")
    parser.add_argument("--follower-port", default="COM3")
    args = parser.parse_args()
    if args.capture_reference and (args.full_range or args.travel_deg is not None):
        parser.error("--capture-reference is a separate mode.")
    if args.full_range and (not args.all or args.travel_deg is not None):
        parser.error("--full-range requires --all and cannot be combined with --travel-deg.")
    if args.record_act and not args.full_range:
        parser.error("--record-act requires --all --full-range.")
    if args.record_act:
        parser.error("Camera recording is disabled in this portable edition.")
    recording = nullcontext()
    if args.record_act:
        from act_demo import ActDemo

        recording = ActDemo()
    with recording as demo:
        run_link(args, demo)


def run_link(args, demo):
    number = args.motor
    leader = SO101Leader(SO101LeaderConfig(port=args.leader_port, id="so101_leader_com4"))
    follower = SO101Follower(SO101FollowerConfig(port=args.follower_port, id="so101_follower_com3"))
    motors = {
        name: servo.id for name, servo in follower.bus.motors.items()
        if args.all or args.capture_reference or servo.id == number
    }
    names = list(motors)
    reference_dir = Path(__file__).resolve().parent / "outputs"
    reference_dir.mkdir(parents=True, exist_ok=True)
    reference_path = reference_dir / "leader_link_reference.json"
    calibration = {
        side: {
            name: [entry.homing_offset, entry.range_min, entry.range_max, entry.drive_mode]
            for name, entry in arm.calibration.items()
        }
        for side, arm in (("leader", leader), ("follower", follower))
    }
    if args.full_range:
        if not reference_path.is_file():
            raise SystemExit("Run python test_leader_link.py --capture-reference first.")
        reference = json.loads(reference_path.read_text(encoding="utf-8"))
        if reference["calibration"] != calibration:
            raise SystemExit("Calibration changed. Capture the shared pose again.")

    def read(bus, register, name):
        return bus.read(register, name, normalize=False, num_retry=2)

    def mapped_target(name, position):
        source = leader.calibration[name]
        destination = follower.calibration[name]
        low, high = destination.range_min, destination.range_max
        delta = position - reference["leader"][name]
        if motors[name] == 6:
            delta *= (high - low) / (source.range_max - source.range_min)
            if bool(source.drive_mode) != bool(destination.drive_mode):
                delta = -delta
        target = reference["follower"][name] + delta
        return max(low, min(high, round(target)))

    leader.bus.connect()
    try:
        follower.bus.connect()
        try:
            for arm in (leader, follower):
                if any(read(arm.bus, "Torque_Enable", name) for name in arm.bus.motors):
                    raise SystemExit("Stopped: torque already enabled.")
            if args.capture_reference:
                input("Match both arms. You may hold the leader and support the follower. "
                      "Keep both still and press Enter to capture: ")
                print("Enter received. Reading the shared pose...", flush=True)
                captured = {"calibration": calibration}
                for side, arm in (("leader", leader), ("follower", follower)):
                    captured[side] = {}
                    for name in names:
                        position = read(arm.bus, "Present_Position", name)
                        limits = arm.calibration[name]
                        if not limits.range_min <= position <= limits.range_max:
                            raise SystemExit(f"Stopped: {side} motor {motors[name]} outside calibration ({position}).")
                        captured[side][name] = position
                sleep(0.4)
                for side, arm in (("leader", leader), ("follower", follower)):
                    for name in names:
                        position = read(arm.bus, "Present_Position", name)
                        if abs(position - captured[side][name]) > 10:
                            raise SystemExit(
                                f"Reference not saved: {side} motor {motors[name]} moved during capture. "
                                "Hold the pose steady and retry."
                            )
                reference_path.parent.mkdir(exist_ok=True)
                pending = reference_path.with_suffix(".tmp")
                pending.write_text(json.dumps(captured, indent=2), encoding="utf-8")
                pending.replace(reference_path)
                print(f"Shared pose saved: {reference_path}")
                return
            input("Support the follower and clear its path. Keep the leader still. Press Enter to start: ")
            label = "motors 1-6" if args.all else f"motor {number}"
            print(f"Enter received. Checking {label}...", flush=True)
            leader_start = {name: read(leader.bus, "Present_Position", name) for name in names}
            start = {name: read(follower.bus, "Present_Position", name) for name in names}
            while args.full_range:
                alignment = {name: mapped_target(name, leader_start[name]) for name in names}
                print(" ID   Leader   Follower   Target   Change (deg)", flush=True)
                for name in names:
                    change = (alignment[name] - start[name]) * 360 / 4096
                    print(f"{motors[name]:3}  {leader_start[name]:7}  {start[name]:9}  "
                          f"{alignment[name]:7}  {change:+.1f}", flush=True)
                input("Check the alignment path. Press Enter to move, or Ctrl+C to cancel: ")
                print("Enter received. Rechecking positions before torque...", flush=True)
                latest_leader = {name: read(leader.bus, "Present_Position", name) for name in names}
                latest_start = {name: read(follower.bus, "Present_Position", name) for name in names}
                changed_leader = [
                    motors[name] for name in names if abs(latest_leader[name] - leader_start[name]) > 25
                ]
                changed_follower = [
                    motors[name] for name in names if abs(latest_start[name] - start[name]) > 10
                ]
                leader_start, start = latest_leader, latest_start
                if not (changed_leader or changed_follower):
                    alignment = {name: mapped_target(name, leader_start[name]) for name in names}
                    break
                print(f"Pose changed. Refreshing preview: leader {changed_leader}, "
                      f"follower {changed_follower}.", flush=True)
            bounds = {}
            for name, position in start.items():
                limits = follower.calibration[name]
                if not limits.range_min <= position <= limits.range_max:
                    raise SystemExit(f"Stopped before torque: motor {motors[name]} position {position} outside calibration.")
                travel = (round(args.travel_deg * 4096 / 360) if args.travel_deg is not None
                          else 23 if motors[name] == 2 else 34)
                bounds[name] = ((limits.range_min, limits.range_max) if args.full_range else
                                (max(limits.range_min, position - travel), min(limits.range_max, position + travel)))
                follower.bus.write("Goal_Position", name, position, normalize=False)
                if read(follower.bus, "Goal_Position", name) != position:
                    raise SystemExit(f"Stopped: motor {motors[name]} goal readback failed.")
            for name, position in start.items():
                if abs(read(follower.bus, "Present_Position", name) - position) > 10:
                    raise SystemExit(f"Stopped before torque: motor {motors[name]} shifted during setup.")
            gripper = "gripper"
            old_grip_limit = None
            try:
                if args.full_range:
                    old_grip_limit = read(follower.bus, "Torque_Limit", gripper)
                    if not 1 <= old_grip_limit <= 1000:
                        raise SystemExit(f"Stopped: unexpected motor 6 torque limit {old_grip_limit}.")
                    grip_limit = min(old_grip_limit, 150)
                    follower.bus.write("Torque_Limit", gripper, grip_limit, normalize=False)
                follower.bus.enable_torque(names)
                if args.full_range:
                    for name in names:
                        if read(follower.bus, "Torque_Enable", name) != 1:
                            raise SystemExit(f"Stopped: follower motor {motors[name]} did not enable torque.")
                if args.full_range and read(follower.bus, "Torque_Limit", gripper) != grip_limit:
                    raise SystemExit("Stopped: motor 6 torque limit readback failed.")
                goals = start.copy()
                if args.full_range:
                    print("Aligning follower to leader. Keep the leader still.", flush=True)
                    deadline = monotonic() + 75
                    next_report = monotonic() + 1
                    settled = 0
                    # Interpolate every axis along the same fraction of its path.
                    steps = max(1, (max(abs(alignment[n] - start[n]) for n in names) + 2) // 3)
                    step_index = 0
                    progress_deadline = monotonic() + 3
                    while settled < 5:
                        if monotonic() >= deadline:
                            raise SystemExit("Stopped: startup alignment timed out.")
                        remaining = {}
                        actual_positions = {}
                        for name in names:
                            position = read(leader.bus, "Present_Position", name)
                            actual = read(follower.bus, "Present_Position", name)
                            actual_positions[name] = actual
                            low, high = bounds[name]
                            if abs(position - leader_start[name]) > 25:
                                raise SystemExit(f"Stopped: leader motor {motors[name]} moved during alignment.")
                            if not low <= actual <= high or abs(actual - goals[name]) > 90:
                                raise SystemExit(f"Stopped (alignment): motor {motors[name]} goal={goals[name]}, actual={actual}.")
                            remaining[name] = abs(actual - alignment[name])
                        if step_index < steps:
                            candidate = {
                                name: start[name] + round(
                                    (alignment[name] - start[name]) * (step_index + 1) / steps
                                )
                                for name in names
                            }
                            if all(abs(actual_positions[name] - candidate[name]) <= 40 for name in names):
                                goals = candidate
                                step_index += 1
                                progress_deadline = monotonic() + 3
                        aligned = step_index == steps and all(error <= 25 for error in remaining.values())
                        if not aligned and monotonic() >= progress_deadline:
                            motor = max(names, key=lambda name: abs(actual_positions[name] - goals[name]))
                            raise SystemExit(
                                f"Stopped (alignment stalled): motor {motors[motor]} "
                                f"actual={actual_positions[motor]}, goal={goals[motor]}, "
                                f"target={alignment[motor]}."
                            )
                        follower.bus.sync_write("Goal_Position", goals, normalize=False)
                        if monotonic() >= next_report:
                            motor = max(remaining, key=remaining.get)
                            actual = actual_positions[motor]
                            print(f"Aligning: motor {motors[motor]} actual={actual}, "
                                  f"goal={goals[motor]}, target={alignment[motor]}, "
                                  f"tracking_error={abs(actual - goals[motor])}, "
                                  f"remaining={remaining[motor]} counts.", flush=True)
                            next_report = monotonic() + 1
                        settled = settled + 1 if aligned else 0
                        sleep(0.05)
                    print("Alignment complete. Ready to teach.", flush=True)
                    if demo is None:
                        print("Ctrl+C to stop.", flush=True)
                duration = "Ctrl+C to stop." if args.full_range else "Test runs for 15 seconds."
                if not args.full_range:
                    print(f"Move leader {label} gently. {duration}", flush=True)
                deadline = float("inf") if args.full_range else monotonic() + 15
                previous = leader_start.copy()
                displacement = dict.fromkeys(names, 0)
                lag_started = {}
                diagnostic_motor2 = not args.all and number == 2
                lag_timeout = 0.3 if args.full_range else 1.5 if diagnostic_motor2 else 0
                teach_hz = 60
                teach_period = 1 / teach_hz
                previous_cycle = monotonic() - teach_period
                fractional_steps = dict.fromkeys(names, 0.0)
                report_start = monotonic()
                cycles = 0
                table_rows = 0
                while monotonic() < deadline:
                    cycle_start = monotonic()
                    # Limit catch-up after a delayed serial read to one old 40 Hz step.
                    elapsed = min(cycle_start - previous_cycle, 0.025)
                    previous_cycle = cycle_start
                    if args.full_range:
                        leader_positions = leader.bus.sync_read(
                            "Present_Position", names, normalize=False, num_retry=2
                        )
                        follower_positions = follower.bus.sync_read(
                            "Present_Position", names, normalize=False, num_retry=2
                        )
                    for name in names:
                        position = (leader_positions[name] if args.full_range
                                    else read(leader.bus, "Present_Position", name))
                        actual = (follower_positions[name] if args.full_range
                                  else read(follower.bus, "Present_Position", name))
                        goal = goals[name]
                        limits = follower.calibration[name]
                        error = abs(actual - goal)
                        now = monotonic()
                        lag_limit = 100 if args.full_range else 25
                        target = mapped_target(name, position) if args.full_range else None
                        # Closing decreases the follower's gripper position. A parcel
                        # can prevent it from reaching the goal while it is gripping.
                        holding_parcel = (args.full_range and name == gripper
                                          and target <= goal < actual and 40 < error <= 90)
                        if error <= lag_limit or holding_parcel:
                            lag_started.pop(name, None)
                        elif name not in lag_started:
                            lag_started[name] = now
                        if (not limits.range_min <= actual <= limits.range_max or error > 90
                                or (error > lag_limit and not holding_parcel
                                    and now - lag_started[name] >= lag_timeout)):
                            raise SystemExit(f"Stopped: motor {motors[name]} goal={goal}, actual={actual}.")
                        change = position - previous[name]
                        if args.full_range and abs(change) > 2048:
                            raise SystemExit(f"Stopped: leader motor {motors[name]} crossed the encoder boundary.")
                        displacement[name] += (change + 2048) % 4096 - 2048
                        previous[name] = position
                        low, high = bounds[name]
                        if not args.full_range:
                            target = max(low, min(high, start[name] + displacement[name]))
                        opening_gripper = args.full_range and name == gripper and goal < min(target, actual)
                        if error <= lag_limit or opening_gripper:
                            distance = target - goal
                            step = 3
                            if args.full_range:
                                rate = 200 if error <= 25 or opening_gripper else 40
                                budget = min(abs(distance), rate * elapsed + fractional_steps[name])
                                step = int(budget)
                                fractional_steps[name] = budget - step
                            goals[name] = goal + max(-step, min(step, distance))
                        elif args.full_range:
                            fractional_steps[name] = 0.0
                    follower.bus.sync_write("Goal_Position", goals, normalize=False)
                    if demo is not None and demo.sample(cycle_start, names, follower_positions, goals):
                        break
                    if diagnostic_motor2 and monotonic() - report_start >= 0.5:
                        stored = read(follower.bus, "Goal_Position", name)
                        actual = read(follower.bus, "Present_Position", name)
                        torque = read(follower.bus, "Torque_Enable", name)
                        print(f"Motor 2: leader={position} (start={leader_start[name]}), "
                              f"sent={goals[name]}, stored={stored}, actual={actual}, "
                              f"torque={torque}", flush=True)
                        report_start = monotonic()
                    if args.full_range:
                        cycles += 1
                        now = monotonic()
                        if now - report_start >= 0.5:
                            lines = [
                                f"Teaching loop: {cycles / (now - report_start):.1f} Hz (target {teach_hz} Hz)",
                                " ID   Leader  Follower     Sent   Error",
                            ]
                            for motor in names:
                                actual = follower_positions[motor]
                                sent = goals[motor]
                                lines.append(
                                    f"{motors[motor]:3} {leader_positions[motor]:8} {actual:9} "
                                    f"{sent:8} {actual - sent:+7}"
                                )
                            cursor_up = f"\x1b[{table_rows}F" if table_rows else ""
                            print(cursor_up + "\n".join(line + "\x1b[K" for line in lines), flush=True)
                            table_rows = len(lines)
                            report_start, cycles = now, 0
                        sleep(max(0, teach_period - (monotonic() - cycle_start)))
                    else:
                        sleep(0.05)
            finally:
                follower.bus.disable_torque(names, num_retry=2)
                if old_grip_limit is not None and 1 <= old_grip_limit <= 1000:
                    follower.bus.write("Torque_Limit", gripper, old_grip_limit, normalize=False)
            print(f"Test finished ({label}). Torque off.")
        finally:
            follower.bus.disconnect(disable_torque=False)
    finally:
        leader.bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    main()


