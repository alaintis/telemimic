"""Keyboard and touch controls supply the same three upper-body anchors as the headset."""
planner = LowerBodyPlanner()
reach = np.zeros(2)
anchor_pos = anchor_rot = None


def calibrate(pos, rot):
    global anchor_pos, anchor_rot
    anchor_pos = np.array(pos.to_py(), dtype=np.float32).reshape(3, 3)
    anchor_rot = np.array(rot.to_py(), dtype=np.float32).reshape(3, 3, 3)
    planner.reset()
    reach.fill(0)


def control_goal(forward, lateral, turn, left, right, heading):
    length = max(1.0, math.hypot(forward, lateral))
    q, dq, root = planner.step(forward / length, lateral / length, turn, actual_heading=heading)
    reach[:] += np.clip(np.array([left, right]) - reach, -0.05, 0.05)
    pos = anchor_pos.copy()
    pos[1:, 0] += 0.19 * reach
    pos[1:, 2] += 0.07 * reach
    goal = pack_teleop_3pt_goal(pos, anchor_rot, q, dq)
    return np.concatenate((goal.ravel(), root.ravel()))
