"""The fixed QS1 command contract. A slot identifies the gripper, not another ROI."""

SEQUENCE = "dobot/1"
HOST = "192.168.5.123"
PORT = 6001

# Command order is the order issued by the robot in a complete cycle.
COMMANDS = {
    "left_back": (1, "후면"),
    "left_top": (1, "상면"),
    "right_back": (2, "후면"),
    "right_top": (2, "상면"),
    "left_front": (1, "정면"),
    "left_bottom": (1, "하면"),
    "right_front": (2, "정면"),
    "right_bottom": (2, "하면"),
}
BACK = frozenset(command for command, (_, view) in COMMANDS.items() if view == "후면")
TOP = frozenset(command for command, (_, view) in COMMANDS.items() if view == "상면")
BOTTOM = frozenset(command for command, (_, view) in COMMANDS.items() if view == "하면")


def command_name(command):
    slot, view = COMMANDS[command]
    return f"{'좌측' if slot == 1 else '우측'} {view} · {command}"
