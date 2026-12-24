"""Every word sent to the models, in one place.

The wording is part of the experiment: change it here, never inline.
"""

# The nine actions of MariHA (mariha/env/wrappers/action.py), in its order.
# A is jump, B is run (and fireball).
ACTIONS = ["NOOP", "RIGHT", "RIGHT+A", "RIGHT+B", "RIGHT+A+B", "LEFT", "LEFT+A", "LEFT+B", "A"]

# Option key -> description, as the Decisions API wants for a "choice" question.
ACTION_CRITERIA = {
    "noop": "Press nothing: stand still or keep falling.",
    "right": "Walk right.",
    "right_jump": "Jump while moving right.",
    "right_run": "Run right.",
    "right_run_jump": "Jump while running right: the longest jump.",
    "left": "Walk left.",
    "left_jump": "Jump while moving left.",
    "left_run": "Run left.",
    "jump": "Jump straight up.",
}
ACTION_KEYS = list(ACTION_CRITERIA)
assert len(ACTION_KEYS) == len(ACTIONS)

SYSTEM1_CONTEXT = (
    "These are the most recent frames of a game of Super Mario Bros on the NES, oldest "
    "first. The player controls Mario. The goal is to move right through the level "
    "without dying."
)

SYSTEM1_INSTRUCTIONS = "Which buttons should the player hold for the next 4 frames?"

# Prefix of the hint of System 2, when there is one.
SYSTEM1_HINT_PREFIX = "Advice from a coach who is watching the game: "

SYSTEM2_SYSTEM = (
    "You are coaching a fast player of Super Mario Bros on the NES. The player reacts "
    "quickly but is unsure what to do right now. You see the most recent frames, oldest "
    "first, and how likely the player finds each action. Say what the player should do "
    "over the next second or two, in broad terms, such as 'keep running right' or 'jump "
    "over the gap, then stop before the pipe'. Answer with the advice only, in at most "
    "25 words."
)


def system2_user_text(probabilities):
    """The text shown to System 2 under the frames: the probabilities of System 1."""
    lines = [f"- {name}: {p:.2f}" for name, p in zip(ACTIONS, probabilities)]
    return "The player's current probability for each action:\n" + "\n".join(lines)
