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

SYSTEM2_ENVIRONMENT = (
    "The game is Super Mario Bros on the NES. You see its most recent frames, oldest "
    "first, 4 game frames apart (about 1/15 of a second)."
)

# MariHA's rules (mariha/env/scene.py): the attempt succeeds when Mario reaches the exit
# point of the scene, and ends when a life is lost or when the step limit is reached.
SYSTEM2_OBJECTIVE = (
    "The player controls Mario in one short stretch of a level. The objective is to reach "
    "the end of the stretch, to the right, without dying and before a time limit."
)

# The same descriptions as the options System 1 chooses from.
SYSTEM2_CONTROLS = (
    "The player chooses one of nine actions, holds it for 4 game frames, then chooses "
    "again:\n"
    + "\n".join(f"- {name}: {text}" for name, text in zip(ACTIONS, ACTION_CRITERIA.values()))
)

SYSTEM2_TASK = (
    "You are the coach of this player, who reacts quickly but is unsure what to do right "
    "now. You also see how likely the player finds each action. Say what the player should "
    "do over the next second or two, in broad terms, such as 'keep running right' or 'jump "
    "over the gap, then stop before the pipe'. Your advice stays in front of the player "
    "until your next one. Answer with the advice only, in at most 25 words."
)

SYSTEM2_SYSTEM = "\n\n".join(
    [SYSTEM2_ENVIRONMENT, SYSTEM2_OBJECTIVE, SYSTEM2_CONTROLS, SYSTEM2_TASK])

# Added when the stuck trigger called. It says about 2 seconds because `trigger: stuck:
# window:` in invoke.yaml is 30 decisions of 4 frames: change both together.
SYSTEM2_STUCK = "The player has not advanced for about 2 seconds."

# Added when the call comes from the start of the clip (handbook decision 0028).
# DRAFT: the author has not approved this wording yet. No paid run before that.
# A clip starts from a moment of a human's play, usually with Mario moving: say nothing of
# his movement here, the two frames show it.
SYSTEM2_START = (
    "The stretch is about to start. The player waits for your advice before the first "
    "action, so there are no probabilities yet."
)


def system2_user_text(probabilities, stuck=False, start=False):
    """The text shown to System 2 under the frames: the probabilities of System 1.

    At the start System 1 has not decided anything yet: there are none.
    """
    if start:
        return SYSTEM2_START
    lines = [f"- {name}: {p:.2f}" for name, p in zip(ACTIONS, probabilities)]
    text = "The player's current probability for each action:\n" + "\n".join(lines)
    return f"{text}\n\n{SYSTEM2_STUCK}" if stuck else text


# The hint probe: does System 1 follow a hint in words? Hint -> key of the action it asks
# for, or None for a text that asks for no action.
HINT_PROBE_HINTS = {
    "Jump straight up.": "jump",
    "Run left.": "left_run",
    "Stand still, press nothing.": "noop",
    "Run right and jump.": "right_run_jump",
    "Stay focused.": None,
}
