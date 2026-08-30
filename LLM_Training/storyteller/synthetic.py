"""Procedural short-story generator.

Canonical home for the Tier B story corpus, formally introduced (with the "synthetic
data generation" lesson) in 11_datasets.ipynb. Chapter 06's tokenizer needs a sample of
real training text before Chapter 11 exists in the build order, so it imports
`generate_corpus` directly a few chapters early -- flagged explicitly in both notebooks.
Chapter 14's SFT pairs and Chapter 15's preference pairs are also built from this same
generator's slot metadata, and Chapter 17 extracts a keyword from a generated story's
slots to condition its tiny image generator.
"""
import random

CHARACTERS = ["fox", "girl", "boy", "dragon", "mouse", "cat", "dog", "wizard",
              "king", "queen", "bird", "bear", "owl", "frog", "rabbit", "turtle"]
TRAITS = ["brave", "curious", "kind", "clever", "shy", "silly", "gentle", "bold"]
SETTINGS = ["in the forest", "by the river", "on a hill", "in a small village",
            "near the old mill", "in a quiet meadow", "by the sea", "in the mountains"]
OBJECTS = ["a shiny key", "a golden coin", "a tiny star", "an old map",
           "a warm blanket", "a magic feather", "a lost puppy", "a secret letter"]
PROBLEMS = ["got lost", "could not find the way home", "was very hungry",
            "felt scared of the dark", "lost a favorite toy", "could not sleep"]
HELPERS = ["a wise owl", "a kind neighbor", "a friendly rabbit", "an old friend",
           "a talking tree", "a gentle breeze"]
RESOLUTIONS = ["helped find the way", "shared a warm meal", "told a comforting story",
               "lit a small lamp", "sang a soft song", "offered a helping hand"]
CLOSINGS = ["They lived happily ever after.", "They went home with a smile.",
            "They never felt scared again.", "They thanked the new friend.",
            "The sun began to rise, warm and bright."]

_TEMPLATE = (
    "Once upon a time, there was a {trait} {character} who lived {setting}. "
    "One day, the {character} found {object}. "
    "But the {character} {problem}. "
    "Just then, {helper} came along and {resolution}. "
    "{closing}"
)


def _sample_slots(rng):
    return {
        "character": rng.choice(CHARACTERS),
        "trait": rng.choice(TRAITS),
        "setting": rng.choice(SETTINGS),
        "object": rng.choice(OBJECTS),
        "problem": rng.choice(PROBLEMS),
        "helper": rng.choice(HELPERS),
        "resolution": rng.choice(RESOLUTIONS),
        "closing": rng.choice(CLOSINGS),
    }


def generate_story(rng):
    """One (text, slots) pair, for callers that want to drive sampling themselves."""
    slots = _sample_slots(rng)
    text = _TEMPLATE.format(**slots)
    prompt = f"Tell a story about a {slots['trait']} {slots['character']} who finds {slots['object']}."
    return {"text": text, "prompt": prompt, "slots": slots}


def generate_corpus(n, seed=0):
    """n independently-sampled stories: [{"text", "prompt", "slots"}, ...], deterministic given seed."""
    rng = random.Random(seed)
    return [generate_story(rng) for _ in range(n)]


if __name__ == "__main__":
    for row in generate_corpus(3, seed=0):
        print(row["prompt"])
        print(" ", row["text"])
        print()
